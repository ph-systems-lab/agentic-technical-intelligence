"""End-to-end tests of the ``get_import_diagnostics`` MCP tool against PostgreSQL.

The MCP server runs as a separate process and is called over Streamable HTTP
with the lease token of a running job, as in deployment. Credential handling
shared by all customer data tools is covered by ``test_customer_tool``.
"""

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from mcp.types import CallToolResult
from sqlalchemy import URL, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.import_diagnostics import (
    FAILED_IMPORT_LIMIT,
    FAILURE_LOOKBACK,
    IMPORT_JOB_NOT_FOUND,
    INTEGRATION_NOT_FOUND,
    ImportRecordNotFoundError,
    get_import_diagnostics,
)
from agentic_technical_intelligence.api_management.models import ImportJob, Integration
from agentic_technical_intelligence.mcp_server.customer_tools import CUSTOMER_NOT_ACCESSIBLE

from .access_helpers import add_customer, grant_customer_access, revoke_customer_access
from .mcp_helpers import (
    ENGINEER_ID,
    RunningServer,
    error_text,
    mcp_client,
    running_mcp_server,
    start_job,
)

pytestmark = pytest.mark.integration

TOOL = "get_import_diagnostics"
SUMMARY_SECRET = "Hunter2-sftp-9f3k"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def mcp_server(migrated_database_url: URL) -> Iterator[RunningServer]:
    with running_mcp_server(migrated_database_url) as server:
        yield server


@dataclass(frozen=True)
class ImportData:
    """IDs of a customer's synthetic integrations and imports."""

    sftp_id: uuid.UUID
    crm_id: uuid.UUID
    failed_sftp_import_id: uuid.UUID
    succeeded_sftp_import_id: uuid.UUID


def _add_import_data(
    session_factory: sessionmaker[Session], customer_id: uuid.UUID, label: str
) -> ImportData:
    """Add synthetic data for a customer whose nightly SFTP import started failing.

    The SFTP import succeeded two days ago and failed one day ago. The
    disconnected CRM integration failed to authenticate three hours ago, an
    uploaded file had rejected rows an hour ago, and an import is still running.
    An SFTP failure from before the period is also recorded. ``label`` marks the
    customer's sources.
    """
    now = datetime.now(UTC)
    with session_factory.begin() as session:
        sftp = Integration(
            customer_id=customer_id,
            name=f"{label} orders SFTP",
            provider="sftp",
            status="active",
            created_at=now - timedelta(days=100),
        )
        crm = Integration(
            customer_id=customer_id,
            name=f"{label} CRM",
            provider="salesforce",
            status="disconnected",
            created_at=now - timedelta(days=50),
        )
        session.add_all([sftp, crm])
        session.flush()

        def finished(ago: timedelta, **fields: Any) -> ImportJob:
            return ImportJob(
                customer_id=customer_id,
                created_at=now - ago,
                started_at=now - ago,
                finished_at=now - ago + timedelta(minutes=1),
                **fields,
            )

        succeeded = finished(
            timedelta(days=2),
            integration_id=sftp.id,
            source=f"{label}_orders.csv",
            status="succeeded",
            rows_total=100,
            rows_imported=100,
            rows_rejected=0,
        )
        failed = finished(
            timedelta(days=1),
            integration_id=sftp.id,
            source=f"{label}_orders.csv",
            status="failed",
            failure_reason="schema_mismatch",
            error_summary="Required column 'order_date' is missing.",
        )
        session.add_all(
            [
                succeeded,
                failed,
                finished(
                    timedelta(hours=3),
                    integration_id=crm.id,
                    source="Account",
                    status="failed",
                    failure_reason="source_authentication_failed",
                    error_summary="Reconnect the integration.",
                ),
                finished(
                    timedelta(hours=1),
                    source=f"{label}_upload.csv",
                    status="partially_succeeded",
                    failure_reason="validation_errors",
                    rows_total=10,
                    rows_imported=8,
                    rows_rejected=2,
                ),
                ImportJob(
                    customer_id=customer_id,
                    source=f"{label}_running.csv",
                    status="running",
                    started_at=now,
                ),
                finished(
                    timedelta(days=10),
                    integration_id=sftp.id,
                    source=f"{label}_orders.csv",
                    status="failed",
                    failure_reason="timeout",
                ),
            ]
        )
        session.flush()
        return ImportData(sftp.id, crm.id, failed.id, succeeded.id)


async def _call(
    server: RunningServer, authorization: str, customer_id: object, **filters: object
) -> CallToolResult:
    arguments = {"customer_id": str(customer_id)} | {k: str(v) for k, v in filters.items()}
    async with mcp_client(server, authorization) as client:
        return await client.call_tool(TOOL, arguments)


def _diagnostics(result: CallToolResult) -> dict[str, Any]:
    assert result.is_error is False
    assert result.structured_content is not None
    return result.structured_content


@pytest.mark.anyio
async def test_authorized_call_returns_customer_diagnostics(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    data = _add_import_data(session_factory, job.customer_id, "own")
    other_customer_id = add_customer(session_factory, "CUST-2002")
    _add_import_data(session_factory, other_customer_id, "other")

    diagnostics = _diagnostics(await _call(mcp_server, job.bearer, job.customer_id))

    assert diagnostics["customer_id"] == str(job.customer_id)
    assert diagnostics["integration_id"] is None
    assert diagnostics["import_job_id"] is None
    integrations = diagnostics["integrations"]
    assert [(i["name"], i["status"]) for i in integrations] == [
        ("own orders SFTP", "active"),
        ("own CRM", "disconnected"),
    ]
    sftp = integrations[0]
    assert sftp["integration_id"] == str(data.sftp_id)
    assert sftp["provider"] == "sftp"
    assert sftp["last_succeeded_at"] < sftp["last_failed_at"]
    assert integrations[1]["last_succeeded_at"] is None
    # The running import and the failure before the period are not listed.
    assert diagnostics["failed_import_count"] == 3
    imports = diagnostics["import_jobs"]
    assert [(j["source"], j["status"], j["failure_reason"]) for j in imports] == [
        ("own_upload.csv", "partially_succeeded", "validation_errors"),
        ("Account", "failed", "source_authentication_failed"),
        ("own_orders.csv", "failed", "schema_mismatch"),
    ]
    assert imports[0]["integration_id"] is None
    assert (imports[0]["rows_total"], imports[0]["rows_rejected"]) == (10, 2)
    assert imports[2]["import_job_id"] == str(data.failed_sftp_import_id)
    assert imports[2]["error_summary"] == "Required column 'order_date' is missing."
    assert imports[2]["created_at"] <= imports[2]["started_at"] < imports[2]["finished_at"]
    assert "other" not in str(diagnostics)


@pytest.mark.anyio
async def test_diagnostics_are_filtered_by_integration(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    data = _add_import_data(session_factory, job.customer_id, "own")

    diagnostics = _diagnostics(
        await _call(mcp_server, job.bearer, job.customer_id, integration_id=data.sftp_id)
    )

    assert diagnostics["integration_id"] == str(data.sftp_id)
    assert [i["integration_id"] for i in diagnostics["integrations"]] == [str(data.sftp_id)]
    assert diagnostics["failed_import_count"] == 1
    [failed] = diagnostics["import_jobs"]
    assert failed["import_job_id"] == str(data.failed_sftp_import_id)


@pytest.mark.anyio
async def test_import_job_filter_returns_the_job_whatever_its_status(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    data = _add_import_data(session_factory, job.customer_id, "own")

    diagnostics = _diagnostics(
        await _call(
            mcp_server,
            job.bearer,
            job.customer_id,
            integration_id=data.sftp_id,
            import_job_id=data.succeeded_sftp_import_id,
        )
    )

    assert diagnostics["import_job_id"] == str(data.succeeded_sftp_import_id)
    [succeeded] = diagnostics["import_jobs"]
    assert succeeded["import_job_id"] == str(data.succeeded_sftp_import_id)
    assert succeeded["status"] == "succeeded"
    assert succeeded["failure_reason"] is None
    assert succeeded["rows_imported"] == 100


@pytest.mark.anyio
async def test_unknown_and_other_customers_identifiers_are_not_found(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    own = _add_import_data(session_factory, job.customer_id, "own")
    other_customer_id = add_customer(session_factory, "CUST-2002")
    other = _add_import_data(session_factory, other_customer_id, "other")

    cases = [
        ({"integration_id": uuid.uuid4()}, INTEGRATION_NOT_FOUND),
        ({"integration_id": other.sftp_id}, INTEGRATION_NOT_FOUND),
        ({"import_job_id": uuid.uuid4()}, IMPORT_JOB_NOT_FOUND),
        ({"import_job_id": other.failed_sftp_import_id}, IMPORT_JOB_NOT_FOUND),
        (
            {"integration_id": own.crm_id, "import_job_id": own.failed_sftp_import_id},
            IMPORT_JOB_NOT_FOUND,
        ),
    ]
    texts = []
    for filters, message in cases:
        result = await _call(mcp_server, job.bearer, job.customer_id, **filters)
        assert error_text(result) == f"Error executing tool {TOOL}: not_found: {message}", filters
        assert "other" not in result.model_dump_json()
        texts.append(result.model_dump_json())
    # A missing record and another customer's record are indistinguishable.
    assert texts[0] == texts[1]
    assert texts[2] == texts[3] == texts[4]


@pytest.mark.anyio
async def test_customer_without_import_records_has_empty_diagnostics(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)

    diagnostics = _diagnostics(await _call(mcp_server, job.bearer, job.customer_id))

    assert diagnostics["integrations"] == []
    assert diagnostics["failed_import_count"] == 0
    assert diagnostics["import_jobs"] == []


@pytest.mark.anyio
async def test_other_customer_diagnostics_are_not_accessible(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    assigned_customer_id = grant_customer_access(session_factory, ENGINEER_ID, "CUST-2002")
    unassigned_customer_id = add_customer(session_factory, "CUST-3003")
    assigned = _add_import_data(session_factory, assigned_customer_id, "assigned")
    _add_import_data(session_factory, unassigned_customer_id, "unassigned")

    for customer_id in (assigned_customer_id, unassigned_customer_id, uuid.uuid4()):
        result = await _call(mcp_server, job.bearer, customer_id)
        assert CUSTOMER_NOT_ACCESSIBLE in error_text(result)
        assert "assigned" not in result.model_dump_json()
    # Naming another customer's records does not reach them through the job's customer either.
    result = await _call(
        mcp_server, job.bearer, assigned_customer_id, integration_id=assigned.sftp_id
    )
    assert CUSTOMER_NOT_ACCESSIBLE in error_text(result)


@pytest.mark.anyio
async def test_revoking_access_prevents_subsequent_calls(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    _add_import_data(session_factory, job.customer_id, "own")

    async with mcp_client(mcp_server, job.bearer) as client:
        arguments = {"customer_id": str(job.customer_id)}
        before = await client.call_tool(TOOL, arguments)
        revoke_customer_access(session_factory, ENGINEER_ID, job.customer_id)
        after = await client.call_tool(TOOL, arguments)

    assert before.is_error is False
    assert CUSTOMER_NOT_ACCESSIBLE in error_text(after)
    assert "own_orders" not in after.model_dump_json()


@pytest.mark.anyio
async def test_responses_and_logs_expose_no_secrets(
    mcp_server: RunningServer, session_factory: sessionmaker[Session], migrated_database_url: URL
) -> None:
    job = start_job(session_factory)
    _add_import_data(session_factory, job.customer_id, "own")
    secrets = [str(job.lease_token), migrated_database_url.render_as_string(hide_password=False)]
    if migrated_database_url.password:
        secrets.append(migrated_database_url.password)

    allowed = await _call(mcp_server, job.bearer, job.customer_id)
    not_found = await _call(mcp_server, job.bearer, job.customer_id, import_job_id=uuid.uuid4())
    denied = await _call(mcp_server, job.bearer, uuid.uuid4())
    logs = mcp_server.stop()

    assert allowed.is_error is False
    for result in (allowed, not_found, denied):
        serialized = result.model_dump_json()
        for value in (*secrets, str(ENGINEER_ID), "postgresql"):
            assert value not in serialized
    for secret in secrets:
        assert secret not in logs
    assert "Import diagnostics retrieved" in logs
    assert "Import diagnostics record not found" in logs


def test_import_cannot_reference_another_customers_integration(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    other = _add_import_data(session_factory, add_customer(session_factory, "CUST-2002"), "other")

    with pytest.raises(IntegrityError), session_factory.begin() as session:
        session.add(
            ImportJob(
                customer_id=customer_id,
                integration_id=other.sftp_id,
                source="orders.csv",
                status="queued",
            )
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "failed", "finished_at": datetime.now(UTC)},
        {"status": "succeeded", "failure_reason": "timeout", "finished_at": datetime.now(UTC)},
        {"status": "succeeded"},
        {"status": "running", "finished_at": datetime.now(UTC)},
        {"status": "cancelled"},
        {"status": "failed", "failure_reason": "unknown", "finished_at": datetime.now(UTC)},
    ],
    ids=[
        "failed-without-reason",
        "succeeded-with-reason",
        "finished-without-time",
        "running-with-finish-time",
        "unknown-status",
        "unknown-reason",
    ],
)
def test_import_status_constraints_are_enforced(
    session_factory: sessionmaker[Session], fields: dict[str, Any]
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")

    with pytest.raises(IntegrityError), session_factory.begin() as session:
        session.add(ImportJob(customer_id=customer_id, source="orders.csv", **fields))


def _add_failed_imports(
    session: Session, customer_id: uuid.UUID, offsets: dict[str, timedelta]
) -> None:
    """Add failed imports queued at ``now() - offset``, named by source, in the transaction."""
    session.add_all(
        ImportJob(
            customer_id=customer_id,
            source=source,
            status="failed",
            failure_reason="internal_error",
            created_at=func.now() - offset,
            finished_at=func.now() - offset,
        )
        for source, offset in offsets.items()
    )
    session.flush()


def test_failed_imports_are_listed_from_the_start_to_the_end_of_the_period_inclusive(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    microsecond = timedelta(microseconds=1)

    # now() is fixed for the transaction, so the diagnostics see the same clock.
    with session_factory.begin() as session:
        _add_failed_imports(
            session,
            customer_id,
            {
                "future": -microsecond,
                "end": timedelta(0),
                "start": FAILURE_LOOKBACK,
                "before-start": FAILURE_LOOKBACK + microsecond,
            },
        )
        diagnostics = get_import_diagnostics(session, customer_id)

    assert diagnostics is not None
    assert diagnostics.failures_since == diagnostics.generated_at - FAILURE_LOOKBACK
    assert [job.source for job in diagnostics.import_jobs] == ["end", "start"]
    assert diagnostics.failed_import_count == 2


def test_failed_imports_listed_are_the_newest_twenty_of_the_period(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    count = FAILED_IMPORT_LIMIT + 5

    with session_factory.begin() as session:
        _add_failed_imports(
            session,
            customer_id,
            {f"import-{minutes}": timedelta(minutes=minutes) for minutes in range(count)},
        )
        diagnostics = get_import_diagnostics(session, customer_id)

    assert diagnostics is not None
    assert [job.source for job in diagnostics.import_jobs] == [
        f"import-{minutes}" for minutes in range(FAILED_IMPORT_LIMIT)
    ]
    # The count covers every failed import in the period, not only the listed ones.
    assert diagnostics.failed_import_count == count


def test_unknown_customer_returns_none_before_checking_filters(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        assert get_import_diagnostics(session, uuid.uuid4(), uuid.uuid4(), uuid.uuid4()) is None


def test_import_job_of_another_integration_is_not_found(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    data = _add_import_data(session_factory, customer_id, "own")

    with session_factory() as session, pytest.raises(ImportRecordNotFoundError):
        get_import_diagnostics(session, customer_id, data.crm_id, data.failed_sftp_import_id)


@pytest.mark.anyio
async def test_secrets_in_stored_error_summaries_are_redacted_in_responses_and_logs(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    with session_factory.begin() as session:
        session.add(
            ImportJob(
                customer_id=job.customer_id,
                source="orders.csv",
                status="failed",
                failure_reason="source_authentication_failed",
                error_summary=(
                    f"SFTP login to sftp.acme.com failed: password={SUMMARY_SECRET}; "
                    "check the integration's credentials."
                ),
                finished_at=func.now(),
            )
        )

    diagnostics = _diagnostics(await _call(mcp_server, job.bearer, job.customer_id))
    logs = mcp_server.stop()

    [failed] = diagnostics["import_jobs"]
    assert failed["error_summary"] == (
        "SFTP login to sftp.acme.com failed: password=[redacted]; "
        "check the integration's credentials."
    )
    assert SUMMARY_SECRET not in str(diagnostics)
    assert SUMMARY_SECRET not in logs


@pytest.mark.anyio
async def test_every_free_text_field_is_redacted_before_it_leaves_the_server(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    with session_factory.begin() as session:
        integration = Integration(
            customer_id=job.customer_id,
            name=f"Orders from sftp://etl:{SUMMARY_SECRET}@sftp.acme.com",
            provider=f"sftp token={SUMMARY_SECRET}",
            status="active",
        )
        session.add(integration)
        session.flush()
        session.add(
            ImportJob(
                customer_id=job.customer_id,
                integration_id=integration.id,
                source=f"https://files.acme.com/orders.csv?sig={SUMMARY_SECRET}&v=2",
                status="failed",
                failure_reason="source_unavailable",
                error_summary=f'Download failed: password="{SUMMARY_SECRET}"',
                finished_at=func.now(),
            )
        )

    diagnostics = _diagnostics(await _call(mcp_server, job.bearer, job.customer_id))

    [returned_integration] = diagnostics["integrations"]
    assert returned_integration["name"] == "Orders from sftp://[redacted]@sftp.acme.com"
    assert returned_integration["provider"] == "sftp token=[redacted]"
    [failed] = diagnostics["import_jobs"]
    assert failed["source"] == "https://files.acme.com/orders.csv?sig=[redacted]&v=2"
    assert failed["error_summary"] == 'Download failed: password="[redacted]"'
    assert SUMMARY_SECRET not in str(diagnostics)
