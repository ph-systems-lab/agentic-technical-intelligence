"""End-to-end tests of the ``get_api_authentication_diagnostics`` MCP tool against PostgreSQL.

The MCP server runs as a separate process and is called over Streamable HTTP
with the lease token of a running job, as in deployment. Credential handling
shared by all customer data tools is covered by ``test_customer_tool``.
"""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from mcp.types import CallToolResult
from sqlalchemy import URL, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.diagnostics import (
    FAILURE_LOOKBACK,
    RECENT_FAILURE_LIMIT,
    get_api_authentication_diagnostics,
)
from agentic_technical_intelligence.api_management.models import ApiKey, AuthenticationFailure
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

TOOL = "get_api_authentication_diagnostics"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def mcp_server(migrated_database_url: URL) -> Iterator[RunningServer]:
    with running_mcp_server(migrated_database_url) as server:
        yield server


async def _get_diagnostics(
    server: RunningServer, authorization: str, customer_id: object
) -> CallToolResult:
    async with mcp_client(server, authorization) as client:
        return await client.call_tool(TOOL, {"customer_id": str(customer_id)})


def _diagnostics(result: CallToolResult) -> dict[str, Any]:
    assert result.is_error is False
    assert result.structured_content is not None
    return result.structured_content


def _add_api_authentication_data(
    session_factory: sessionmaker[Session], customer_id: uuid.UUID, key_prefix: str
) -> None:
    """Add synthetic data for a customer whose integration still uses a revoked key.

    The customer has an active, a revoked, and an expired key. In the past week,
    requests failed with the revoked key, without a key, and with an unknown key;
    one failure happened before that.
    """
    now = datetime.now(UTC)
    with session_factory.begin() as session:
        active = ApiKey(
            customer_id=customer_id,
            name="Reporting dashboard",
            key_prefix=f"{key_prefix}_a1",
            scopes=["reports:read"],
            created_at=now - timedelta(days=90),
            last_used_at=now - timedelta(minutes=5),
        )
        revoked = ApiKey(
            customer_id=customer_id,
            name="Nightly ETL",
            key_prefix=f"{key_prefix}_r2",
            scopes=["imports:write", "reports:read"],
            created_at=now - timedelta(days=60),
            revoked_at=now - timedelta(days=2),
            last_used_at=now - timedelta(days=2, minutes=1),
        )
        expired = ApiKey(
            customer_id=customer_id,
            name="Trial integration",
            key_prefix=f"{key_prefix}_e3",
            scopes=["reports:read"],
            created_at=now - timedelta(days=30),
            expires_at=now - timedelta(days=10),
        )
        session.add_all([active, revoked, expired])
        session.flush()
        failures = [
            (revoked.id, "revoked_key", now - timedelta(hours=hours)) for hours in (1, 25, 47)
        ]
        failures += [
            (None, "missing_credentials", now - timedelta(hours=3)),
            (None, "unknown_key", now - timedelta(hours=2)),
            (expired.id, "expired_key", now - timedelta(days=9)),
        ]
        session.add_all(
            AuthenticationFailure(
                customer_id=customer_id,
                api_key_id=api_key_id,
                reason=reason,
                endpoint="POST /v1/imports",
                occurred_at=occurred_at,
            )
            for api_key_id, reason, occurred_at in failures
        )


@pytest.mark.anyio
async def test_authorized_call_returns_customer_diagnostics(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    _add_api_authentication_data(session_factory, job.customer_id, "ak_live")
    other_customer_id = add_customer(session_factory, "CUST-2002")
    _add_api_authentication_data(session_factory, other_customer_id, "ak_other")

    diagnostics = _diagnostics(await _get_diagnostics(mcp_server, job.bearer, job.customer_id))

    assert diagnostics["customer_id"] == str(job.customer_id)
    keys = {key["key_prefix"]: key for key in diagnostics["api_keys"]}
    assert list(keys) == ["ak_live_a1", "ak_live_r2", "ak_live_e3"]
    assert {prefix: key["status"] for prefix, key in keys.items()} == {
        "ak_live_a1": "active",
        "ak_live_r2": "revoked",
        "ak_live_e3": "expired",
    }
    assert keys["ak_live_r2"]["name"] == "Nightly ETL"
    assert keys["ak_live_r2"]["scopes"] == ["imports:write", "reports:read"]
    assert keys["ak_live_r2"]["revoked_at"] is not None
    # The expired-key failure is older than the period.
    assert [(s["reason"], s["count"]) for s in diagnostics["failure_summary"]] == [
        ("revoked_key", 3),
        ("missing_credentials", 1),
        ("unknown_key", 1),
    ]
    recent = diagnostics["recent_failures"]
    assert [(f["reason"], f["key_prefix"]) for f in recent] == [
        ("revoked_key", "ak_live_r2"),
        ("unknown_key", None),
        ("missing_credentials", None),
        ("revoked_key", "ak_live_r2"),
        ("revoked_key", "ak_live_r2"),
    ]
    assert recent[0]["api_key_id"] == keys["ak_live_r2"]["api_key_id"]
    assert recent[0]["endpoint"] == "POST /v1/imports"
    assert "ak_other" not in str(diagnostics)


@pytest.mark.anyio
async def test_customer_without_api_records_has_empty_diagnostics(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)

    diagnostics = _diagnostics(await _get_diagnostics(mcp_server, job.bearer, job.customer_id))

    assert diagnostics["customer_id"] == str(job.customer_id)
    assert diagnostics["api_keys"] == []
    assert diagnostics["failure_summary"] == []
    assert diagnostics["recent_failures"] == []


@pytest.mark.anyio
async def test_other_customer_diagnostics_are_not_accessible(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    assigned_customer_id = grant_customer_access(session_factory, ENGINEER_ID, "CUST-2002")
    unassigned_customer_id = add_customer(session_factory, "CUST-3003")
    for customer_id, prefix in (
        (assigned_customer_id, "ak_assigned"),
        (unassigned_customer_id, "ak_unassigned"),
    ):
        _add_api_authentication_data(session_factory, customer_id, prefix)

    for customer_id in (assigned_customer_id, unassigned_customer_id, uuid.uuid4()):
        result = await _get_diagnostics(mcp_server, job.bearer, customer_id)
        assert CUSTOMER_NOT_ACCESSIBLE in error_text(result)
        assert "ak_" not in result.model_dump_json()


@pytest.mark.anyio
async def test_revoking_access_prevents_subsequent_calls(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    _add_api_authentication_data(session_factory, job.customer_id, "ak_live")

    async with mcp_client(mcp_server, job.bearer) as client:
        arguments = {"customer_id": str(job.customer_id)}
        before = await client.call_tool(TOOL, arguments)
        revoke_customer_access(session_factory, ENGINEER_ID, job.customer_id)
        after = await client.call_tool(TOOL, arguments)

    assert before.is_error is False
    assert CUSTOMER_NOT_ACCESSIBLE in error_text(after)
    assert "ak_live" not in after.model_dump_json()


@pytest.mark.anyio
async def test_responses_and_logs_expose_no_secrets(
    mcp_server: RunningServer, session_factory: sessionmaker[Session], migrated_database_url: URL
) -> None:
    job = start_job(session_factory)
    _add_api_authentication_data(session_factory, job.customer_id, "ak_live")
    secrets = [str(job.lease_token), migrated_database_url.render_as_string(hide_password=False)]
    if migrated_database_url.password:
        secrets.append(migrated_database_url.password)

    allowed = await _get_diagnostics(mcp_server, job.bearer, job.customer_id)
    denied = await _get_diagnostics(mcp_server, job.bearer, uuid.uuid4())
    logs = mcp_server.stop()

    assert allowed.is_error is False
    for result in (allowed, denied):
        serialized = result.model_dump_json()
        for value in (*secrets, str(ENGINEER_ID), "postgresql"):
            assert value not in serialized
    for secret in secrets:
        assert secret not in logs
    assert "API authentication diagnostics retrieved" in logs


def test_failure_cannot_reference_another_customers_key(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    other_customer_id = add_customer(session_factory, "CUST-2002")
    with session_factory.begin() as session:
        other_key = ApiKey(
            customer_id=other_customer_id, name="Other", key_prefix="ak_other", scopes=[]
        )
        session.add(other_key)
        session.flush()
        other_key_id = other_key.id

    with pytest.raises(IntegrityError), session_factory.begin() as session:
        session.add(
            AuthenticationFailure(
                customer_id=customer_id,
                api_key_id=other_key_id,
                reason="revoked_key",
                endpoint="GET /v1/reports",
                occurred_at=datetime.now(UTC),
            )
        )


def _add_failures(session: Session, customer_id: uuid.UUID, offsets: dict[str, timedelta]) -> None:
    """Add failures at ``now() - offset``, named by endpoint, in the session's transaction."""
    session.add_all(
        AuthenticationFailure(
            customer_id=customer_id,
            reason="unknown_key",
            endpoint=endpoint,
            occurred_at=func.now() - offset,
        )
        for endpoint, offset in offsets.items()
    )
    session.flush()


def test_failures_are_counted_from_the_start_to_the_end_of_the_period_inclusive(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    microsecond = timedelta(microseconds=1)

    # now() is fixed for the transaction, so the diagnostics see the same clock.
    with session_factory.begin() as session:
        _add_failures(
            session,
            customer_id,
            {
                "future": -microsecond,
                "far-future": -timedelta(days=1),
                "end": timedelta(0),
                "start": FAILURE_LOOKBACK,
                "before-start": FAILURE_LOOKBACK + microsecond,
            },
        )
        diagnostics = get_api_authentication_diagnostics(session, customer_id)

    assert diagnostics is not None
    assert diagnostics.failures_since == diagnostics.generated_at - FAILURE_LOOKBACK
    assert [f.endpoint for f in diagnostics.recent_failures] == ["end", "start"]
    [summary] = diagnostics.failure_summary
    assert summary.count == 2
    assert summary.first_occurred_at == diagnostics.failures_since
    assert summary.last_occurred_at == diagnostics.generated_at


def test_recent_failures_are_the_newest_twenty_of_the_period(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    count = RECENT_FAILURE_LIMIT + 5

    with session_factory.begin() as session:
        _add_failures(
            session,
            customer_id,
            {f"failure-{minutes}": timedelta(minutes=minutes) for minutes in range(count)}
            | {"future": -timedelta(minutes=1)},
        )
        diagnostics = get_api_authentication_diagnostics(session, customer_id)

    assert diagnostics is not None
    assert [f.endpoint for f in diagnostics.recent_failures] == [
        f"failure-{minutes}" for minutes in range(RECENT_FAILURE_LIMIT)
    ]
    # Counts cover every failure in the period, not only the listed ones.
    assert [s.count for s in diagnostics.failure_summary] == [count]
