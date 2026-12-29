"""End-to-end tests of the ``get_customer`` MCP tool against PostgreSQL.

The MCP server runs as a separate process, as in deployment, and is called over
Streamable HTTP with the lease token of a running job as its bearer credential.
"""

import uuid
from collections.abc import Callable, Iterator

import pytest
from mcp.types import CallToolResult
from sqlalchemy import URL, text, update
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.identity.models import Role
from agentic_technical_intelligence.investigations.job_queue import (
    claim_next_job,
    complete_job,
    fail_job,
)
from agentic_technical_intelligence.investigations.models import Job
from agentic_technical_intelligence.mcp_server.customer_tools import (
    CUSTOMER_NOT_ACCESSIBLE,
    NOT_AUTHENTICATED,
)

from .access_helpers import add_customer, grant_customer_access, revoke_customer_access, set_roles
from .mcp_helpers import (
    ENGINEER_ID,
    RunningJob,
    RunningServer,
    error_text,
    mcp_client,
    running_mcp_server,
    start_job,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def mcp_server(migrated_database_url: URL) -> Iterator[RunningServer]:
    with running_mcp_server(migrated_database_url) as server:
        yield server


async def _get_customer(
    server: RunningServer, authorization: str | None, customer_id: object
) -> CallToolResult:
    async with mcp_client(server, authorization) as client:
        return await client.call_tool("get_customer", {"customer_id": str(customer_id)})


@pytest.mark.anyio
async def test_authorized_call_returns_investigation_customer_account(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)

    result = await _get_customer(mcp_server, job.bearer, job.customer_id)

    assert result.is_error is False
    assert result.structured_content is not None
    assert set(result.structured_content) == {"customer_id", "reference", "name", "customer_since"}
    assert result.structured_content["customer_id"] == str(job.customer_id)
    assert result.structured_content["reference"] == "CUST-1001"
    assert result.structured_content["name"] == "Customer CUST-1001"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "authorization",
    [None, "Bearer not-a-uuid", f"Bearer {uuid.uuid4()}", "Basic dXNlcjpwYXNz"],
    ids=["missing", "malformed", "unknown-token", "other-scheme"],
)
async def test_call_without_running_job_credential_is_rejected(
    mcp_server: RunningServer, session_factory: sessionmaker[Session], authorization: str | None
) -> None:
    job = start_job(session_factory)

    result = await _get_customer(mcp_server, authorization, job.customer_id)

    assert error_text(result) == (
        f"Error executing tool get_customer: access_denied: {NOT_AUTHENTICATED}"
    )


@pytest.mark.anyio
async def test_engineer_identity_cannot_be_used_as_credential(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)

    result = await _get_customer(mcp_server, f"Bearer {ENGINEER_ID}", job.customer_id)

    assert NOT_AUTHENTICATED in error_text(result)


@pytest.mark.anyio
async def test_other_customer_is_not_accessible_even_if_assigned(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    other_customer_id = grant_customer_access(session_factory, ENGINEER_ID, "CUST-2002")
    unassigned_customer_id = add_customer(session_factory, "CUST-3003")

    for customer_id in (other_customer_id, unassigned_customer_id):
        result = await _get_customer(mcp_server, job.bearer, customer_id)
        assert CUSTOMER_NOT_ACCESSIBLE in error_text(result)
        assert "CUST-2002" not in result.model_dump_json()


@pytest.mark.anyio
async def test_unknown_customer_id_is_reported_as_not_accessible(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)

    result = await _get_customer(mcp_server, job.bearer, uuid.uuid4())

    assert CUSTOMER_NOT_ACCESSIBLE in error_text(result)


@pytest.mark.anyio
async def test_revoking_access_prevents_subsequent_calls(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)

    async with mcp_client(mcp_server, job.bearer) as client:
        arguments = {"customer_id": str(job.customer_id)}
        before = await client.call_tool("get_customer", arguments)
        revoke_customer_access(session_factory, ENGINEER_ID, job.customer_id)
        after = await client.call_tool("get_customer", arguments)

    assert before.is_error is False
    assert CUSTOMER_NOT_ACCESSIBLE in error_text(after)


@pytest.mark.anyio
async def test_removing_role_prevents_subsequent_calls(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    set_roles(session_factory, ENGINEER_ID, [Role.ADMIN])

    result = await _get_customer(mcp_server, job.bearer, job.customer_id)

    assert CUSTOMER_NOT_ACCESSIBLE in error_text(result)


@pytest.mark.anyio
@pytest.mark.parametrize("finish", [complete_job, fail_job], ids=["completed", "failed"])
async def test_credential_stops_working_when_job_finishes(
    mcp_server: RunningServer,
    session_factory: sessionmaker[Session],
    finish: Callable[[Session, int, uuid.UUID], None],
) -> None:
    job = start_job(session_factory)
    with session_factory.begin() as session:
        finish(session, job.job_id, job.lease_token)

    result = await _get_customer(mcp_server, job.bearer, job.customer_id)

    assert NOT_AUTHENTICATED in error_text(result)


@pytest.mark.anyio
async def test_previous_credential_stops_working_when_job_is_reclaimed(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    stale = start_job(session_factory)
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == stale.job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )
    with session_factory.begin() as session:
        reclaimed = claim_next_job(session)
        assert reclaimed is not None and reclaimed.lease_token is not None
        current = RunningJob(reclaimed.id, reclaimed.lease_token, stale.customer_id)

    stale_result = await _get_customer(mcp_server, stale.bearer, stale.customer_id)
    current_result = await _get_customer(mcp_server, current.bearer, current.customer_id)

    assert NOT_AUTHENTICATED in error_text(stale_result)
    assert current_result.is_error is False


@pytest.mark.anyio
async def test_credential_stops_working_when_lease_expires(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job.job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )

    result = await _get_customer(mcp_server, job.bearer, job.customer_id)

    assert NOT_AUTHENTICATED in error_text(result)


@pytest.mark.anyio
async def test_legacy_investigation_without_initiator_is_rejected(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory, engineer_id=None)

    result = await _get_customer(mcp_server, job.bearer, job.customer_id)

    assert NOT_AUTHENTICATED in error_text(result)


@pytest.mark.anyio
async def test_responses_and_logs_expose_no_secrets(
    mcp_server: RunningServer, session_factory: sessionmaker[Session], migrated_database_url: URL
) -> None:
    job = start_job(session_factory)
    #  Secrets that must not appear in responses or logs. CI's database has no password.
    secrets = [
        str(job.lease_token),
        migrated_database_url.render_as_string(hide_password=False),
    ]
    if migrated_database_url.password:
        secrets.append(migrated_database_url.password)

    allowed = await _get_customer(mcp_server, job.bearer, job.customer_id)
    denied = await _get_customer(mcp_server, job.bearer, uuid.uuid4())
    logs = mcp_server.stop()

    for result in (allowed, denied):
        serialized = result.model_dump_json()
        # Responses must not reveal the engineer or the database either.
        for value in (*secrets, str(ENGINEER_ID), "postgresql"):
            assert value not in serialized
    for secret in secrets:
        assert secret not in logs
    assert "Tool call denied: reason=customer outside investigation" in logs
