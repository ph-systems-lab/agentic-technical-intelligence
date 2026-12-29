"""End-to-end tests of the ``get_service_incidents`` MCP tool against PostgreSQL.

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

from agentic_technical_intelligence.incidents.models import (
    Incident,
    IncidentCustomer,
    IncidentService,
    IncidentUpdate,
)
from agentic_technical_intelligence.incidents.service_incidents import (
    INCIDENT_LIMIT,
    MAX_SUMMARY_LENGTH,
    MAX_TITLE_LENGTH,
    MAX_UPDATE_MESSAGE_LENGTH,
    RESOLVED_LOOKBACK,
    TRUNCATION_MARKER,
    UPDATE_LIMIT,
    get_service_incidents,
)
from agentic_technical_intelligence.investigations.context import build_model_context
from agentic_technical_intelligence.investigations.limits import DEFAULT_MAX_CONTEXT_TOKENS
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

TOOL = "get_service_incidents"
SECRET = "Hunter2-incident-9f3k"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def mcp_server(migrated_database_url: URL) -> Iterator[RunningServer]:
    with running_mcp_server(migrated_database_url) as server:
        yield server


def _add_incident(
    session: Session,
    reference: str,
    *,
    services: tuple[str, ...] = ("api",),
    customers: tuple[uuid.UUID, ...] = (),
    status: str = "investigating",
    started_ago: timedelta = timedelta(hours=1),
    resolved_ago: timedelta | None = None,
    updates: tuple[tuple[str, str, timedelta], ...] = (),
    **fields: Any,
) -> uuid.UUID:
    """Add an incident affecting all customers, or only ``customers`` if any are given."""
    now = datetime.now(UTC)
    incident = Incident(
        reference=reference,
        title=fields.pop("title", f"{reference} title"),
        status=status,
        impact=fields.pop("impact", "major"),
        summary=fields.pop("summary", f"{reference} summary"),
        affects_all_customers=not customers,
        started_at=now - started_ago,
        resolved_at=None if resolved_ago is None else now - resolved_ago,
        **fields,
    )
    session.add(incident)
    session.flush()
    session.add_all(IncidentService(incident_id=incident.id, service=s) for s in services)
    session.add_all(IncidentCustomer(incident_id=incident.id, customer_id=c) for c in customers)
    session.add_all(
        IncidentUpdate(incident_id=incident.id, status=s, message=m, posted_at=now - ago)
        for s, m, ago in updates
    )
    session.flush()
    return incident.id


@dataclass(frozen=True)
class IncidentData:
    own_dashboard_id: uuid.UUID
    global_auth_id: uuid.UUID


def _add_incident_data(
    session_factory: sessionmaker[Session], customer_id: uuid.UUID, other_customer_id: uuid.UUID
) -> IncidentData:
    """Add incidents for a customer, another customer, and all customers.

    The customer has an ongoing dashboard incident with two updates. All
    customers have an identified authentication incident, a reporting incident
    resolved two days ago, and an import incident resolved before the period.
    The other customer alone has an ongoing integration incident.
    """
    with session_factory.begin() as session:
        own = _add_incident(
            session,
            "INC-1",
            services=("dashboards", "api"),
            customers=(customer_id,),
            status="identified",
            started_ago=timedelta(hours=3),
            updates=(
                ("investigating", "Investigating slow dashboards.", timedelta(hours=3)),
                ("identified", "A storage failover slowed one cluster.", timedelta(hours=1)),
            ),
        )
        auth = _add_incident(
            session,
            "INC-2",
            services=("api", "authentication"),
            status="identified",
            started_ago=timedelta(hours=2),
        )
        _add_incident(
            session,
            "INC-3",
            services=("reporting",),
            status="resolved",
            started_ago=timedelta(days=2, hours=1),
            resolved_ago=timedelta(days=2),
        )
        _add_incident(
            session,
            "INC-4",
            services=("data_imports",),
            status="resolved",
            started_ago=timedelta(days=12),
            resolved_ago=timedelta(days=11),
        )
        _add_incident(
            session,
            "INC-OTHER",
            services=("integrations",),
            customers=(other_customer_id,),
            title="other customer incident",
        )
        return IncidentData(own, auth)


async def _call(
    server: RunningServer, authorization: str, customer_id: object, **filters: str
) -> CallToolResult:
    async with mcp_client(server, authorization) as client:
        return await client.call_tool(TOOL, {"customer_id": str(customer_id), **filters})


def _incidents(result: CallToolResult) -> dict[str, Any]:
    assert result.is_error is False
    assert result.structured_content is not None
    return result.structured_content


@pytest.mark.anyio
async def test_authorized_call_returns_incidents_relevant_to_the_customer(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    other_customer_id = add_customer(session_factory, "CUST-2002")
    data = _add_incident_data(session_factory, job.customer_id, other_customer_id)

    result = _incidents(await _call(mcp_server, job.bearer, job.customer_id))

    assert result["customer_id"] == str(job.customer_id)
    assert (result["status"], result["service"]) == (None, None)
    # Newest first; the import incident resolved before the period is not listed.
    assert result["incident_count"] == 3
    incidents = result["incidents"]
    assert [i["reference"] for i in incidents] == ["INC-2", "INC-1", "INC-3"]
    own = incidents[1]
    assert own["incident_id"] == str(data.own_dashboard_id)
    assert own["status"] == "identified"
    assert own["impact"] == "major"
    assert own["affected_services"] == ["api", "dashboards"]
    assert own["affects_all_customers"] is False
    assert own["summary"] == "INC-1 summary"
    assert own["resolved_at"] is None
    assert [u["message"] for u in own["latest_updates"]] == [
        "A storage failover slowed one cluster.",
        "Investigating slow dashboards.",
    ]
    assert own["latest_updates"][0]["status"] == "identified"
    assert incidents[0]["affects_all_customers"] is True
    resolved = incidents[2]
    assert resolved["status"] == "resolved"
    assert resolved["started_at"] < resolved["resolved_at"]
    assert result["resolved_since"] < resolved["resolved_at"] < result["generated_at"]
    serialized = str(result)
    for value in ("INC-OTHER", "other customer", str(other_customer_id)):
        assert value not in serialized


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"status": "identified"}, ["INC-2", "INC-1"]),
        ({"status": "resolved"}, ["INC-3"]),
        ({"status": "monitoring"}, []),
        ({"service": "api"}, ["INC-2", "INC-1"]),
        ({"service": "dashboards"}, ["INC-1"]),
        # Only another customer's incident affects integrations.
        ({"service": "integrations"}, []),
        ({"status": "identified", "service": "authentication"}, ["INC-2"]),
    ],
    ids=[
        "status",
        "resolved",
        "no-match",
        "service",
        "own-service",
        "other-customer-service",
        "status-and-service",
    ],
)
async def test_filters_return_the_expected_incidents(
    mcp_server: RunningServer,
    session_factory: sessionmaker[Session],
    filters: dict[str, str],
    expected: list[str],
) -> None:
    job = start_job(session_factory)
    _add_incident_data(session_factory, job.customer_id, add_customer(session_factory, "CUST-2002"))

    result = _incidents(await _call(mcp_server, job.bearer, job.customer_id, **filters))

    assert [i["reference"] for i in result["incidents"]] == expected
    assert result["incident_count"] == len(expected)
    assert (result["status"], result["service"]) == (
        filters.get("status"),
        filters.get("service"),
    )


@pytest.mark.anyio
async def test_customer_without_relevant_incidents_gets_an_empty_list(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)

    result = _incidents(await _call(mcp_server, job.bearer, job.customer_id))

    assert result["incident_count"] == 0
    assert result["incidents"] == []


@pytest.mark.anyio
async def test_unknown_filter_value_is_rejected(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)

    result = await _call(mcp_server, job.bearer, job.customer_id, service="billing")

    assert "validation error" in error_text(result).lower()


@pytest.mark.anyio
async def test_other_customers_incidents_are_not_accessible(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    assigned_customer_id = grant_customer_access(session_factory, ENGINEER_ID, "CUST-2002")
    unassigned_customer_id = add_customer(session_factory, "CUST-3003")
    with session_factory.begin() as session:
        _add_incident(session, "INC-ASSIGNED", customers=(assigned_customer_id,))
        _add_incident(session, "INC-UNASSIGNED", customers=(unassigned_customer_id,))

    # Being assigned the customer does not reach it through another customer's investigation.
    for customer_id in (assigned_customer_id, unassigned_customer_id, uuid.uuid4()):
        result = await _call(mcp_server, job.bearer, customer_id)
        assert CUSTOMER_NOT_ACCESSIBLE in error_text(result)
        assert "INC-" not in result.model_dump_json()


@pytest.mark.anyio
async def test_revoking_access_prevents_subsequent_calls(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    job = start_job(session_factory)
    with session_factory.begin() as session:
        _add_incident(session, "INC-OWN", customers=(job.customer_id,))

    async with mcp_client(mcp_server, job.bearer) as client:
        arguments = {"customer_id": str(job.customer_id)}
        before = await client.call_tool(TOOL, arguments)
        revoke_customer_access(session_factory, ENGINEER_ID, job.customer_id)
        after = await client.call_tool(TOOL, arguments)

    assert [i["reference"] for i in _incidents(before)["incidents"]] == ["INC-OWN"]
    assert CUSTOMER_NOT_ACCESSIBLE in error_text(after)
    assert "INC-OWN" not in after.model_dump_json()


@pytest.mark.anyio
async def test_free_text_is_redacted_and_responses_and_logs_expose_no_secrets(
    mcp_server: RunningServer, session_factory: sessionmaker[Session], migrated_database_url: URL
) -> None:
    job = start_job(session_factory)
    with session_factory.begin() as session:
        _add_incident(
            session,
            "INC-LEAK",
            title=f"Webhook failures via https://ops:{SECRET}@hooks.example.com",
            summary=f"Retries failed with api_key={SECRET} and stopped.",
            updates=(
                ("investigating", f"Rotated token={SECRET} for webhooks.", timedelta(minutes=5)),
            ),
        )
    secrets = [SECRET, str(job.lease_token), migrated_database_url.render_as_string(False)]

    allowed = await _call(mcp_server, job.bearer, job.customer_id)
    denied = await _call(mcp_server, job.bearer, uuid.uuid4())
    logs = mcp_server.stop()

    [incident] = _incidents(allowed)["incidents"]
    assert incident["title"] == "Webhook failures via https://[redacted]@hooks.example.com"
    assert incident["summary"] == "Retries failed with api_key=[redacted] and stopped."
    assert incident["latest_updates"][0]["message"] == "Rotated token=[redacted] for webhooks."
    for result in (allowed, denied):
        serialized = result.model_dump_json()
        for value in (*secrets, str(ENGINEER_ID), "postgresql"):
            assert value not in serialized
    for secret in secrets:
        assert secret not in logs
    assert "Service incidents retrieved" in logs


def _add_global_incidents(session: Session, started_ago: dict[str, timedelta]) -> None:
    """Add ongoing incidents started at ``now() - offset``, named by reference."""
    for reference, offset in started_ago.items():
        session.add(
            Incident(
                reference=reference,
                title=reference,
                status="investigating",
                impact="minor",
                summary=reference,
                affects_all_customers=True,
                started_at=func.now() - offset,
            )
        )
    session.flush()


def test_incidents_are_listed_from_their_start_and_until_resolved_in_the_period(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    microsecond = timedelta(microseconds=1)

    # now() is fixed for the transaction, so the lookup sees the same clock.
    with session_factory.begin() as session:
        _add_global_incidents(session, {"future": -microsecond, "started-now": timedelta(0)})
        for reference, resolved_ago in {
            "resolved-at-start": RESOLVED_LOOKBACK,
            "resolved-before-start": RESOLVED_LOOKBACK + microsecond,
        }.items():
            session.add(
                Incident(
                    reference=reference,
                    title=reference,
                    status="resolved",
                    impact="minor",
                    summary=reference,
                    affects_all_customers=True,
                    started_at=func.now() - timedelta(days=30),
                    resolved_at=func.now() - resolved_ago,
                )
            )
        session.flush()
        result = get_service_incidents(session, customer_id)

    assert result is not None
    assert result.resolved_since == result.generated_at - RESOLVED_LOOKBACK
    assert [i.reference for i in result.incidents] == ["started-now", "resolved-at-start"]


def test_listed_incidents_and_updates_are_the_newest_within_their_limits(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    count = INCIDENT_LIMIT + 3

    with session_factory.begin() as session:
        _add_global_incidents(
            session, {f"INC-{minutes}": timedelta(minutes=minutes) for minutes in range(count)}
        )
        newest_id = session.query(Incident.id).filter(Incident.reference == "INC-0").scalar()
        session.add_all(
            IncidentUpdate(
                incident_id=newest_id,
                status="investigating",
                message=f"update-{minutes}",
                posted_at=func.now() - timedelta(minutes=minutes),
            )
            for minutes in range(UPDATE_LIMIT + 2)
        )
        session.flush()
        result = get_service_incidents(session, customer_id)

    assert result is not None
    assert [i.reference for i in result.incidents] == [
        f"INC-{minutes}" for minutes in range(INCIDENT_LIMIT)
    ]
    # The count covers every relevant incident, not only the listed ones.
    assert result.incident_count == count
    assert [u.message for u in result.incidents[0].latest_updates] == [
        f"update-{minutes}" for minutes in range(UPDATE_LIMIT)
    ]


def test_unknown_customer_returns_none(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        assert get_service_incidents(session, uuid.uuid4()) is None


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "resolved"},
        {"status": "investigating", "resolved_at": datetime.now(UTC)},
        {"status": "open"},
        {"impact": "severe"},
        {
            "status": "resolved",
            "started_at": datetime.now(UTC),
            "resolved_at": datetime.now(UTC) - timedelta(hours=1),
        },
    ],
    ids=[
        "resolved-without-time",
        "ongoing-with-resolution-time",
        "unknown-status",
        "unknown-impact",
        "resolved-before-start",
    ],
)
def test_incident_constraints_are_enforced(
    session_factory: sessionmaker[Session], fields: dict[str, Any]
) -> None:
    values = {
        "reference": "INC-1",
        "title": "title",
        "status": "investigating",
        "impact": "minor",
        "summary": "summary",
        "affects_all_customers": True,
        "started_at": datetime.now(UTC) - timedelta(days=1),
    } | fields

    with pytest.raises(IntegrityError), session_factory.begin() as session:
        session.add(Incident(**values))


def test_unknown_service_is_rejected(session_factory: sessionmaker[Session]) -> None:
    with session_factory.begin() as session:
        incident_id = _add_incident(session, "INC-1")

    with pytest.raises(IntegrityError), session_factory.begin() as session:
        session.add(IncidentService(incident_id=incident_id, service="billing"))


def test_oversized_incident_text_is_bounded_and_the_result_still_fits_the_model_context(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    with session_factory.begin() as session:
        incident_id = _add_incident(
            session,
            "INC-HUGE",
            services=("dashboards", "api"),
            customers=(customer_id,),
            status="identified",
            impact="critical",
            title="t" * 5_000,
            summary="Dashboards time out. " + "s" * 50_000,
            updates=(("identified", "u" * 10_000, timedelta(minutes=5)),),
        )
        result = get_service_incidents(session, customer_id)

    assert result is not None
    [incident] = result.incidents
    assert len(incident.title) == MAX_TITLE_LENGTH
    assert len(incident.summary) == MAX_SUMMARY_LENGTH
    assert incident.summary.startswith("Dashboards time out. ")
    [update] = incident.latest_updates
    assert len(update.message) == MAX_UPDATE_MESSAGE_LENGTH
    for text in (incident.title, incident.summary, update.message):
        assert text.endswith(TRUNCATION_MARKER)
    # Structured diagnostic information is kept in full.
    assert incident.incident_id == incident_id
    assert (incident.status, incident.impact) == ("identified", "critical")
    assert incident.affected_services == ["api", "dashboards"]
    assert incident.started_at is not None and update.posted_at is not None

    # The agent sees the whole result, not a summary without the tool's data.
    evidence = {
        "id": "00000000-0000-0000-0000-000000000001",
        "source": f"mcp:{TOOL}",
        "summary": f"Result of tool {TOOL}.",
        "outcome": "observed",
        "observed_at": result.generated_at.isoformat(),
        "data": result.model_dump(mode="json"),
    }
    context = build_model_context(
        "Dashboards do not load.", [evidence], str(customer_id), 3, DEFAULT_MAX_CONTEXT_TOKENS
    )
    assert (context.stats.shown, context.stats.summarized) == (1, 0)
    assert str(incident_id) in context.messages[1].content
