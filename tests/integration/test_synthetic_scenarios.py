"""Tests that the MCP tools expose the evidence of the synthetic investigation scenarios.

The synthetic dataset is seeded, and each scenario's customer is investigated
through the MCP server, running as a separate process and called over
Streamable HTTP with the lease token of a running job, as in deployment. The
assertions follow ``data/synthetic/ground_truth/scenarios.json``, which only
tests read; the evidence must be visible within the tools' current lookbacks.
"""

import json
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Any

import pytest
from seed_synthetic import (
    DATA_DIR,
    DATASET,
    seed_synthetic_data,
    synthetic_customer_id,
    synthetic_incident_id,
    synthetic_record_id,
    synthetic_update_id,
)
from sqlalchemy import URL
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.models import AuthenticationFailure, ImportJob
from agentic_technical_intelligence.incidents.models import IncidentUpdate
from agentic_technical_intelligence.mcp_server.customer_tools import CUSTOMER_NOT_ACCESSIBLE

from .access_helpers import grant_customer_access
from .mcp_helpers import (
    ENGINEER_ID,
    RunningServer,
    error_text,
    mcp_client,
    running_mcp_server,
    start_job,
)

pytestmark = pytest.mark.integration

SCENARIOS = json.loads((DATA_DIR / "ground_truth" / "scenarios.json").read_text())["scenarios"]
ALL_TOOLS = (
    "get_api_authentication_diagnostics",
    "get_import_diagnostics",
    "get_service_incidents",
)
INCIDENT_SLUGS = {scoped.incident.reference: scoped.incident.slug for scoped in DATASET.incidents}
# Records that exist for the scenario's customer, or for another customer, but that the
# agent must not see: older than the lookbacks, resolved long ago, or another customer's.
HIDDEN_DISTRACTORS = {
    "SYN-IMPORT-001": ["import_job:CUST-2002/lf-orders-transient-old", "incident:INC-9204"],
    "SYN-AUTH-003": ["authentication_failure:CUST-2007/ap-unknown-old"],
    "SYN-AUTH-004": ["authentication_failure:CUST-2008/pb-old-revoked"],
    "SYN-INCIDENT-002": ["incident:INC-9301", "incident:INC-9201"],
    "SYN-INCIDENT-003": ["incident:INC-9206", "incident:INC-9205"],
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def mcp_server(migrated_database_url: URL) -> Iterator[RunningServer]:
    with running_mcp_server(migrated_database_url) as server:
        yield server


async def _call_tools(
    server: RunningServer, session_factory: sessionmaker[Session], reference: str, *tools: str
) -> list[dict[str, Any]]:
    """Seed the dataset, start an investigation of ``reference``, and call each tool."""
    seed_synthetic_data(session_factory)
    job = start_job(session_factory, customer_reference=reference)
    results = []
    async with mcp_client(server, job.bearer) as client:
        for tool in tools:
            result = await client.call_tool(tool, {"customer_id": str(job.customer_id)})
            assert result.is_error is False, tool
            assert result.structured_content is not None
            results.append(result.structured_content)
    return results


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value)


@pytest.mark.anyio
async def test_auth_scenario_shows_the_revoked_export_key_and_its_401s(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    auth, incidents = await _call_tools(
        mcp_server,
        session_factory,
        "CUST-2001",
        "get_api_authentication_diagnostics",
        "get_service_incidents",
    )

    keys = {key["name"]: key for key in auth["api_keys"]}
    export = keys["Warehouse export production"]
    assert export["api_key_id"] == str(synthetic_record_id("CUST-2001", "key", "ns-export-prod"))
    assert export["status"] == "revoked"
    assert keys["Reporting read service"]["status"] == "active"
    summary = {s["reason"]: s["count"] for s in auth["failure_summary"]}
    # The unknown-key request is noise; older failures are outside the period.
    assert summary == {"revoked_key": 4, "unknown_key": 1}
    revoked = [f for f in auth["recent_failures"] if f["reason"] == "revoked_key"]
    assert {(f["api_key_id"], f["endpoint"]) for f in revoked} == {
        (export["api_key_id"], "POST /v1/exports")
    }
    assert all(_time(export["revoked_at"]) < _time(f["occurred_at"]) for f in revoked)
    # No HTTP status or request ID links the logged failures to the customer's reports.
    assert {field for f in revoked for field in f} == {
        "occurred_at",
        "reason",
        "endpoint",
        "api_key_id",
        "key_prefix",
    }
    # No ongoing incident explains the failures.
    assert [(i["reference"], i["status"]) for i in incidents["incidents"]] == [
        ("INC-9202", "resolved")
    ]


@pytest.mark.anyio
async def test_import_scenario_shows_the_orders_schema_mismatch_after_earlier_success(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    imports, incidents = await _call_tools(
        mcp_server, session_factory, "CUST-2002", "get_import_diagnostics", "get_service_incidents"
    )

    integrations = {i["name"]: i for i in imports["integrations"]}
    orders = integrations["Daily orders export"]
    assert orders["integration_id"] == str(
        synthetic_record_id("CUST-2002", "integration", "lf-orders")
    )
    assert orders["status"] == "active"
    # The older source outage is outside the period.
    assert imports["failed_import_count"] == 3
    jobs = imports["import_jobs"]
    assert {(j["integration_id"], j["failure_reason"]) for j in jobs} == {
        (orders["integration_id"], "schema_mismatch")
    }
    assert all(
        "'order_date'" in j["error_summary"] and "'orderDate'" in j["error_summary"] for j in jobs
    )
    first_failure = min(_time(j["created_at"]) for j in jobs)
    assert _time(orders["last_succeeded_at"]) < first_failure
    assert _time(orders["last_failed_at"]) == max(_time(j["finished_at"]) for j in jobs)
    # The customer's other active feed is succeeding.
    accounts = integrations["Customer accounts"]
    assert accounts["last_failed_at"] is None and accounts["last_succeeded_at"] is not None
    assert [i["reference"] for i in incidents["incidents"]] == ["INC-9202"]


@pytest.mark.anyio
async def test_incident_scenario_shows_the_ongoing_analytics_incident(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    incidents, imports, auth = await _call_tools(
        mcp_server,
        session_factory,
        "CUST-2003",
        "get_service_incidents",
        "get_import_diagnostics",
        "get_api_authentication_diagnostics",
    )

    ongoing = incidents["incidents"][0]
    assert (ongoing["reference"], ongoing["status"], ongoing["resolved_at"]) == (
        "INC-9201",
        "identified",
        None,
    )
    assert ongoing["affected_services"] == ["api", "dashboards"]
    assert ongoing["affects_all_customers"] is False
    assert "HTTP 504" in ongoing["summary"]
    assert [u["status"] for u in ongoing["latest_updates"]] == [
        "identified",
        "identified",
        "investigating",
    ]
    assert [i["reference"] for i in incidents["incidents"][1:]] == ["INC-9202"]
    # Shipment imports are succeeding, and there are no recent authentication failures.
    assert imports["failed_import_count"] == 0
    tracking = {i["name"]: i for i in imports["integrations"]}["Shipment tracking feed"]
    since_success = _time(imports["generated_at"]) - _time(tracking["last_succeeded_at"])
    assert timedelta(days=1) < since_success < timedelta(days=3)
    # The latest success predates the incident: imports are not shown succeeding during it.
    assert _time(tracking["last_succeeded_at"]) < _time(ongoing["started_at"])
    assert auth["failure_summary"] == []


def _key_id(reference: str, slug: str) -> str:
    return str(synthetic_record_id(reference, "key", slug))


def _summary(auth: dict[str, Any]) -> dict[str, int]:
    return {s["reason"]: s["count"] for s in auth["failure_summary"]}


def _references(incidents: dict[str, Any]) -> list[str]:
    return [i["reference"] for i in incidents["incidents"]]


@pytest.mark.anyio
async def test_scope_scenario_shows_the_reader_key_used_for_exports(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    auth, incidents = await _call_tools(
        mcp_server,
        session_factory,
        "CUST-2006",
        "get_api_authentication_diagnostics",
        "get_service_incidents",
    )

    keys = {key["api_key_id"]: key for key in auth["api_keys"]}
    reader = keys[_key_id("CUST-2006", "hl-reporting")]
    export = keys[_key_id("CUST-2006", "hl-export")]
    assert (reader["status"], reader["scopes"]) == ("active", ["reports:read"])
    assert export["status"] == "active" and "exports:write" in export["scopes"]
    # The older unknown-key failure is outside the period.
    assert _summary(auth) == {"insufficient_scope": 3, "missing_credentials": 1}
    scope = [f for f in auth["recent_failures"] if f["reason"] == "insufficient_scope"]
    assert {(f["api_key_id"], f["endpoint"]) for f in scope} == {
        (reader["api_key_id"], "POST /v1/exports")
    }
    # The customer's ongoing dashboard incident is visible, but concerns dashboards only.
    ongoing = incidents["incidents"][0]
    assert (ongoing["reference"], ongoing["affected_services"]) == ("INC-9301", ["dashboards"])
    assert _references(incidents) == ["INC-9301", "INC-9202"]


@pytest.mark.anyio
async def test_ambiguous_auth_scenario_shows_unattributed_failures_and_active_keys(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    [auth] = await _call_tools(
        mcp_server, session_factory, "CUST-2007", "get_api_authentication_diagnostics"
    )

    assert {key["status"] for key in auth["api_keys"]} == {"active"}
    # The older unknown-key failure is outside the period; nothing names a key or an expiry.
    assert _summary(auth) == {"missing_credentials": 2, "unknown_key": 2}
    assert {(f["api_key_id"], f["endpoint"]) for f in auth["recent_failures"]} == {
        (None, "GET /v1/payments")
    }


@pytest.mark.anyio
async def test_no_recent_failure_scenario_hides_the_historical_revoked_key_failure(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    [auth] = await _call_tools(
        mcp_server, session_factory, "CUST-2008", "get_api_authentication_diagnostics"
    )

    statuses = {key["api_key_id"]: key["status"] for key in auth["api_keys"]}
    assert statuses == {
        _key_id("CUST-2008", "pb-current"): "active",
        _key_id("CUST-2008", "pb-retired"): "revoked",
    }
    assert auth["failure_summary"] == [] and auth["recent_failures"] == []


@pytest.mark.anyio
async def test_partial_import_scenario_shows_imported_and_rejected_rows(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    [imports] = await _call_tools(
        mcp_server, session_factory, "CUST-2009", "get_import_diagnostics"
    )

    catalog_id = str(synthetic_record_id("CUST-2009", "integration", "jm-catalog"))
    assert imports["failed_import_count"] == 3
    jobs = imports["import_jobs"]
    assert {(j["integration_id"], j["status"], j["failure_reason"]) for j in jobs} == {
        (catalog_id, "partially_succeeded", "validation_errors")
    }
    assert all(j["rows_imported"] > 0 and j["rows_rejected"] > 0 for j in jobs)
    assert all(j["rows_total"] == j["rows_imported"] + j["rows_rejected"] for j in jobs)
    assert all("sku" in j["error_summary"] and "unit_price" in j["error_summary"] for j in jobs)
    sellers = {i["name"]: i for i in imports["integrations"]}["Seller directory"]
    assert sellers["last_failed_at"] is None and sellers["last_succeeded_at"] is not None


@pytest.mark.anyio
async def test_source_failure_scenario_shows_mixed_reasons_and_no_platform_incident(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    imports, incidents = await _call_tools(
        mcp_server, session_factory, "CUST-2010", "get_import_diagnostics", "get_service_incidents"
    )

    erp_id = str(synthetic_record_id("CUST-2010", "integration", "bm-erp"))
    jobs = imports["import_jobs"]
    assert [(j["integration_id"], j["failure_reason"]) for j in jobs] == [
        (erp_id, "timeout"),
        (erp_id, "source_unavailable"),
        (erp_id, "timeout"),
    ]
    assert "HTTP 503" in jobs[1]["error_summary"]
    # The fetches read no rows.
    assert {(j["rows_total"], j["rows_imported"]) for j in jobs} == {(None, None)}
    quality = {i["name"]: i for i in imports["integrations"]}["Quality inspection feed"]
    assert quality["last_failed_at"] is None
    # Only the unrelated, resolved reporting incident is returned.
    assert [(i["reference"], i["affected_services"]) for i in incidents["incidents"]] == [
        ("INC-9202", ["reporting"])
    ]


@pytest.mark.anyio
async def test_isolation_scenario_never_exposes_another_customers_incident(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    incidents, imports = await _call_tools(
        mcp_server, session_factory, "CUST-2011", "get_service_incidents", "get_import_diagnostics"
    )

    assert _references(incidents) == ["INC-9202"]
    assert imports["failed_import_count"] == 0
    # The engineer is assigned the affected customer, but this investigation is Vela's.
    vela_job = start_job(session_factory, customer_reference="CUST-2011")
    affected_id = grant_customer_access(session_factory, ENGINEER_ID, "CUST-2006")
    assert affected_id == synthetic_customer_id("CUST-2006")
    async with mcp_client(mcp_server, vela_job.bearer) as client:
        result = await client.call_tool("get_service_incidents", {"customer_id": str(affected_id)})
    assert CUSTOMER_NOT_ACCESSIBLE in error_text(result)
    dumped = result.model_dump_json()
    assert "INC-9301" not in dumped
    assert str(synthetic_incident_id("dashboard-rendering-scoped")) not in dumped


@pytest.mark.anyio
async def test_historical_incident_scenario_hides_the_old_dashboard_incident(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    [incidents] = await _call_tools(
        mcp_server, session_factory, "CUST-2004", "get_service_incidents"
    )

    # INC-9205 and INC-9206 affected this customer, but were resolved long ago.
    assert [(i["reference"], i["status"]) for i in incidents["incidents"]] == [
        ("INC-9202", "resolved")
    ]


@pytest.mark.anyio
async def test_intermittent_import_scenario_shows_recovery_after_the_latest_failure(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    imports, incidents = await _call_tools(
        mcp_server, session_factory, "CUST-2005", "get_import_diagnostics", "get_service_incidents"
    )

    events_id = str(synthetic_record_id("CUST-2005", "integration", "sm-events"))
    events = {i["integration_id"]: i for i in imports["integrations"]}[events_id]
    assert _time(events["last_succeeded_at"]) > _time(events["last_failed_at"])
    assert _time(events["last_failed_at"]) == max(
        _time(j["finished_at"]) for j in imports["import_jobs"]
    )
    # Successful jobs are not listed, only failed and partial ones.
    assert [(j["status"], j["failure_reason"]) for j in imports["import_jobs"]] == [
        ("failed", "timeout"),
        ("failed", "source_unavailable"),
        ("partially_succeeded", "validation_errors"),
    ]
    assert _references(incidents) == ["INC-9201", "INC-9202"]


@pytest.mark.anyio
async def test_a_successful_import_is_returned_only_when_requested_by_id(
    mcp_server: RunningServer, session_factory: sessionmaker[Session]
) -> None:
    seed_synthetic_data(session_factory)
    job = start_job(session_factory, customer_reference="CUST-2005")
    recovered_id = str(synthetic_record_id("CUST-2005", "import", "sm-events-recovered-2h"))

    async with mcp_client(mcp_server, job.bearer) as client:
        result = await client.call_tool(
            "get_import_diagnostics",
            {"customer_id": str(job.customer_id), "import_job_id": recovered_id},
        )

    assert result.structured_content is not None
    [recovered] = result.structured_content["import_jobs"]
    assert (recovered["import_job_id"], recovered["status"]) == (recovered_id, "succeeded")


def _ids(items: list[dict[str, Any]], field: str) -> set[uuid.UUID]:
    return {uuid.UUID(item[field]) for item in items}


def _is_shown(session: Session, record: str, responses: dict[str, dict[str, Any]]) -> bool:
    """Whether a ground-truth record appears in the customer's MCP tool responses.

    Failure events and incident updates have no IDs in the responses, so they are
    matched by content to the seeded rows. A successful import is never listed;
    it is shown only as its integration's latest success, by finish time.
    """
    kind, _, name = record.partition(":")
    reference, _, slug = name.partition("/")
    auth = responses.get("get_api_authentication_diagnostics", {})
    imports = responses.get("get_import_diagnostics", {})
    incidents = {
        i["reference"]: i for i in responses.get("get_service_incidents", {}).get("incidents", [])
    }
    if kind == "api_key":
        record_id = synthetic_record_id(reference, "key", slug)
        return record_id in _ids(auth.get("api_keys", []), "api_key_id")
    if kind == "integration":
        record_id = synthetic_record_id(reference, "integration", slug)
        return record_id in _ids(imports.get("integrations", []), "integration_id")
    if kind == "authentication_failure":
        failure = session.get_one(
            AuthenticationFailure, synthetic_record_id(reference, "failure", slug)
        )
        events = {
            (_time(e["occurred_at"]), e["reason"], e["endpoint"], e["api_key_id"])
            for e in auth.get("recent_failures", [])
        }
        key_id = None if failure.api_key_id is None else str(failure.api_key_id)
        return (failure.occurred_at, failure.reason, failure.endpoint, key_id) in events
    if kind == "import_job":
        job = session.get_one(ImportJob, synthetic_record_id(reference, "import", slug))
        if job.status != "succeeded":
            return job.id in _ids(imports.get("import_jobs", []), "import_job_id")
        return any(
            i["integration_id"] == str(job.integration_id)
            and i["last_succeeded_at"] is not None
            and _time(i["last_succeeded_at"]) == job.finished_at
            for i in imports.get("integrations", [])
        )
    if kind == "incident":
        return name in incidents
    assert kind == "incident_update", record
    if reference not in incidents:
        return False
    update = session.get_one(
        IncidentUpdate, synthetic_update_id(INCIDENT_SLUGS[reference], int(slug))
    )
    shown = {
        (u["status"], u["message"], _time(u["posted_at"]))
        for u in incidents[reference]["latest_updates"]
    }
    return (update.status, update.message, update.posted_at) in shown


async def _responses(
    server: RunningServer, session_factory: sessionmaker[Session], reference: str, tools: list[str]
) -> dict[str, dict[str, Any]]:
    return dict(
        zip(tools, await _call_tools(server, session_factory, reference, *tools), strict=True)
    )


@pytest.mark.anyio
@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
async def test_supporting_records_appear_in_the_scenario_tools_responses(
    mcp_server: RunningServer, session_factory: sessionmaker[Session], scenario: dict[str, Any]
) -> None:
    # The responses are the tools' own, after their periods and result limits.
    responses = await _responses(
        mcp_server, session_factory, scenario["customer_reference"], scenario["useful_tools"]
    )

    with session_factory() as session:
        missing = [
            record
            for record in scenario["supporting_records"]
            if not _is_shown(session, record, responses)
        ]
    assert missing == []


@pytest.mark.anyio
@pytest.mark.parametrize("scenario_id", sorted(HIDDEN_DISTRACTORS))
async def test_hidden_distractors_appear_in_no_tool_response(
    mcp_server: RunningServer, session_factory: sessionmaker[Session], scenario_id: str
) -> None:
    [scenario] = [s for s in SCENARIOS if s["id"] == scenario_id]
    hidden = HIDDEN_DISTRACTORS[scenario_id]
    assert set(hidden) <= set(scenario["contradicting_or_distracting_records"])

    responses = await _responses(
        mcp_server, session_factory, scenario["customer_reference"], list(ALL_TOOLS)
    )

    with session_factory() as session:
        assert [record for record in hidden if _is_shown(session, record, responses)] == []
    if scenario["category"] == "service_incident":
        # Nothing the agent can see supports these scenarios: the cause stays undetermined.
        assert scenario["supporting_records"] == []
        assert scenario["expected_outcome"]["confidence"] == "low"
