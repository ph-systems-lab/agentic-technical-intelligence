import uuid
from typing import Any

import pytest

from agentic_technical_intelligence.investigations.evidence_display import display_summary

GENERIC = "Result of tool {}."
CUSTOMER_ID = str(uuid.uuid4())
GENERATED_AT = "2026-11-12T10:00:00+00:00"
SINCE = "2026-11-05T10:00:00+00:00"


def _observed(tool: str, data: dict[str, Any]) -> str:
    return display_summary(f"mcp:{tool}", "observed", GENERIC.format(tool), data)


def _api_key(status: str) -> dict[str, Any]:
    return {
        "api_key_id": str(uuid.uuid4()),
        "name": "Production",
        "key_prefix": "ak_live_12",
        "status": status,
        "scopes": ["read"],
        "created_at": SINCE,
        "expires_at": None,
        "revoked_at": None,
        "last_used_at": None,
    }


def _failures(reason: str, count: int) -> dict[str, Any]:
    return {
        "reason": reason,
        "count": count,
        "first_occurred_at": SINCE,
        "last_occurred_at": GENERATED_AT,
    }


def _api_authentication(
    keys: list[dict[str, Any]], failure_summary: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "customer_id": CUSTOMER_ID,
        "generated_at": GENERATED_AT,
        "failures_since": SINCE,
        "api_keys": keys,
        "failure_summary": failure_summary,
        "recent_failures": [],
    }


def _incident(reference: str, impact: str, status: str) -> dict[str, Any]:
    return {
        "incident_id": str(uuid.uuid4()),
        "reference": reference,
        "title": "Secret internal title",
        "status": status,
        "impact": impact,
        "affected_services": ["api"],
        "affects_all_customers": True,
        "summary": "Internal free-text summary.",
        "started_at": SINCE,
        "resolved_at": None,
        "latest_updates": [],
    }


def _incidents(
    incidents: list[dict[str, Any]],
    count: int | None = None,
    status: str | None = None,
    service: str | None = None,
) -> dict[str, Any]:
    return {
        "customer_id": CUSTOMER_ID,
        "status": status,
        "service": service,
        "generated_at": GENERATED_AT,
        "resolved_since": SINCE,
        "incident_count": len(incidents) if count is None else count,
        "incidents": incidents,
    }


def _import_job(failure_reason: str | None, status: str = "failed") -> dict[str, Any]:
    return {
        "import_job_id": str(uuid.uuid4()),
        "integration_id": None,
        "source": "orders.csv",
        "status": status,
        "failure_reason": failure_reason,
        "error_summary": "Column 'amount' missing; contact ops@example.test.",
        "rows_total": 10,
        "rows_imported": 0,
        "rows_rejected": 10,
        "created_at": SINCE,
        "started_at": SINCE,
        "finished_at": SINCE,
    }


def _integration(status: str) -> dict[str, Any]:
    return {
        "integration_id": str(uuid.uuid4()),
        "name": "Salesforce sync",
        "provider": "salesforce",
        "status": status,
        "created_at": SINCE,
        "last_succeeded_at": None,
        "last_failed_at": None,
    }


def _imports(
    integrations: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
    failed: int,
    import_job_id: str | None = None,
    integration_id: str | None = None,
) -> dict[str, Any]:
    return {
        "customer_id": CUSTOMER_ID,
        "integration_id": integration_id,
        "import_job_id": import_job_id,
        "generated_at": GENERATED_AT,
        "failures_since": SINCE,
        "integrations": integrations,
        "failed_import_count": failed,
        "import_jobs": jobs,
    }


def test_customer_result_is_described() -> None:
    data = {
        "customer_id": CUSTOMER_ID,
        "reference": "CUST-1001",
        "name": "Example Analytics Ltd",
        "customer_since": "2024-01-15T09:00:00+00:00",
    }

    assert _observed("get_customer", data) == (
        "Customer account CUST-1001 (Example Analytics Ltd), customer since 2024-01-15."
    )


def test_api_authentication_result_counts_keys_and_failures_by_reason() -> None:
    data = _api_authentication(
        [_api_key("active"), _api_key("revoked"), _api_key("active")],
        [_failures("revoked_key", 2), _failures("expired_key", 5)],
    )

    assert _observed("get_api_authentication_diagnostics", data) == (
        "3 API keys (2 active, 1 revoked); 7 authentication failures since 2026-11-05: "
        "expired_key (5), revoked_key (2)."
    )


def test_api_authentication_result_without_failures_says_so() -> None:
    data = _api_authentication([_api_key("active")], [])

    assert _observed("get_api_authentication_diagnostics", data) == (
        "1 API key (1 active); no authentication failures since 2026-11-05."
    )


def test_import_result_counts_integrations_and_failure_reasons_without_free_text() -> None:
    data = _imports(
        [_integration("active"), _integration("disconnected")],
        [_import_job("schema_mismatch"), _import_job("schema_mismatch"), _import_job("timeout")],
        failed=3,
    )

    summary = _observed("get_import_diagnostics", data)

    assert summary == (
        "2 integrations (1 active, 1 disconnected); 3 failed imports since 2026-11-05 "
        "(2 schema_mismatch, 1 timeout)."
    )
    assert "ops@example.test" not in summary
    assert "Salesforce" not in summary


def test_import_result_without_failures_says_so() -> None:
    data = _imports([], [], failed=0)

    assert _observed("get_import_diagnostics", data) == (
        "0 integrations; no failed imports since 2026-11-05."
    )


def test_requested_import_is_described_by_its_own_status_not_the_failure_counts() -> None:
    job = _import_job(None, status="succeeded")
    data = _imports([_integration("active")], [job], failed=4, import_job_id=job["import_job_id"])

    summary = _observed("get_import_diagnostics", data)

    assert summary == (
        f"1 integration (1 active); requested import {job['import_job_id']}: succeeded; "
        "4 failed imports since 2026-11-05."
    )


def test_requested_failed_import_reports_its_own_failure_reason() -> None:
    job = _import_job("timeout")
    integration = _integration("active")
    data = _imports(
        [integration],
        [job],
        failed=2,
        import_job_id=job["import_job_id"],
        integration_id=integration["integration_id"],
    )

    summary = _observed("get_import_diagnostics", data)

    assert summary == (
        f"1 integration (1 active); requested import {job['import_job_id']}: failed, "
        "failure reason timeout; 2 failed imports of the requested integration since 2026-11-05."
    )


def test_failure_reasons_of_a_truncated_import_list_are_labeled() -> None:
    jobs = [_import_job("schema_mismatch")] * 3 + [_import_job("timeout")]
    data = _imports([], jobs, failed=25)

    summary = _observed("get_import_diagnostics", data)

    assert summary == (
        "0 integrations; 25 failed imports since 2026-11-05; "
        "reasons of the 4 most recent: 3 schema_mismatch, 1 timeout."
    )


def test_empty_filtered_incident_result_keeps_its_filters() -> None:
    data = _incidents([], status="resolved", service="data_imports")

    assert _observed("get_service_incidents", data) == (
        "No service incidents matching status resolved and service data_imports "
        "ongoing or resolved since 2026-11-05."
    )


def test_filtered_incident_result_keeps_its_filter() -> None:
    data = _incidents([_incident("INC-7", "minor", "monitoring")], service="api")

    assert _observed("get_service_incidents", data) == (
        "1 service incident matching service api ongoing or resolved since 2026-11-05: "
        "INC-7 (minor, monitoring)."
    )


def test_incident_result_lists_references_and_counts_the_rest_without_free_text() -> None:
    incidents = [_incident(f"INC-{number}", "major", "investigating") for number in range(4)]

    summary = _observed("get_service_incidents", _incidents(incidents))

    assert summary == (
        "4 service incidents ongoing or resolved since 2026-11-05: "
        "INC-0 (major, investigating), INC-1 (major, investigating), "
        "INC-2 (major, investigating), 1 more."
    )
    assert "Secret internal title" not in summary


def test_incident_result_without_incidents_says_so() -> None:
    assert _observed("get_service_incidents", _incidents([])) == (
        "No service incidents ongoing or resolved since 2026-11-05."
    )


@pytest.mark.parametrize(
    ("source", "data"),
    [
        ("mcp:get_customer", {"customer_id": CUSTOMER_ID}),
        ("mcp:get_service_incidents", {"incidents": "not a list"}),
        ("mcp:unknown_tool", {"anything": 1}),
    ],
    ids=["missing-fields", "wrong-type", "unknown-tool"],
)
def test_unexpected_results_keep_the_stored_summary(source: str, data: dict[str, Any]) -> None:
    assert display_summary(source, "observed", "Stored summary.", data) == "Stored summary."


def test_unavailable_tool_keeps_its_stored_error_summary() -> None:
    summary = "Tool get_customer failed with error not_found (no such record)."

    assert display_summary("mcp:get_customer", "unavailable", summary, None) == summary


def test_described_and_stored_summaries_are_redacted() -> None:
    data = {
        "customer_id": CUSTOMER_ID,
        "reference": "CUST-1001",
        "name": "Acme password=hunter2",
        "customer_since": "2024-01-15T09:00:00+00:00",
    }

    described = _observed("get_customer", data)
    stored = display_summary("workflow", None, "Context api_key=abc123 checked.", None)

    assert "hunter2" not in described
    assert "abc123" not in stored
