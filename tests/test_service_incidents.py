import logging
import uuid
from contextlib import nullcontext
from typing import Any, cast

import pytest
from mcp import Client
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from agentic_technical_intelligence.incidents import service_incidents
from agentic_technical_intelligence.incidents.models import IncidentStatus, Service
from agentic_technical_intelligence.incidents.service_incidents import (
    MAX_SUMMARY_LENGTH,
    MAX_TITLE_LENGTH,
    TRUNCATION_MARKER,
    bounded_text,
)
from agentic_technical_intelligence.investigations.tool_access import (
    TEMPORARILY_UNAVAILABLE,
    ToolCaller,
)
from agentic_technical_intelligence.mcp_server import customer_tools
from agentic_technical_intelligence.mcp_server.customer_tools import (
    CUSTOMER_DATA_TOOLS,
    CUSTOMER_NOT_ACCESSIBLE,
)
from agentic_technical_intelligence.mcp_server.server import server

TOOL = "get_service_incidents"
CUSTOMER_ID = uuid.UUID("00000000-0000-0000-0000-00000000c001")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def authorized(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let every tool call through authorization without a database."""
    caller = ToolCaller(uuid.uuid4(), uuid.uuid4(), CUSTOMER_ID)
    monkeypatch.setattr(customer_tools, "bearer_token", lambda ctx: uuid.uuid4())
    monkeypatch.setattr(customer_tools, "authenticate_tool_call", lambda session, token: caller)
    monkeypatch.setattr(
        customer_tools, "require_investigation_customer", lambda session, caller, customer_id: None
    )
    session = cast(Session, object())
    monkeypatch.setattr(customer_tools, "get_session_factory", lambda: lambda: nullcontext(session))


async def _tool_schema() -> Any:
    async with Client(server) as client:
        tools = (await client.list_tools()).tools
    [tool] = [tool for tool in tools if tool.name == TOOL]
    return tool


async def _call(arguments: dict[str, Any]) -> str:
    async with Client(server) as client:
        result = await client.call_tool(TOOL, arguments)
    assert result.is_error is True
    [content] = result.content
    assert content.type == "text"
    return content.text


@pytest.mark.anyio
async def test_client_discovers_service_incidents_tool_as_read_only_customer_data_tool() -> None:
    tool = await _tool_schema()

    assert TOOL in CUSTOMER_DATA_TOOLS
    assert tool.annotations is not None
    assert tool.annotations.title == "Service incidents"
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert list(tool.input_schema["properties"]) == ["customer_id", "status", "service"]
    assert tool.input_schema["required"] == ["customer_id"]
    defs = tool.input_schema["$defs"]
    assert defs["IncidentStatus"]["enum"] == [status.value for status in IncidentStatus]
    assert defs["Service"]["enum"] == [service.value for service in Service]


@pytest.mark.anyio
async def test_service_incidents_output_schema_contains_no_other_customer_fields() -> None:
    schema = (await _tool_schema()).output_schema

    assert schema is not None
    assert set(schema["properties"]) == {
        "customer_id",
        "status",
        "service",
        "generated_at",
        "resolved_since",
        "incident_count",
        "incidents",
    }
    assert set(schema["$defs"]["IncidentEvidence"]["properties"]) == {
        "incident_id",
        "reference",
        "title",
        "status",
        "impact",
        "affected_services",
        "affects_all_customers",
        "summary",
        "started_at",
        "resolved_at",
        "latest_updates",
    }
    assert set(schema["$defs"]["IncidentUpdateEvidence"]["properties"]) == {
        "status",
        "message",
        "posted_at",
    }


@pytest.mark.anyio
async def test_service_incidents_tool_rejects_call_without_credential_before_database_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def get_session_factory() -> object:
        raise AssertionError("The database was used unexpectedly.")

    monkeypatch.setattr(customer_tools, "get_session_factory", get_session_factory)

    # In-process calls have no HTTP request, so they carry no credential.
    text = await _call({"customer_id": str(CUSTOMER_ID)})

    assert "Not authenticated" in text


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
async def test_filters_are_passed_to_the_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def record(session: Session, *arguments: object) -> None:
        calls.append(arguments)

    monkeypatch.setattr(service_incidents, "get_service_incidents", record)

    await _call({"customer_id": str(CUSTOMER_ID)})
    await _call({"customer_id": str(CUSTOMER_ID), "status": "monitoring", "service": "api"})

    assert calls == [
        (CUSTOMER_ID, None, None),
        (CUSTOMER_ID, IncidentStatus.MONITORING, Service.API),
    ]


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
async def test_unknown_customer_is_reported_as_not_accessible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(service_incidents, "get_service_incidents", lambda *arguments: None)

    text = await _call({"customer_id": str(CUSTOMER_ID)})

    assert text == f"Error executing tool {TOOL}: access_denied: {CUSTOMER_NOT_ACCESSIBLE}"


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
async def test_database_error_is_reported_and_logged_without_details(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*arguments: object) -> None:
        raise OperationalError(
            "SELECT * FROM incidents.incidents", {}, Exception("postgresql://user:pw@db")
        )

    monkeypatch.setattr(service_incidents, "get_service_incidents", fail)

    with caplog.at_level(logging.INFO):
        text = await _call({"customer_id": str(CUSTOMER_ID)})

    assert (
        text == f"Error executing tool {TOOL}: temporarily_unavailable: {TEMPORARILY_UNAVAILABLE}"
    )
    assert f"tool={TOOL} reason=database error error=OperationalError" in caplog.text
    for leaked in ("incidents.incidents", "user:pw"):
        assert leaked not in caplog.text


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
@pytest.mark.parametrize(
    "filters", [{"status": "open"}, {"service": "billing"}], ids=["status", "service"]
)
async def test_unknown_filter_values_are_rejected_before_the_lookup(
    monkeypatch: pytest.MonkeyPatch, filters: dict[str, str]
) -> None:
    def unexpected(*arguments: object) -> None:
        raise AssertionError("The incidents were retrieved unexpectedly.")

    monkeypatch.setattr(service_incidents, "get_service_incidents", unexpected)

    text = await _call({"customer_id": str(CUSTOMER_ID), **filters})

    assert "validation error" in text.lower()


def test_short_incident_text_is_returned_with_secrets_redacted() -> None:
    assert bounded_text("Webhook retries failed: token=abc123 rejected.", 100) == (
        "Webhook retries failed: token=[redacted] rejected."
    )


def test_long_incident_text_is_cut_and_marked() -> None:
    text = bounded_text("x" * 5000, MAX_SUMMARY_LENGTH)

    assert len(text) == MAX_SUMMARY_LENGTH
    assert text.endswith(TRUNCATION_MARKER)
    assert text.startswith("x" * (MAX_SUMMARY_LENGTH - len(TRUNCATION_MARKER)))


def test_long_incident_text_is_redacted_before_it_is_shortened() -> None:
    # The secret's label is within the limit and its value beyond it.
    secret = "s3cr3t" * 50
    text = "x" * (MAX_TITLE_LENGTH - 20) + " password=" + secret

    bounded = bounded_text(text, MAX_TITLE_LENGTH)

    assert "s3cr3t" not in bounded
    assert len(bounded) <= MAX_TITLE_LENGTH
