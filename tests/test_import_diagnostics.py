import uuid
from contextlib import nullcontext
from typing import Any, cast

import pytest
from mcp import Client
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api_management import import_diagnostics
from agentic_technical_intelligence.api_management.import_diagnostics import (
    IMPORT_JOB_NOT_FOUND,
    INTEGRATION_NOT_FOUND,
    MAX_ERROR_SUMMARY_LENGTH,
    TRUNCATION_MARKER,
    ImportRecordNotFoundError,
    safe_error_summary,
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

TOOL = "get_import_diagnostics"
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
async def test_client_discovers_import_diagnostics_tool_as_read_only_customer_data_tool() -> None:
    tool = await _tool_schema()

    assert TOOL in CUSTOMER_DATA_TOOLS
    assert tool.annotations is not None
    assert tool.annotations.title == "Import and integration diagnostics"
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert list(tool.input_schema["properties"]) == [
        "customer_id",
        "integration_id",
        "import_job_id",
    ]
    assert tool.input_schema["required"] == ["customer_id"]


@pytest.mark.anyio
async def test_import_diagnostics_output_schema_contains_no_secret_fields() -> None:
    schema = (await _tool_schema()).output_schema

    assert schema is not None
    assert set(schema["properties"]) == {
        "customer_id",
        "integration_id",
        "import_job_id",
        "generated_at",
        "failures_since",
        "integrations",
        "failed_import_count",
        "import_jobs",
    }
    assert set(schema["$defs"]["IntegrationDiagnostics"]["properties"]) == {
        "integration_id",
        "name",
        "provider",
        "status",
        "created_at",
        "last_succeeded_at",
        "last_failed_at",
    }
    assert set(schema["$defs"]["ImportJobDiagnostics"]["properties"]) == {
        "import_job_id",
        "integration_id",
        "source",
        "status",
        "failure_reason",
        "error_summary",
        "rows_total",
        "rows_imported",
        "rows_rejected",
        "created_at",
        "started_at",
        "finished_at",
    }


@pytest.mark.anyio
async def test_import_diagnostics_tool_rejects_call_without_credential_before_database_access(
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
async def test_filters_are_passed_to_the_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    integration_id, import_job_id = uuid.uuid4(), uuid.uuid4()
    calls = []

    def record(session: Session, *arguments: object) -> None:
        calls.append(arguments)

    monkeypatch.setattr(import_diagnostics, "get_import_diagnostics", record)

    await _call({"customer_id": str(CUSTOMER_ID)})
    await _call(
        {
            "customer_id": str(CUSTOMER_ID),
            "integration_id": str(integration_id),
            "import_job_id": str(import_job_id),
        }
    )

    assert calls == [
        (CUSTOMER_ID, None, None),
        (CUSTOMER_ID, integration_id, import_job_id),
    ]


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
async def test_unknown_customer_is_reported_as_not_accessible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(import_diagnostics, "get_import_diagnostics", lambda *arguments: None)

    text = await _call({"customer_id": str(CUSTOMER_ID)})

    assert text == f"Error executing tool {TOOL}: access_denied: {CUSTOMER_NOT_ACCESSIBLE}"


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
@pytest.mark.parametrize("message", [INTEGRATION_NOT_FOUND, IMPORT_JOB_NOT_FOUND])
async def test_unknown_record_is_reported_as_not_found(
    monkeypatch: pytest.MonkeyPatch, message: str
) -> None:
    def not_found(*arguments: object) -> None:
        raise ImportRecordNotFoundError(message)

    monkeypatch.setattr(import_diagnostics, "get_import_diagnostics", not_found)

    text = await _call({"customer_id": str(CUSTOMER_ID), "import_job_id": str(uuid.uuid4())})

    assert text == f"Error executing tool {TOOL}: not_found: {message}"


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
async def test_database_error_is_reported_without_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*arguments: object) -> None:
        raise OperationalError(
            "SELECT * FROM api_management.import_jobs", {}, Exception("postgresql://user:pw@db")
        )

    monkeypatch.setattr(import_diagnostics, "get_import_diagnostics", fail)

    text = await _call({"customer_id": str(CUSTOMER_ID)})

    assert (
        text == f"Error executing tool {TOOL}: temporarily_unavailable: {TEMPORARILY_UNAVAILABLE}"
    )


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
async def test_invalid_identifier_is_rejected_before_the_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*arguments: object) -> None:
        raise AssertionError("The diagnostics were retrieved unexpectedly.")

    monkeypatch.setattr(import_diagnostics, "get_import_diagnostics", unexpected)

    text = await _call({"customer_id": str(CUSTOMER_ID), "integration_id": "not-a-uuid"})

    assert "validation error" in text.lower()


def test_error_summary_keeps_its_diagnosis_without_the_secret() -> None:
    summary = "SFTP login to sftp.acme.com failed for user etl: password=Hunter2!; retry later."

    assert safe_error_summary(summary) == (
        "SFTP login to sftp.acme.com failed for user etl: password=[redacted]; retry later."
    )
    assert safe_error_summary(None) is None


def test_long_error_summary_is_redacted_before_it_is_shortened() -> None:
    # The secret's label is within the limit and its value beyond it.
    summary = "x" * (MAX_ERROR_SUMMARY_LENGTH - 20) + " token=" + "s3cr3t" * 50 + " " + "y" * 100

    safe = safe_error_summary(summary)

    assert safe is not None
    assert len(safe) == MAX_ERROR_SUMMARY_LENGTH
    assert safe.endswith(TRUNCATION_MARKER)
    assert "s3cr3t" not in safe
