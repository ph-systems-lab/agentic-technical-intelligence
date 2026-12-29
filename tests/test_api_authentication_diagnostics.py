import uuid
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from mcp import Client
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api_management import diagnostics
from agentic_technical_intelligence.api_management.diagnostics import ApiKeyStatus
from agentic_technical_intelligence.api_management.models import ApiKey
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

TOOL = "get_api_authentication_diagnostics"
CUSTOMER_ID = uuid.UUID("00000000-0000-0000-0000-00000000c001")
NOW = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)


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


def _properties(schema: dict[str, Any], definition: str) -> set[str]:
    return set(schema["$defs"][definition]["properties"])


@pytest.mark.anyio
async def test_client_discovers_diagnostics_tool_as_read_only_customer_data_tool() -> None:
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    [tool] = [tool for tool in tools if tool.name == TOOL]
    assert TOOL in CUSTOMER_DATA_TOOLS
    assert tool.annotations is not None
    assert tool.annotations.title == "API authentication diagnostics"
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert list(tool.input_schema["properties"]) == ["customer_id"]
    assert tool.input_schema["required"] == ["customer_id"]


@pytest.mark.anyio
async def test_diagnostics_output_schema_contains_no_secret_fields() -> None:
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    [tool] = [tool for tool in tools if tool.name == TOOL]
    schema = tool.output_schema
    assert schema is not None
    assert set(schema["properties"]) == {
        "customer_id",
        "generated_at",
        "failures_since",
        "api_keys",
        "failure_summary",
        "recent_failures",
    }
    assert _properties(schema, "ApiKeyMetadata") == {
        "api_key_id",
        "name",
        "key_prefix",
        "status",
        "scopes",
        "created_at",
        "expires_at",
        "revoked_at",
        "last_used_at",
    }
    assert _properties(schema, "AuthenticationFailureEvent") == {
        "occurred_at",
        "reason",
        "endpoint",
        "api_key_id",
        "key_prefix",
    }


@pytest.mark.anyio
async def test_diagnostics_tool_rejects_call_without_credential_before_database_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def get_session_factory() -> object:
        raise AssertionError("The database was used unexpectedly.")

    monkeypatch.setattr(customer_tools, "get_session_factory", get_session_factory)

    # In-process calls have no HTTP request, so they carry no credential.
    async with Client(server) as client:
        result = await client.call_tool(TOOL, {"customer_id": str(CUSTOMER_ID)})

    assert result.is_error is True
    assert "Not authenticated" in result.model_dump_json()


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
async def test_unknown_customer_is_reported_as_not_accessible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        diagnostics, "get_api_authentication_diagnostics", lambda session, customer_id: None
    )

    async with Client(server) as client:
        result = await client.call_tool(TOOL, {"customer_id": str(CUSTOMER_ID)})

    assert result.is_error is True
    [content] = result.content
    assert content.type == "text"
    assert content.text == f"Error executing tool {TOOL}: access_denied: {CUSTOMER_NOT_ACCESSIBLE}"


@pytest.mark.anyio
@pytest.mark.usefixtures("authorized")
async def test_database_error_is_reported_without_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(session: Session, customer_id: uuid.UUID) -> None:
        raise OperationalError(
            "SELECT * FROM api_management.api_keys", {}, Exception("postgresql://user:pw@db")
        )

    monkeypatch.setattr(diagnostics, "get_api_authentication_diagnostics", fail)

    async with Client(server) as client:
        result = await client.call_tool(TOOL, {"customer_id": str(CUSTOMER_ID)})

    assert result.is_error is True
    [content] = result.content
    assert content.type == "text"
    assert (
        content.text
        == f"Error executing tool {TOOL}: temporarily_unavailable: {TEMPORARILY_UNAVAILABLE}"
    )


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, ApiKeyStatus.ACTIVE),
        ({"expires_at": NOW + timedelta(seconds=1)}, ApiKeyStatus.ACTIVE),
        ({"expires_at": NOW}, ApiKeyStatus.EXPIRED),
        ({"revoked_at": NOW - timedelta(days=1)}, ApiKeyStatus.REVOKED),
        (
            {"revoked_at": NOW - timedelta(days=1), "expires_at": NOW - timedelta(days=2)},
            ApiKeyStatus.REVOKED,
        ),
    ],
    ids=["no-expiry", "not-yet-expired", "expired", "revoked", "revoked-and-expired"],
)
def test_key_status_is_derived_from_revocation_and_expiry(
    fields: dict[str, Any], expected: ApiKeyStatus
) -> None:
    key = ApiKey()
    key.expires_at = fields.get("expires_at")
    key.revoked_at = fields.get("revoked_at")

    assert diagnostics._key_status(key, NOW) == expected
