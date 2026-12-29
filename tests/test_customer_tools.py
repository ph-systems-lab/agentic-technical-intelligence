import logging
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast

import pytest
from mcp import Client
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult
from openinference.semconv.trace import SpanAttributes
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import BaseModel
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from starlette.datastructures import Headers

from agentic_technical_intelligence.identity.authorization import CustomerAccessDeniedError
from agentic_technical_intelligence.investigations.tool_access import (
    TEMPORARILY_UNAVAILABLE,
    ToolAuthenticationError,
    ToolCaller,
)
from agentic_technical_intelligence.mcp_server import customer_tools
from agentic_technical_intelligence.mcp_server.customer_tools import (
    CUSTOMER_DATA_TOOLS,
    CUSTOMER_NOT_ACCESSIBLE,
    NOT_AUTHENTICATED,
    bearer_token,
    customer_data_tool,
)
from agentic_technical_intelligence.mcp_server.server import server

# Tools that return no customer data and need no credential. Adding a tool here is a
# deliberate decision that it exposes nothing customer-specific.
PUBLIC_TOOLS = {"get_health"}

TOKEN = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
CUSTOMER_ID = uuid.UUID("00000000-0000-0000-0000-00000000c001")
CALLER = ToolCaller(
    investigation_id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
    engineer_id=uuid.UUID("00000000-0000-0000-0000-00000000e001"),
    customer_id=CUSTOMER_ID,
)
SESSION = cast(Session, object())


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _error_text(result: CallToolResult) -> str:
    assert result.is_error is True
    [content] = result.content
    assert content.type == "text"
    return content.text


@pytest.mark.anyio
async def test_every_tool_is_public_or_requires_customer_authorization() -> None:
    async with Client(server) as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}

    assert "get_customer" in CUSTOMER_DATA_TOOLS
    assert not PUBLIC_TOOLS & CUSTOMER_DATA_TOOLS
    assert tools <= PUBLIC_TOOLS | CUSTOMER_DATA_TOOLS, (
        "Register customer data tools with customer_data_tool, or add a tool that returns no "
        "customer data to PUBLIC_TOOLS."
    )


@pytest.mark.anyio
async def test_client_discovers_customer_tool_as_read_only() -> None:
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    [tool] = [tool for tool in tools if tool.name == "get_customer"]
    assert tool.annotations is not None
    assert tool.annotations.title == "Customer account"
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert list(tool.input_schema["properties"]) == ["customer_id"]
    assert tool.input_schema["required"] == ["customer_id"]
    assert tool.input_schema["properties"]["customer_id"]["format"] == "uuid"
    assert tool.output_schema is not None
    assert set(tool.output_schema["properties"]) == {
        "customer_id",
        "reference",
        "name",
        "customer_since",
    }


class Note(BaseModel):
    customer_id: uuid.UUID
    topic: str


class Recorder:
    """Stands in for the authorization functions and records what ran."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.authentication_error = False
        self.access_denied = False

    def authenticate_tool_call(self, session: Session, lease_token: uuid.UUID) -> ToolCaller:
        self.calls.append(f"authenticate {lease_token}")
        if self.authentication_error:
            raise ToolAuthenticationError
        return CALLER

    def require_investigation_customer(
        self, session: Session, caller: ToolCaller, customer_id: uuid.UUID
    ) -> None:
        self.calls.append(f"authorize {customer_id}")
        if self.access_denied:
            raise CustomerAccessDeniedError

    @contextmanager
    def session(self) -> Generator[Session]:
        self.calls.append("open session")
        try:
            yield SESSION
        finally:
            self.calls.append("close session")


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(customer_tools, "bearer_token", lambda ctx: TOKEN)
    monkeypatch.setattr(customer_tools, "authenticate_tool_call", recorder.authenticate_tool_call)
    monkeypatch.setattr(
        customer_tools, "require_investigation_customer", recorder.require_investigation_customer
    )
    monkeypatch.setattr(customer_tools, "get_session_factory", lambda: recorder.session)
    return recorder


def _note_server(recorder: Recorder) -> MCPServer:
    """Return a server with one customer data tool that records its calls."""
    test_server = MCPServer(name="test")

    @customer_data_tool(test_server, title="Customer note")
    def get_note(session: Session, customer_id: uuid.UUID, topic: str = "general") -> Note:
        """Return a note about the customer."""
        assert session is SESSION
        recorder.calls.append(f"tool {customer_id} {topic}")
        return Note(customer_id=customer_id, topic=topic)

    return test_server


@pytest.mark.anyio
async def test_wrapper_runs_tool_only_after_authorization(recorder: Recorder) -> None:
    async with Client(_note_server(recorder)) as client:
        tool = (await client.list_tools()).tools[0]
        result = await client.call_tool(
            "get_note", {"customer_id": str(CUSTOMER_ID), "topic": "imports"}
        )

    assert list(tool.input_schema["properties"]) == ["customer_id", "topic"]
    assert result.structured_content == {"customer_id": str(CUSTOMER_ID), "topic": "imports"}
    assert recorder.calls == [
        "open session",
        f"authenticate {TOKEN}",
        f"authorize {CUSTOMER_ID}",
        f"tool {CUSTOMER_ID} imports",
        "close session",
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure", "message"),
    [("authentication_error", NOT_AUTHENTICATED), ("access_denied", CUSTOMER_NOT_ACCESSIBLE)],
)
async def test_wrapper_does_not_run_tool_when_authorization_fails(
    recorder: Recorder, failure: str, message: str
) -> None:
    setattr(recorder, failure, True)

    async with Client(_note_server(recorder)) as client:
        result = await client.call_tool("get_note", {"customer_id": str(CUSTOMER_ID)})

    assert _error_text(result) == f"Error executing tool get_note: access_denied: {message}"
    assert not any(call.startswith("tool") for call in recorder.calls)
    assert recorder.calls[-1] == "close session"


@pytest.mark.anyio
async def test_wrapper_rejects_call_without_credential_before_database_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def get_session_factory() -> object:
        raise AssertionError("The database was used unexpectedly.")

    monkeypatch.setattr(customer_tools, "get_session_factory", get_session_factory)

    # In-process calls have no HTTP request, so they carry no credential.
    async with Client(server) as client:
        result = await client.call_tool("get_customer", {"customer_id": str(uuid.uuid4())})

    assert _error_text(result) == (
        f"Error executing tool get_customer: access_denied: {NOT_AUTHENTICATED}"
    )


@pytest.mark.anyio
@pytest.mark.parametrize("arguments", [{}, {"customer_id": "CUST-1001"}, {"customer_id": 1001}])
async def test_customer_tool_rejects_invalid_customer_id(
    recorder: Recorder, arguments: dict[str, object]
) -> None:
    async with Client(server) as client:
        result = await client.call_tool("get_customer", arguments)

    assert result.is_error is True
    assert recorder.calls == []


def test_wrapper_requires_session_and_customer_id_parameters() -> None:
    test_server = MCPServer(name="test")

    def missing_customer(session: Session, topic: str) -> str:
        return topic

    def missing_session(customer_id: uuid.UUID) -> str:
        return str(customer_id)

    def context_parameter(session: Session, customer_id: uuid.UUID, ctx: str) -> str:
        return ctx

    for fn in (missing_customer, missing_session, context_parameter):
        with pytest.raises(TypeError, match="must start with parameters"):
            customer_data_tool(test_server, title="Invalid")(fn)


def _context_with_headers(headers: dict[str, str] | None) -> Context:
    request = None if headers is None else SimpleNamespace(headers=Headers(headers))
    return cast(Context, SimpleNamespace(request_context=SimpleNamespace(request=request)))


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (None, None),
        ({}, None),
        ({"Authorization": f"Bearer {TOKEN}"}, TOKEN),
        ({"Authorization": f"bearer  {TOKEN} "}, TOKEN),
        ({"Authorization": "Bearer not-a-uuid"}, None),
        ({"Authorization": "Bearer "}, None),
        ({"Authorization": f"Basic {TOKEN}"}, None),
        ({"Authorization": str(TOKEN)}, None),
    ],
    ids=[
        "no-http-request",
        "no-header",
        "bearer",
        "case-and-spacing",
        "malformed",
        "empty",
        "other-scheme",
        "no-scheme",
    ],
)
def test_bearer_token_is_read_from_authorization_header(
    headers: dict[str, str] | None, expected: uuid.UUID | None
) -> None:
    assert bearer_token(_context_with_headers(headers)) == expected


@pytest.mark.anyio
async def test_database_failure_during_authorization_is_temporarily_unavailable(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    detail = "connection to server at db.internal (10.0.0.5) failed: password=hunter2"

    def fail(session: Session, lease_token: uuid.UUID) -> ToolCaller:
        raise OperationalError("SELECT 1 FROM investigations.jobs", {}, Exception(detail))

    monkeypatch.setattr(customer_tools, "authenticate_tool_call", fail)

    with caplog.at_level(logging.INFO):
        async with Client(_note_server(recorder)) as client:
            result = await client.call_tool("get_note", {"customer_id": str(CUSTOMER_ID)})

    assert _error_text(result) == (
        f"Error executing tool get_note: temporarily_unavailable: {TEMPORARILY_UNAVAILABLE}"
    )
    assert not any(call.startswith("tool") for call in recorder.calls)
    for leaked in ("db.internal", "hunter2", "investigations.jobs"):
        assert leaked not in result.model_dump_json()
        assert leaked not in caplog.text
    assert "reason=database error error=OperationalError" in caplog.text


@pytest.mark.anyio
async def test_strings_returned_by_a_tool_are_redacted(recorder: Recorder) -> None:
    async with Client(_note_server(recorder)) as client:
        result = await client.call_tool(
            "get_note",
            {
                "customer_id": str(CUSTOMER_ID),
                "topic": "Sync via sftp://etl:Hunter2@sftp.acme.com failed, api_key=k-123",
            },
        )

    assert result.structured_content == {
        "customer_id": str(CUSTOMER_ID),
        "topic": "Sync via sftp://[redacted]@sftp.acme.com failed, api_key=[redacted]",
    }
    assert "Hunter2" not in result.model_dump_json()


def _server_tool_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    [span] = [s for s in exporter.get_finished_spans() if s.name == "tool get_note"]
    return span


@pytest.mark.anyio
async def test_authorized_call_is_traced_in_the_investigation_session(
    recorder: Recorder, span_exporter: InMemorySpanExporter
) -> None:
    async with Client(_note_server(recorder)) as client:
        await client.call_tool("get_note", {"customer_id": str(CUSTOMER_ID), "topic": "imports"})

    span = _server_tool_span(span_exporter)
    attributes = span.attributes or {}
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "TOOL"
    assert attributes["tool.authorization"] == "authorized"
    assert attributes[SpanAttributes.SESSION_ID] == str(CALLER.investigation_id)
    assert "imports" in str(attributes[SpanAttributes.INPUT_VALUE])
    assert "imports" in str(attributes[SpanAttributes.OUTPUT_VALUE])
    assert str(TOKEN) not in str(attributes)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure", "authorization"),
    [("authentication_error", "unauthenticated"), ("access_denied", "customer_denied")],
)
async def test_unauthorized_call_is_traced_without_credential(
    recorder: Recorder, span_exporter: InMemorySpanExporter, failure: str, authorization: str
) -> None:
    setattr(recorder, failure, True)

    async with Client(_note_server(recorder)) as client:
        await client.call_tool("get_note", {"customer_id": str(CUSTOMER_ID)})

    span = _server_tool_span(span_exporter)
    attributes = span.attributes or {}
    assert attributes["tool.authorization"] == authorization
    assert attributes["tool.error_code"] == "access_denied"
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "access_denied"
    assert SpanAttributes.OUTPUT_VALUE not in attributes
    assert str(TOKEN) not in str(attributes)


@pytest.mark.anyio
async def test_traced_call_records_only_metadata_without_content_capture(
    recorder: Recorder, span_exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "false")

    async with Client(_note_server(recorder)) as client:
        await client.call_tool("get_note", {"customer_id": str(CUSTOMER_ID), "topic": "imports"})

    attributes = _server_tool_span(span_exporter).attributes or {}
    assert attributes["tool.authorization"] == "authorized"
    assert "imports" not in str(attributes)
    assert str(CUSTOMER_ID) not in str(attributes)


@pytest.mark.anyio
async def test_server_spans_continue_the_trace_sent_with_the_request(
    recorder: Recorder, span_exporter: InMemorySpanExporter
) -> None:
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    traceparent = f"00-{trace_id}-00f067aa0ba902b7-01"

    # No span is current, so the server can only join the trace sent in the request's _meta.
    async with Client(_note_server(recorder)) as client:
        await client.call_tool(
            "get_note", {"customer_id": str(CUSTOMER_ID)}, meta={"traceparent": traceparent}
        )

    tool_span = _server_tool_span(span_exporter)
    server_span = next(
        s for s in span_exporter.get_finished_spans() if s.name == "tools/call get_note"
    )
    assert tool_span.context is not None and server_span.context is not None
    assert format(tool_span.context.trace_id, "032x") == trace_id
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == server_span.context.span_id
