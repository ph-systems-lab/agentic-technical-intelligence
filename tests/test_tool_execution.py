import asyncio
import json
import logging
import socket
import time
import uuid
from typing import Any, get_args

import httpx2
import pytest
from mcp.shared._httpx_utils import request_within_origin
from mcp.types import CallToolResult, TextContent
from openinference.semconv.trace import SpanAttributes
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agentic_technical_intelligence.incidents.models import IncidentStatus, Service
from agentic_technical_intelligence.investigations import tool_execution
from agentic_technical_intelligence.investigations.cancellation import (
    Cancellation,
    InvestigationCanceledError,
)
from agentic_technical_intelligence.investigations.tool_access import (
    CUSTOMER_NOT_ACCESSIBLE,
    NOT_AUTHENTICATED,
    TEMPORARILY_UNAVAILABLE,
    ToolErrorCode,
    tool_error_text,
)
from agentic_technical_intelligence.investigations.tool_execution import (
    DEFAULT_MCP_SERVER_URL,
    INVALID_INPUT_MESSAGE,
    MAX_TOOL_ERROR_MESSAGE_LENGTH,
    PERMITTED_TOOLS,
    TOOL_DESCRIPTIONS,
    IncidentStatusValue,
    InvestigationTools,
    McpToolTransport,
    ServiceValue,
    ToolCall,
    ToolCallRejectedError,
    ToolCredentialRejectedError,
    ToolUnavailableError,
    TrustedPlaintextTransport,
    UntrustedDestinationError,
    get_mcp_server_url,
    is_trusted_network_address,
    validate_tool_call,
)
from agentic_technical_intelligence.mcp_server import server as _mcp_server  # noqa: F401
from agentic_technical_intelligence.mcp_server.customer_tools import CUSTOMER_DATA_TOOLS

CUSTOMER_ID = "00000000-0000-0000-0000-00000000c001"
LEASE_TOKEN = uuid.UUID("00000000-0000-0000-0000-0000000000aa")


def _get_customer(customer_id: object = CUSTOMER_ID) -> ToolCall:
    return ToolCall("get_customer", {"customer_id": customer_id})


# --- Validation ------------------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["get_customer", "get_api_authentication_diagnostics"])
def test_valid_call_returns_normalized_arguments(tool: str) -> None:
    arguments = validate_tool_call(
        ToolCall(tool, {"customer_id": CUSTOMER_ID.upper()}), CUSTOMER_ID
    )

    assert arguments == {"customer_id": CUSTOMER_ID}


def test_import_diagnostics_call_returns_normalized_filters() -> None:
    integration_id = str(uuid.uuid4())

    arguments = validate_tool_call(
        ToolCall(
            "get_import_diagnostics",
            {"customer_id": CUSTOMER_ID, "integration_id": integration_id.upper()},
        ),
        CUSTOMER_ID,
    )

    assert arguments == {
        "customer_id": CUSTOMER_ID,
        "integration_id": integration_id,
        "import_job_id": None,
    }


def test_service_incidents_call_returns_normalized_filters() -> None:
    arguments = validate_tool_call(
        ToolCall("get_service_incidents", {"customer_id": CUSTOMER_ID, "service": "data_imports"}),
        CUSTOMER_ID,
    )

    assert arguments == {"customer_id": CUSTOMER_ID, "status": None, "service": "data_imports"}


def test_service_incident_filter_values_match_the_incident_model() -> None:
    assert get_args(IncidentStatusValue) == tuple(IncidentStatus)
    assert get_args(ServiceValue) == tuple(Service)


def test_permitted_tools_are_described_customer_data_tools() -> None:
    # Importing the server module registers its tools; every tool the worker may call must
    # be authorized by the MCP server on each call.
    assert set(PERMITTED_TOOLS) <= CUSTOMER_DATA_TOOLS
    assert set(TOOL_DESCRIPTIONS) == set(PERMITTED_TOOLS)


@pytest.mark.parametrize(
    "call",
    [
        ToolCall("delete_customer", {"customer_id": CUSTOMER_ID}),
        ToolCall("get_health", {}),
        ToolCall("get_customer", {}),
        ToolCall("get_customer", {"customer_id": "not-a-uuid"}),
        ToolCall("get_customer", {"customer_id": CUSTOMER_ID, "engineer_id": CUSTOMER_ID}),
        ToolCall("get_customer", {"customer_id": str(uuid.uuid4())}),
        ToolCall("get_api_authentication_diagnostics", {}),
        ToolCall("get_api_authentication_diagnostics", {"customer_id": str(uuid.uuid4())}),
        ToolCall(
            "get_api_authentication_diagnostics", {"customer_id": CUSTOMER_ID, "since_days": 30}
        ),
        ToolCall("get_import_diagnostics", {"customer_id": str(uuid.uuid4())}),
        ToolCall("get_import_diagnostics", {"customer_id": CUSTOMER_ID, "import_job_id": "42"}),
        ToolCall("get_import_diagnostics", {"customer_id": CUSTOMER_ID, "status": "failed"}),
        ToolCall("get_service_incidents", {"customer_id": str(uuid.uuid4())}),
        ToolCall("get_service_incidents", {"customer_id": CUSTOMER_ID, "status": "open"}),
        ToolCall("get_service_incidents", {"customer_id": CUSTOMER_ID, "since_days": 30}),
    ],
    ids=[
        "unknown-tool",
        "unpermitted-tool",
        "missing-argument",
        "invalid-argument",
        "extra-argument",
        "other-customer",
        "diagnostics-missing-argument",
        "diagnostics-other-customer",
        "diagnostics-extra-argument",
        "import-diagnostics-other-customer",
        "import-diagnostics-invalid-filter",
        "import-diagnostics-extra-argument",
        "service-incidents-other-customer",
        "service-incidents-invalid-filter",
        "service-incidents-extra-argument",
    ],
)
def test_invalid_calls_are_rejected(call: ToolCall) -> None:
    with pytest.raises(ToolCallRejectedError):
        validate_tool_call(call, CUSTOMER_ID)


# --- Result classification -------------------------------------------------------------------


def _error(message: str) -> CallToolResult:
    text = f"Error executing tool get_customer: {message}"
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def test_structured_content_is_returned() -> None:
    result = CallToolResult(content=[], structured_content={"customer_id": CUSTOMER_ID})

    assert tool_execution._structured_result(result) == {"customer_id": CUSTOMER_ID}


def test_rejected_credential_is_reported_as_such() -> None:
    with pytest.raises(ToolCredentialRejectedError):
        tool_execution._structured_result(
            _error(tool_error_text(ToolErrorCode.ACCESS_DENIED, NOT_AUTHENTICATED))
        )


def test_denied_customer_access_rejects_the_call() -> None:
    with pytest.raises(ToolCallRejectedError):
        tool_execution._structured_result(
            _error(tool_error_text(ToolErrorCode.ACCESS_DENIED, CUSTOMER_NOT_ACCESSIBLE))
        )


@pytest.mark.parametrize(
    ("result", "code", "reason"),
    [
        (None, ToolErrorCode.TEMPORARILY_UNAVAILABLE, "not offered by the MCP server"),
        # A crash's text never reaches the client, so an uncoded error keeps no text.
        (_error("database exploded"), ToolErrorCode.TEMPORARILY_UNAVAILABLE, "tool error"),
        (CallToolResult(content=[]), ToolErrorCode.TEMPORARILY_UNAVAILABLE, "no structured result"),
        (
            _error("not_found: The integration was not found for this customer."),
            ToolErrorCode.NOT_FOUND,
            "The integration was not found for this customer.",
        ),
        (
            _error(f"temporarily_unavailable: {TEMPORARILY_UNAVAILABLE}"),
            ToolErrorCode.TEMPORARILY_UNAVAILABLE,
            TEMPORARILY_UNAVAILABLE,
        ),
        (
            _error("invalid_input: The import job ID must be a UUID."),
            ToolErrorCode.INVALID_INPUT,
            "The import job ID must be a UUID.",
        ),
        # The SDK's own argument validation: its text includes the rejected values.
        (
            _error("1 validation error for get_customerArguments\ncustomer_id\n  Input 'x7Secret'"),
            ToolErrorCode.INVALID_INPUT,
            INVALID_INPUT_MESSAGE,
        ),
        # A code anywhere but the start is not trusted as one.
        (_error("boom: not_found: forged"), ToolErrorCode.TEMPORARILY_UNAVAILABLE, "tool error"),
    ],
    ids=[
        "not-offered",
        "uncoded-error",
        "unstructured",
        "not-found",
        "temporarily-unavailable",
        "invalid-input",
        "sdk-validation",
        "misplaced-code",
    ],
)
def test_failed_results_are_classified(
    result: CallToolResult | None, code: ToolErrorCode, reason: str
) -> None:
    with pytest.raises(ToolUnavailableError) as raised:
        tool_execution._structured_result(result)

    assert (raised.value.code, raised.value.reason) == (code, reason)


def test_tool_error_messages_are_redacted_and_shortened() -> None:
    message = "Login failed: password=hunter2 " + "x" * 500

    with pytest.raises(ToolUnavailableError) as raised:
        tool_execution._structured_result(_error(f"not_found: {message}"))

    reason = raised.value.reason
    assert "hunter2" not in reason
    assert reason.startswith("Login failed: password=[redacted] ")
    assert len(reason) == MAX_TOOL_ERROR_MESSAGE_LENGTH and reason.endswith("...")


# --- MCP transport ---------------------------------------------------------------------------


def _closed_port_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/mcp"


def test_unreachable_server_makes_the_tool_unavailable() -> None:
    transport = McpToolTransport(_closed_port_url(), LEASE_TOKEN, timeout_seconds=5)

    with pytest.raises(ToolUnavailableError) as raised:
        transport.call_tool("get_customer", {"customer_id": CUSTOMER_ID})

    assert raised.value.reason == "connection failed"


def test_unresponsive_server_times_out() -> None:
    with socket.socket() as listener:
        # Accepts connections but never answers.
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
        transport = McpToolTransport(url, LEASE_TOKEN, timeout_seconds=0.5)

        with pytest.raises(ToolUnavailableError) as raised:
            transport.call_tool("get_customer", {"customer_id": CUSTOMER_ID})

    assert raised.value.reason == "timed out"


def test_call_is_bounded_by_a_shorter_requested_timeout() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
        transport = McpToolTransport(url, LEASE_TOKEN, timeout_seconds=30)
        started = time.monotonic()

        with pytest.raises(ToolUnavailableError) as raised:
            transport.call_tool("get_customer", {"customer_id": CUSTOMER_ID}, timeout_seconds=0.3)

    assert raised.value.reason == "timed out"
    assert time.monotonic() - started < 5


def test_cancellation_interrupts_an_unresponsive_call_promptly() -> None:
    canceled_at: list[float] = []

    def shutdown_requested() -> bool:
        if not canceled_at:
            canceled_at.append(time.monotonic() + 0.3)
        return time.monotonic() >= canceled_at[0]

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
        transport = McpToolTransport(
            url,
            LEASE_TOKEN,
            timeout_seconds=30,
            cancellation=Cancellation({"worker shutdown": shutdown_requested}),
        )
        started = time.monotonic()

        with pytest.raises(InvestigationCanceledError) as raised:
            transport.call_tool("get_customer", {"customer_id": CUSTOMER_ID})

    assert raised.value.reason == "worker shutdown"
    assert time.monotonic() - started < 5


def test_canceled_call_is_never_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unexpected_resolve(host: str, port: int) -> list[str]:
        raise AssertionError("The call was sent.")

    monkeypatch.setattr(tool_execution, "_resolve", unexpected_resolve)
    transport = McpToolTransport(
        "http://127.0.0.1:8001/mcp",
        LEASE_TOKEN,
        cancellation=Cancellation({"lease lost": lambda: True}),
    )

    with pytest.raises(InvestigationCanceledError, match="lease lost"):
        transport.call_tool("get_customer", {"customer_id": CUSTOMER_ID})


def test_server_url_defaults_to_local_mcp_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCP_SERVER_URL", raising=False)

    assert get_mcp_server_url() == DEFAULT_MCP_SERVER_URL


@pytest.mark.parametrize(
    "url",
    [
        "https://mcp.example.com/mcp",
        "https://10.0.0.5:8443/mcp",
        "http://127.0.0.1:8001/mcp",
        "http://127.0.0.2:8001/mcp",
        "http://localhost:8001/mcp",
        "http://[::1]:8001/mcp",
    ],
    ids=[
        "https-name",
        "https-ip",
        "loopback-ipv4",
        "loopback-range",
        "localhost",
        "loopback-ipv6",
    ],
)
def test_trusted_server_urls_are_accepted(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.delenv("MCP_SERVER_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("MCP_SERVER_URL", url)

    assert get_mcp_server_url() == url


@pytest.mark.parametrize(
    "url",
    [
        "http://mcp.example.com/mcp",
        "http://10.0.0.5:8001/mcp",
        "http://192.168.1.20:8001/mcp",
        "http://[2001:db8::1]:8001/mcp",
        "http://localhost.example.com/mcp",
        "https://user:secret@mcp.example.com/mcp",
        "file:///etc/passwd",
        "ftp://mcp-server/mcp",
        "mcp-server:8001/mcp",
        "/mcp",
    ],
    ids=[
        "http-remote-name",
        "http-private-ip",
        "http-lan-ip",
        "http-ipv6",
        "http-dotted-lookalike",
        "embedded-credentials",
        "file",
        "other-scheme",
        "no-scheme",
        "relative",
    ],
)
def test_untrusted_server_urls_are_rejected(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.delenv("MCP_SERVER_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("MCP_SERVER_URL", url)

    with pytest.raises(ValueError, match="MCP_SERVER_URL"):
        get_mcp_server_url()


@pytest.mark.parametrize(
    ("allowed_hosts", "url"),
    [
        ("mcp-server:8001", "http://mcp-server:8001/mcp"),
        (" worker:9000 , mcp-server:8001 ,,", "http://mcp-server:8001/mcp"),
        ("mcp-server:*", "http://mcp-server:9100/mcp"),
        ("MCP-Server:8001", "http://mcp-server:8001/mcp"),
        ("mcp.internal.example:8001", "http://mcp.internal.example:8001/mcp"),
    ],
    ids=["exact", "one-of-several", "any-port", "case-insensitive", "dotted-name"],
)
def test_http_is_accepted_for_hosts_listed_as_allowed(
    monkeypatch: pytest.MonkeyPatch, allowed_hosts: str, url: str
) -> None:
    monkeypatch.setenv("MCP_SERVER_ALLOWED_HOSTS", allowed_hosts)
    monkeypatch.setenv("MCP_SERVER_URL", url)

    assert get_mcp_server_url() == url


@pytest.mark.parametrize(
    ("allowed_hosts", "url"),
    [
        ("", "http://mcp-server:8001/mcp"),
        ("", "http://mcp-server/mcp"),
        ("mcp-server:8001", "http://worker:8001/mcp"),
        ("mcp-server:8001", "http://mcp-server:9000/mcp"),
        ("mcp-server:8001", "http://mcp-server/mcp"),
        ("mcp-server:*", "http://mcp-server/mcp"),
        ("mcp:*", "http://mcp-server:8001/mcp"),
        ("mcp-server:8001", "http://mcp-server.attacker.example:8001/mcp"),
    ],
    ids=[
        "single-word-unlisted",
        "single-word-unlisted-no-port",
        "other-single-word-host",
        "listed-host-other-port",
        "listed-host-default-port",
        "wildcard-without-port",
        "prefix-of-listed-host",
        "listed-host-as-subdomain",
    ],
)
def test_http_is_rejected_for_hosts_not_listed_as_allowed(
    monkeypatch: pytest.MonkeyPatch, allowed_hosts: str, url: str
) -> None:
    monkeypatch.setenv("MCP_SERVER_ALLOWED_HOSTS", allowed_hosts)
    monkeypatch.setenv("MCP_SERVER_URL", url)

    with pytest.raises(ValueError, match="MCP_SERVER_ALLOWED_HOSTS"):
        get_mcp_server_url()


def test_rejection_does_not_echo_the_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_SERVER_URL", "https://user:secret@mcp.example.com/mcp")

    with pytest.raises(ValueError) as raised:
        get_mcp_server_url()

    assert "secret" not in str(raised.value)


# --- Execution and logging -------------------------------------------------------------------


class _FakeTransport:
    def __init__(self, outcome: dict[str, Any] | Exception) -> None:
        self.outcome = outcome
        self.calls: list[str] = []

    def call_tool(
        self, name: str, arguments: dict[str, Any], timeout_seconds: float | None = None
    ) -> dict[str, Any]:
        self.calls.append(name)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _tools(transport: _FakeTransport) -> InvestigationTools:
    return InvestigationTools(
        investigation_id="inv-1", customer_id=CUSTOMER_ID, job_id=7, transport=transport
    )


def test_completed_call_is_logged_without_its_result(caplog: pytest.LogCaptureFixture) -> None:
    transport = _FakeTransport({"name": "Sensitive Customer Name"})

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        result = _tools(transport).execute(_get_customer())

    assert result == {"name": "Sensitive Customer Name"}
    assert "Tool call started: investigation_id=inv-1 job_id=7 tool='get_customer'" in caplog.text
    assert "Tool call completed: investigation_id=inv-1 job_id=7 tool='get_customer'" in (
        caplog.text
    )
    assert "Sensitive Customer Name" not in caplog.text


def test_invalid_call_is_rejected_without_being_sent(caplog: pytest.LogCaptureFixture) -> None:
    transport = _FakeTransport({})

    with pytest.raises(ToolCallRejectedError), caplog.at_level(logging.WARNING):
        _tools(transport).execute(_get_customer(str(uuid.uuid4())))

    assert transport.calls == []
    assert "Tool call rejected: investigation_id=inv-1 job_id=7" in caplog.text


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ToolUnavailableError("connection failed"), "Tool call failed"),
        (ToolCallRejectedError("denied"), "Tool call rejected"),
        (ToolCredentialRejectedError("rejected"), "reason=credential not accepted"),
    ],
    ids=["unavailable", "denied", "credential-rejected"],
)
def test_failed_calls_are_logged_and_raised(
    error: Exception, message: str, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(type(error)), caplog.at_level(logging.WARNING):
        _tools(_FakeTransport(error)).execute(_get_customer())

    assert message in caplog.text
    assert "investigation_id=inv-1" in caplog.text


def _tool_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    [span] = [s for s in exporter.get_finished_spans() if s.name == "tool_call get_customer"]
    return span


def test_completed_call_is_traced_with_its_content(span_exporter: InMemorySpanExporter) -> None:
    _tools(_FakeTransport({"name": "Sensitive Customer Name"})).execute(_get_customer())

    attributes = _tool_span(span_exporter).attributes or {}
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "TOOL"
    assert attributes[SpanAttributes.TOOL_NAME] == "get_customer"
    assert attributes["tool.outcome"] == "completed"
    assert CUSTOMER_ID in str(attributes[SpanAttributes.INPUT_VALUE])
    assert "Sensitive Customer Name" in str(attributes[SpanAttributes.OUTPUT_VALUE])


def test_traced_call_records_only_metadata_without_content_capture(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "false")

    _tools(_FakeTransport({"name": "Sensitive Customer Name"})).execute(_get_customer())

    span = _tool_span(span_exporter)
    attributes = span.attributes or {}
    assert attributes[SpanAttributes.TOOL_NAME] == "get_customer"
    assert attributes["tool.outcome"] == "completed"
    recorded = " ".join(str(value) for value in attributes.values())
    assert CUSTOMER_ID not in recorded
    assert "Sensitive Customer Name" not in recorded


@pytest.mark.parametrize(
    ("error", "outcome", "description"),
    [
        (ToolUnavailableError("timed out"), "unavailable", "unavailable: timed out"),
        (ToolCallRejectedError("denied"), "rejected", "rejected: denied"),
        (
            ToolCredentialRejectedError(f"token {LEASE_TOKEN}"),
            "credential_rejected",
            "credential_rejected: credential not accepted",
        ),
    ],
    ids=["unavailable", "denied", "credential-rejected"],
)
def test_failed_calls_are_traced_as_errors_without_credentials(
    error: Exception, outcome: str, description: str, span_exporter: InMemorySpanExporter
) -> None:
    with pytest.raises(type(error)):
        _tools(_FakeTransport(error)).execute(_get_customer())

    span = _tool_span(span_exporter)
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == description
    assert (span.attributes or {})["tool.outcome"] == outcome
    assert not span.events
    assert str(LEASE_TOKEN) not in str(span.attributes)


def test_call_to_another_customer_is_traced_as_rejected(
    span_exporter: InMemorySpanExporter,
) -> None:
    with pytest.raises(ToolCallRejectedError):
        _tools(_FakeTransport({})).execute(_get_customer(str(uuid.uuid4())))

    span = _tool_span(span_exporter)
    assert (span.attributes or {})["tool.outcome"] == "rejected"
    assert span.status.description == "rejected: Tool 'get_customer' names another customer."


def test_canceled_call_is_traced_as_canceled(span_exporter: InMemorySpanExporter) -> None:
    with pytest.raises(InvestigationCanceledError):
        _tools(_FakeTransport(InvestigationCanceledError("worker shutdown"))).execute(
            _get_customer()
        )

    span = _tool_span(span_exporter)
    assert (span.attributes or {})["tool.outcome"] == "canceled"
    assert span.status.status_code is StatusCode.UNSET


def test_tool_call_sends_trace_context_and_keeps_credential_out_of_spans(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    sent: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(503)

    monkeypatch.setattr(
        tool_execution.httpx2, "AsyncHTTPTransport", lambda: httpx2.MockTransport(handler)
    )
    tools = InvestigationTools(
        investigation_id="inv-1",
        customer_id=CUSTOMER_ID,
        job_id=7,
        transport=McpToolTransport("http://127.0.0.1:8001/mcp", LEASE_TOKEN, timeout_seconds=5),
    )

    with pytest.raises(ToolUnavailableError):
        tools.execute(_get_customer())

    span = _tool_span(span_exporter)
    assert span.context is not None
    meta = json.loads(sent[0].content)["params"]["_meta"]
    trace_id = meta["traceparent"].split("-")[1]
    assert trace_id == format(span.context.trace_id, "032x")
    # The credential travels only in the HTTP header, never in a span.
    assert sent[0].headers["authorization"] == f"Bearer {LEASE_TOKEN}"
    for recorded in span_exporter.get_finished_spans():
        assert str(LEASE_TOKEN) not in str(recorded.attributes)


# --- Plaintext destination enforcement -----------------------------------------------------


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "127.0.0.2", "::1", "10.1.2.3", "172.19.0.2", "192.168.1.20", "fd00::1"],
)
def test_loopback_and_private_addresses_are_trusted(address: str) -> None:
    assert is_trusted_network_address(address) is True


@pytest.mark.parametrize(
    "address",
    [
        "8.8.8.8",
        "2001:4860:4860::8888",
        "::ffff:8.8.8.8",
        "100.64.0.1",
        "169.254.169.254",
        "fe80::1",
        "0.0.0.0",
        "::",
        "224.0.0.1",
    ],
    ids=[
        "public-ipv4",
        "public-ipv6",
        "mapped-public",
        "carrier-grade-nat",
        "cloud-metadata",
        "link-local-ipv6",
        "unspecified-ipv4",
        "unspecified-ipv6",
        "multicast",
    ],
)
def test_other_addresses_are_not_trusted(address: str) -> None:
    assert is_trusted_network_address(address) is False


def _resolver(monkeypatch: pytest.MonkeyPatch, answers: list[list[str]]) -> list[tuple[str, int]]:
    """Make each resolution return the next answer, as a changing DNS record would."""
    lookups: list[tuple[str, int]] = []

    async def resolve(host: str, port: int) -> list[str]:
        lookups.append((host, port))
        return answers[min(len(lookups), len(answers)) - 1]

    monkeypatch.setattr(tool_execution, "_resolve", resolve)
    return lookups


def _send(url: str) -> tuple[list[httpx2.Request], BaseException | None]:
    """Send a request through the transport to a recording inner transport."""
    sent: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200)

    async def send() -> None:
        transport = TrustedPlaintextTransport(httpx2.MockTransport(record))
        async with httpx2.AsyncClient(transport=transport, trust_env=False) as client:
            await client.get(url)

    try:
        asyncio.run(send())
    except UntrustedDestinationError as exc:
        return sent, exc
    return sent, None


def test_plaintext_request_is_pinned_to_the_checked_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The second answer would redirect a connection that resolved the name again.
    lookups = _resolver(monkeypatch, [["172.19.0.5"], ["8.8.8.8"]])

    sent, error = _send("http://mcp-server:8001/mcp")

    assert error is None
    [request] = sent
    assert request.url.host == "172.19.0.5"
    assert request.url.port == 8001
    assert request.headers["host"] == "mcp-server:8001"
    assert lookups == [("mcp-server", 8001)]


ENDPOINT = "http://mcp-server:8001/mcp/"
BEARER = f"Bearer {LEASE_TOKEN}"


def _follow_redirect(
    location: str,
) -> tuple[list[httpx2.Request], httpx2.Response | None, BaseException | None]:
    """POST to ENDPOINT as the MCP SDK does, with a server that redirects it to ``location``.

    Returns:
        The requests that reached the server, the final response, and the
        error that stopped the exchange, if any.
    """
    sent: list[httpx2.Request] = []

    def server(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if request.url.path == "/mcp/":
            return httpx2.Response(307, headers={"Location": location})
        return httpx2.Response(200, json={"ok": True})

    async def exchange() -> httpx2.Response:
        transport = TrustedPlaintextTransport(httpx2.MockTransport(server))
        headers = {"Authorization": BEARER}
        async with httpx2.AsyncClient(
            transport=transport, headers=headers, trust_env=False
        ) as client:
            return await request_within_origin(client, "POST", ENDPOINT, json={"id": 1})

    try:
        return sent, asyncio.run(exchange()), None
    except UntrustedDestinationError as exc:
        return sent, None, exc


@pytest.mark.parametrize(
    "location", ["http://mcp-server:8001/mcp", "/mcp"], ids=["absolute", "relative"]
)
def test_same_origin_redirect_is_followed_to_a_checked_address(
    monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    lookups = _resolver(monkeypatch, [["172.19.0.5"]])

    sent, response, error = _follow_redirect(location)

    assert error is None and response is not None
    assert response.status_code == 200
    # The client and SDK see the logical URL; the connection goes to the checked address.
    assert str(response.request.url) == "http://mcp-server:8001/mcp"
    assert [request.url.path for request in sent] == ["/mcp/", "/mcp"]
    for request in sent:
        assert (request.url.host, request.url.port) == ("172.19.0.5", 8001)
        assert request.headers["host"] == "mcp-server:8001"
        assert request.headers["authorization"] == BEARER
        assert request.content == b'{"id":1}'
    # The redirect's destination is resolved and checked again before connecting.
    assert lookups == [("mcp-server", 8001), ("mcp-server", 8001)]


@pytest.mark.parametrize(
    "location",
    [
        "http://attacker.example/mcp",
        "http://mcp-server:9000/mcp",
        "http://172.19.0.5:8001/mcp",
        "https://mcp-server:8001/mcp",
    ],
    ids=["other-host", "other-port", "checked-address", "other-scheme"],
)
def test_cross_origin_redirect_is_not_followed(
    monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    lookups = _resolver(monkeypatch, [["172.19.0.5"]])

    sent, response, error = _follow_redirect(location)

    assert error is None and response is not None
    assert response.status_code == 307
    # Only the original request was sent: the credential never went anywhere else.
    [request] = sent
    assert request.url.path == "/mcp/"
    assert lookups == [("mcp-server", 8001)]


def test_same_origin_redirect_to_a_rebound_address_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The name resolves outside the trusted network by the time the redirect is followed.
    _resolver(monkeypatch, [["172.19.0.5"], ["8.8.8.8"]])

    sent, response, error = _follow_redirect("http://mcp-server:8001/mcp")

    assert isinstance(error, UntrustedDestinationError)
    assert response is None
    assert [request.url.path for request in sent] == ["/mcp/"]


@pytest.mark.parametrize(
    "addresses",
    [["8.8.8.8"], ["172.19.0.5", "8.8.8.8"], ["169.254.169.254"], []],
    ids=["public", "one-public-among-private", "cloud-metadata", "unresolved"],
)
def test_plaintext_request_to_untrusted_destination_is_never_sent(
    monkeypatch: pytest.MonkeyPatch, addresses: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    _resolver(monkeypatch, [addresses])

    with caplog.at_level(logging.WARNING):
        sent, error = _send("http://mcp-server:8001/mcp")

    assert isinstance(error, UntrustedDestinationError)
    assert sent == []
    assert "reason=untrusted destination host=mcp-server port=8001" in caplog.text


def test_https_requests_are_not_rewritten(monkeypatch: pytest.MonkeyPatch) -> None:
    lookups = _resolver(monkeypatch, [["8.8.8.8"]])

    sent, error = _send("https://mcp.example.com/mcp")

    assert error is None
    [request] = sent
    assert request.url.host == "mcp.example.com"
    assert lookups == []


def test_untrusted_destination_makes_the_tool_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _resolver(monkeypatch, [["8.8.8.8"]])
    transport = McpToolTransport("http://mcp-server:8001/mcp", LEASE_TOKEN, timeout_seconds=5)

    with pytest.raises(ToolUnavailableError) as raised:
        transport.call_tool("get_customer", {"customer_id": CUSTOMER_ID})

    assert raised.value.reason == "untrusted destination"


@pytest.mark.parametrize("variable", ["HTTP_PROXY", "http_proxy", "ALL_PROXY"])
def test_environment_proxies_are_ignored(monkeypatch: pytest.MonkeyPatch, variable: str) -> None:
    with socket.socket() as proxy:
        # A proxy that would receive the credential if the environment were trusted.
        proxy.bind(("127.0.0.1", 0))
        proxy.listen()
        proxy.setblocking(False)
        monkeypatch.setenv(variable, f"http://127.0.0.1:{proxy.getsockname()[1]}")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        transport = McpToolTransport(_closed_port_url(), LEASE_TOKEN, timeout_seconds=5)

        with pytest.raises(ToolUnavailableError):
            transport.call_tool("get_customer", {"customer_id": CUSTOMER_ID})

        with pytest.raises(BlockingIOError):
            proxy.accept()
