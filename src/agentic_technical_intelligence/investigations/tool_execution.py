"""Execution of MCP tool calls made by a running investigation.

The worker calls tools on the standalone MCP server over Streamable HTTP. Each
call carries the lease token of the job being executed as its bearer
credential, so the MCP server authenticates the running investigation and
rechecks the initiating engineer's access to its customer on every call; see
``tool_access``. The token is a credential: it is never logged, returned, or
stored in workflow state.

Before a call is sent, the worker validates it: only permitted tools may be
called, their arguments must match the tool's expected arguments, and a
customer ID argument must be the investigation's verified customer.

Outcomes are classified so the workflow can handle them safely:

- A call that is not permitted, has invalid arguments, or is denied access to
  the customer raises ``ToolCallRejectedError``.
- A call whose credential the MCP server rejects raises
  ``ToolCredentialRejectedError``. The caller decides from PostgreSQL whether
  the job's lease was lost or the credential was refused for another reason,
  such as a misconfigured MCP server.
- A connection failure, timeout, untrusted plaintext destination, tool the
  server does not offer, tool error, or result without structured content
  raises ``ToolUnavailableError``, whose ``code`` and ``reason`` are safe to
  show the model. A tool error's ``ToolErrorCode`` is kept: ``not_found`` and
  ``invalid_input`` tell the agent what to correct, and
  ``temporarily_unavailable`` that the tool could not answer. A tool error
  without a code is ``temporarily_unavailable``; its text is not kept. A tool
  error's message is shortened and stripped of anything secret-shaped before
  it is kept, in case a server includes more than it should.
- A call interrupted by cooperative cancellation, such as worker shutdown or
  lease loss, raises ``InvestigationCanceledError``; see ``cancellation``.

Each call is traced as an OpenInference tool span with its outcome. The MCP
SDK propagates the span's W3C trace context (``traceparent`` and
``tracestate``) to the MCP server in each request's ``_meta``, so the server's
spans join the investigation's trace. The credential is never recorded.

The lease token must not leave the trusted network in plaintext. Environment
proxy settings are ignored. For plain HTTP, the host is resolved once and every
resolved address must be a loopback or private network address; the connection
is then made to that checked address, so a DNS change between the check and the
connection cannot redirect it. HTTPS connections are authenticated by TLS.

Requests keep their logical URL, so the MCP SDK follows a redirect only within
the endpoint's origin and never sends the credential to another origin. Every
followed redirect is a new request, whose destination is checked the same way
before connecting.
"""

import asyncio
import ipaddress
import json
import logging
import os
import socket
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry.trace import Span, Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentic_technical_intelligence.identity.config import is_loopback_host
from agentic_technical_intelligence.investigations.cancellation import (
    Cancellation,
    InvestigationCanceledError,
    run_until_canceled,
)
from agentic_technical_intelligence.investigations.tool_access import (
    NOT_AUTHENTICATED,
    ToolErrorCode,
    parse_tool_error,
)
from agentic_technical_intelligence.mcp_server.main import (
    ALLOWED_HOSTS_ENV_VAR,
    get_extra_allowed_hosts,
)
from agentic_technical_intelligence.redaction import redact_secret_text
from agentic_technical_intelligence.telemetry import get_tracer

logger = logging.getLogger(__name__)

MCP_SERVER_URL_ENV_VAR = "MCP_SERVER_URL"
# Local development default: the MCP server's default address.
DEFAULT_MCP_SERVER_URL = "http://127.0.0.1:8001/mcp"

# Bounds each tool call, including connecting, listing tools, and calling the tool.
TOOL_CALL_TIMEOUT_SECONDS = 30.0
# The longest tool error message kept for the agent.
MAX_TOOL_ERROR_MESSAGE_LENGTH = 300
INVALID_INPUT_MESSAGE = "The MCP server rejected the tool's arguments."


class CustomerArguments(BaseModel):
    """Arguments of tools that take only the customer, such as ``get_customer``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    customer_id: uuid.UUID


class ImportDiagnosticsArguments(CustomerArguments):
    """Arguments of the ``get_import_diagnostics`` tool."""

    integration_id: uuid.UUID | None = Field(
        default=None, description="Only diagnose this integration of the customer."
    )
    import_job_id: uuid.UUID | None = Field(
        default=None, description="Only return this import job, whatever its status or age."
    )


# The values of ``incidents.models.IncidentStatus`` and ``Service``, inlined so the
# argument schema shown to the model lists them without definitions.
IncidentStatusValue = Literal["investigating", "identified", "monitoring", "resolved"]
ServiceValue = Literal[
    "api", "authentication", "data_imports", "integrations", "dashboards", "reporting"
]


class ServiceIncidentsArguments(CustomerArguments):
    """Arguments of the ``get_service_incidents`` tool."""

    status: IncidentStatusValue | None = Field(
        default=None, description="Only return incidents with this current status."
    )
    service: ServiceValue | None = Field(
        default=None, description="Only return incidents affecting this service."
    )


# The tools investigations may call, with the arguments each accepts.
PERMITTED_TOOLS: dict[str, type[BaseModel]] = {
    "get_customer": CustomerArguments,
    "get_api_authentication_diagnostics": CustomerArguments,
    "get_import_diagnostics": ImportDiagnosticsArguments,
    "get_service_incidents": ServiceIncidentsArguments,
}

# What each permitted tool provides, as described to the model selecting tools.
TOOL_DESCRIPTIONS: dict[str, str] = {
    "get_customer": (
        "Look up the investigation customer's account: its account reference, name, and "
        "when the account was created."
    ),
    "get_api_authentication_diagnostics": (
        "Investigate API key and permission problems, such as API requests rejected as "
        "unauthorized or for missing permissions, or exports and integrations failing to access "
        "the API: the customer's API keys with their status (active, revoked, or expired), "
        "scopes, expiry, revocation, and last use, the last seven days' authentication failures "
        "counted by reason (missing_credentials, unknown_key, revoked_key, expired_key, or "
        "insufficient_scope), and the most recent failures with their endpoint and key."
    ),
    "get_import_diagnostics": (
        "Investigate failed data imports and integrations: the customer's integrations with "
        "their status (active, paused, or disconnected) and when their imports last succeeded "
        "and failed, the number of failed imports in the last seven days, and the most recent "
        "failed imports with their status, failure reason, error summary, row counts, and times. "
        "Optionally limited to one integration, or to one import job by its ID."
    ),
    "get_service_incidents": (
        "Check whether the problem is related to a known service incident: incidents affecting "
        "the customer that are ongoing or were resolved in the last seven days, with their "
        "status, impact, affected services, summary, times, and latest updates. Optionally "
        "limited to one status or affected service."
    ),
}

# The argument through which the application, never the model, names the customer.
CUSTOMER_ARGUMENT = "customer_id"


@dataclass(frozen=True)
class ToolCall:
    """A tool call requested by the investigation workflow.

    Attributes:
        name: The tool to call.
        arguments: The tool's arguments, before validation.
    """

    name: str
    arguments: dict[str, Any]


class ToolCallRejectedError(Exception):
    """Raised when a tool call is not permitted, is invalid, or is denied access."""


class ToolCredentialRejectedError(Exception):
    """Raised when the MCP server does not accept the job's credential."""


class ToolUnavailableError(Exception):
    """Raised when a tool cannot provide a result.

    Attributes:
        reason: Why the tool is unavailable; safe to log and record as evidence.
        code: The kind of failure; safe to log and record as evidence.
    """

    def __init__(
        self, reason: str, code: ToolErrorCode = ToolErrorCode.TEMPORARILY_UNAVAILABLE
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


def _is_trusted_http_host(netloc: str) -> bool:
    """Return whether ``MCP_SERVER_ALLOWED_HOSTS`` lists a URL's ``host[:port]``.

    Matches as the MCP server matches ``Host`` headers: exactly, or by host for
    a ``host:*`` entry.
    """
    for allowed in get_extra_allowed_hosts():
        if netloc == allowed.lower():
            return True
        if allowed.endswith(":*") and netloc.startswith(allowed[:-2].lower() + ":"):
            return True
    return False


def get_mcp_server_url() -> str:
    """Return the MCP server URL configured in ``MCP_SERVER_URL``, or the default.

    Tool calls send the job's lease token, a credential, to this URL. HTTPS
    URLs are accepted. Plain HTTP is accepted only for loopback hosts and for
    hosts listed in ``MCP_SERVER_ALLOWED_HOSTS``, the trusted names the MCP
    server is reached by on the deployment's internal network, such as the
    Docker Compose service ``mcp-server:8001``.

    Returns:
        The URL of the MCP server's Streamable HTTP endpoint.

    Raises:
        ValueError: If the URL has no host, contains credentials, or would send
            the credential over plain HTTP to another host.
    """
    url = os.environ.get(MCP_SERVER_URL_ENV_VAR) or DEFAULT_MCP_SERVER_URL
    parts = urlsplit(url)
    host = parts.hostname
    if not host:
        raise ValueError(f"{MCP_SERVER_URL_ENV_VAR} must be an absolute http or https URL.")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{MCP_SERVER_URL_ENV_VAR} must not contain credentials.")
    if parts.scheme == "https":
        return url
    if parts.scheme == "http" and (
        is_loopback_host(host) or _is_trusted_http_host(parts.netloc.lower())
    ):
        return url
    raise ValueError(
        f"{MCP_SERVER_URL_ENV_VAR} must use HTTPS; plain HTTP is allowed only for loopback "
        f"hosts and hosts listed in {ALLOWED_HOSTS_ENV_VAR}."
    )


def validate_tool_call(call: ToolCall, customer_id: str) -> dict[str, Any]:
    """Validate a tool call before it is sent.

    Args:
        call: The requested tool call.
        customer_id: The investigation's verified customer.

    Returns:
        The validated arguments, in their JSON form.

    Raises:
        ToolCallRejectedError: If the tool is not permitted, its arguments are
            invalid, or it names a customer other than the investigation's.
    """
    arguments_model = PERMITTED_TOOLS.get(call.name)
    if arguments_model is None:
        raise ToolCallRejectedError(f"Tool {call.name!r} is not permitted.")
    try:
        arguments = arguments_model.model_validate(call.arguments)
    except ValidationError:
        raise ToolCallRejectedError(f"Invalid arguments for tool {call.name!r}.") from None
    requested_customer = getattr(arguments, CUSTOMER_ARGUMENT, None)
    if requested_customer is not None and str(requested_customer) != customer_id:
        raise ToolCallRejectedError(f"Tool {call.name!r} names another customer.")
    return arguments.model_dump(mode="json")


class ToolTransport(Protocol):
    """Sends validated tool calls to the tool server."""

    def call_tool(
        self, name: str, arguments: dict[str, Any], timeout_seconds: float | None = None
    ) -> dict[str, Any]:
        """Call a tool and return its structured result.

        ``timeout_seconds``, if set, bounds the call further, for example by the
        investigation's remaining duration.

        Raises:
            ToolCallRejectedError: If the server denies access to the customer.
            ToolCredentialRejectedError: If the server rejects the job's credential.
            ToolUnavailableError: If the tool cannot provide a result.
        """
        ...


class UntrustedDestinationError(Exception):
    """Raised when a plaintext MCP connection would leave the trusted network."""


def is_trusted_network_address(address: str) -> bool:
    """Return whether plaintext credentials may be sent to an IP address.

    Loopback and private network addresses, such as those of a Docker network,
    are trusted. Link-local addresses, including cloud metadata endpoints,
    unspecified, and multicast addresses are not.

    Args:
        address: An IPv4 or IPv6 address.

    Returns:
        ``True`` if the address is on the local machine or a private network.
    """
    ip = ipaddress.ip_address(address)
    if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        return False
    return ip.is_loopback or ip.is_private


async def _resolve(host: str, port: int) -> list[str]:
    """Return the IP addresses a host name resolves to."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


class TrustedPlaintextTransport(httpx2.AsyncBaseTransport):
    """Sends plain HTTP requests only to trusted network addresses.

    Each plain HTTP request's host is resolved once; the request is refused
    unless every address is trusted, and a copy is then sent to the first
    address with the original ``Host`` header. The caller's request is not
    modified, so the client and the MCP SDK see its logical URL, for example
    when they compare a redirect with the endpoint's origin. HTTPS requests are
    passed through unchanged.
    """

    def __init__(self, inner: httpx2.AsyncBaseTransport | None = None) -> None:
        self._inner = inner or httpx2.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Send a request, pinning plain HTTP to a checked trusted address.

        Raises:
            UntrustedDestinationError: If a plain HTTP host resolves to no
                address or to an address outside the trusted network.
        """
        if request.url.scheme != "http":
            return await self._inner.handle_async_request(request)
        address = await self._trusted_address(request.url.host, request.url.port or 80)
        # The headers already carry the logical Host header, which the copy keeps.
        pinned = httpx2.Request(
            request.method,
            request.url.copy_with(host=address),
            headers=httpx2.Headers(request.headers),
            stream=request.stream,
            extensions=request.extensions,
        )
        return await self._inner.handle_async_request(pinned)

    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()

    @staticmethod
    async def _trusted_address(host: str, port: int) -> str:
        addresses = await _resolve(host, port)
        if not addresses or not all(is_trusted_network_address(a) for a in addresses):
            logger.warning(
                "Plaintext connection refused: reason=untrusted destination host=%s port=%s",
                host,
                port,
            )
            raise UntrustedDestinationError
        return addresses[0]


def _caused_by(exc: BaseException, error_type: type[BaseException]) -> bool:
    """Return whether an exception, or one in an exception group, has ``error_type``."""
    if isinstance(exc, BaseExceptionGroup):
        return exc.subgroup(error_type) is not None
    return isinstance(exc, error_type)


class McpToolTransport:
    """Calls tools on the MCP server with a job's lease token as credential.

    Each call opens its own MCP session, bounded by the timeout, and is
    abandoned, closing its connection, as soon as cancellation is requested.
    """

    def __init__(
        self,
        url: str,
        lease_token: uuid.UUID,
        timeout_seconds: float = TOOL_CALL_TIMEOUT_SECONDS,
        cancellation: Cancellation | None = None,
    ) -> None:
        self._url = url
        self._lease_token = lease_token
        self._timeout_seconds = timeout_seconds
        self._cancellation = cancellation or Cancellation()

    def call_tool(
        self, name: str, arguments: dict[str, Any], timeout_seconds: float | None = None
    ) -> dict[str, Any]:
        """Call a tool on the MCP server and return its structured result.

        Args:
            name: The tool to call.
            arguments: The validated arguments.
            timeout_seconds: Bounds the call if shorter than the transport's
                own timeout, for example by the investigation's remaining duration.

        Returns:
            The tool's structured result.

        Raises:
            ToolCallRejectedError: If the server denies access to the customer.
            ToolCredentialRejectedError: If the server rejects the job's credential.
            ToolUnavailableError: If the server cannot be reached in time, a
                plain HTTP destination is not trusted, the server does not offer
                the tool, or the tool fails or returns no structured result.
            InvestigationCanceledError: If cancellation is requested before the
                call completes.
        """
        timeout = self._timeout_seconds
        if timeout_seconds is not None:
            timeout = min(timeout, timeout_seconds)
        try:
            result = run_until_canceled(
                lambda: self._call(name, arguments, timeout), self._cancellation
            )
        except InvestigationCanceledError:
            raise
        except TimeoutError:
            raise ToolUnavailableError("timed out") from None
        except Exception as exc:
            # Connection and protocol failures, often wrapped in exception groups.
            if _caused_by(exc, UntrustedDestinationError):
                raise ToolUnavailableError("untrusted destination") from None
            logger.debug("MCP call failed: tool=%s error=%s", name, type(exc).__name__)
            raise ToolUnavailableError("connection failed") from None
        return _structured_result(result)

    async def _call(
        self, name: str, arguments: dict[str, Any], timeout_seconds: float
    ) -> CallToolResult | None:
        headers = {"Authorization": f"Bearer {self._lease_token}"}
        # The overall deadline bounds the call; the HTTP client's longer timeout is a backstop.
        async with (
            asyncio.timeout(timeout_seconds),
            httpx2.AsyncClient(
                headers=headers,
                timeout=timeout_seconds + 5,
                # Proxies from the environment could carry the credential elsewhere.
                trust_env=False,
                transport=TrustedPlaintextTransport(),
            ) as http_client,
            Client(streamable_http_client(self._url, http_client=http_client)) as client,
        ):
            listed = await client.list_tools()
            if name not in {tool.name for tool in listed.tools}:
                return None
            return await client.call_tool(name, arguments)


def _safe_message(message: str) -> str:
    message = redact_secret_text(message)
    if len(message) > MAX_TOOL_ERROR_MESSAGE_LENGTH:
        return message[: MAX_TOOL_ERROR_MESSAGE_LENGTH - 3] + "..."
    return message


def _tool_error(text: str) -> Exception:
    """Return the exception for a tool error, classified by its ``ToolErrorCode``."""
    parsed = parse_tool_error(text)
    if parsed is None:
        # The SDK rejects arguments that fail the tool's input schema without a code;
        # its text includes the rejected values, so it is not kept.
        if "validation error" in text:
            return ToolUnavailableError(INVALID_INPUT_MESSAGE, ToolErrorCode.INVALID_INPUT)
        return ToolUnavailableError("tool error")
    code, message = parsed
    if code is ToolErrorCode.ACCESS_DENIED:
        if NOT_AUTHENTICATED in message:
            return ToolCredentialRejectedError("The MCP server rejected the job's credential.")
        return ToolCallRejectedError("The customer is not accessible in this investigation.")
    return ToolUnavailableError(_safe_message(message), code)


def _structured_result(result: CallToolResult | None) -> dict[str, Any]:
    """Return a tool result's structured content, or raise for a failed call."""
    if result is None:
        raise ToolUnavailableError("not offered by the MCP server")
    if result.is_error:
        message = " ".join(item.text for item in result.content if item.type == "text")
        raise _tool_error(message)
    if not isinstance(result.structured_content, dict):
        raise ToolUnavailableError("no structured result")
    return result.structured_content


@dataclass(frozen=True)
class InvestigationTools:
    """Executes validated tool calls for one execution of an investigation.

    Attributes:
        investigation_id: The investigation being executed.
        customer_id: The investigation's verified customer.
        job_id: The job executing the investigation.
        transport: Sends the calls; for investigation jobs, an ``McpToolTransport``.
    """

    investigation_id: str
    customer_id: str
    job_id: int
    transport: ToolTransport

    def execute(self, call: ToolCall, timeout_seconds: float | None = None) -> dict[str, Any]:
        """Validate and execute a tool call, logging its outcome.

        Args:
            call: The requested tool call.
            timeout_seconds: Bounds the call further, for example by the
                investigation's remaining duration.

        Returns:
            The tool's structured result.

        Raises:
            ToolCallRejectedError: If the call is not permitted, is invalid, or is
                denied access to the customer.
            ToolCredentialRejectedError: If the MCP server rejects the job's credential.
            ToolUnavailableError: If the tool cannot provide a result.
            InvestigationCanceledError: If cancellation is requested during the call.
        """
        trace = f"investigation_id={self.investigation_id} job_id={self.job_id} tool={call.name!r}"
        started = time.monotonic()
        with _tool_call_span(call) as span:
            try:
                arguments = validate_tool_call(call, self.customer_id)
                logger.info("Tool call started: %s", trace)
                result = self.transport.call_tool(call.name, arguments, timeout_seconds)
            except ToolCallRejectedError as exc:
                logger.warning("Tool call rejected: %s reason=%s", trace, exc)
                _record_tool_failure(span, TOOL_REJECTED, str(exc))
                raise
            except ToolCredentialRejectedError:
                logger.warning("Tool call rejected: %s reason=credential not accepted", trace)
                _record_tool_failure(span, TOOL_CREDENTIAL_REJECTED, "credential not accepted")
                raise
            except ToolUnavailableError as exc:
                logger.warning(
                    "Tool call failed: %s code=%s reason=%s", trace, exc.code, exc.reason
                )
                span.set_attribute(TOOL_ERROR_CODE, exc.code.value)
                _record_tool_failure(span, TOOL_UNAVAILABLE, exc.reason)
                raise
            except InvestigationCanceledError as exc:
                logger.info("Tool call canceled: %s reason=%s", trace, exc.reason)
                span.set_attribute(TOOL_OUTCOME, TOOL_CANCELED)
                raise
            span.set_attribute(TOOL_OUTCOME, TOOL_COMPLETED)
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, json.dumps(result, default=str))
            span.set_attribute(
                SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value
            )
        logger.info(
            "Tool call completed: %s duration_ms=%d", trace, (time.monotonic() - started) * 1000
        )
        return result


# Outcomes of a tool call, recorded on its span.
TOOL_OUTCOME = "tool.outcome"
TOOL_ERROR_CODE = "tool.error_code"
TOOL_COMPLETED = "completed"
TOOL_REJECTED = "rejected"
TOOL_CREDENTIAL_REJECTED = "credential_rejected"
TOOL_UNAVAILABLE = "unavailable"
TOOL_CANCELED = "canceled"


@contextmanager
def _tool_call_span(call: ToolCall) -> Generator[Span]:
    """Trace a tool call as the current OpenInference tool span.

    The MCP SDK's client spans nest under it and carry its trace context to
    the MCP server in each request's ``_meta``. The arguments and result are
    content, recorded only if ``OTEL_CAPTURE_CONTENT`` is enabled. The job's
    credential is sent in an HTTP header, which is never recorded.
    """
    tracer = get_tracer(__name__)
    with tracer.start_as_current_span(
        f"tool_call {call.name}",
        attributes={
            SpanAttributes.TOOL_NAME: call.name,
            SpanAttributes.INPUT_VALUE: json.dumps(call.arguments, default=str),
            SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
        },
        record_exception=False,
        set_status_on_exception=False,
        openinference_span_kind=OpenInferenceSpanKindValues.TOOL,
    ) as span:
        yield span


def _record_tool_failure(span: Span, outcome: str, reason: str) -> None:
    """Record a failed tool call with its application-written, safe reason."""
    span.set_attribute(TOOL_OUTCOME, outcome)
    span.set_status(Status(StatusCode.ERROR, f"{outcome}: {reason}"))
