"""Registration of MCP tools that return customer data.

Every tool that returns customer data must be registered with
``customer_data_tool``, which authenticates and authorizes each call before the
tool runs. A tool function never reads the credential or checks access itself,
so it cannot forget to.

Each call must send the lease token of the running job it is made for as
``Authorization: Bearer <lease-token>``. The token is a credential: it is read
only from the HTTP header, and never logged or returned.

Every string a tool returns is passed through ``redaction.redact_secret_text``
before it leaves the server, as defense in depth: diagnostic data must not
contain credentials in the first place.

Tool errors carry a ``ToolErrorCode`` and a safe message; see
``tool_error``. A database failure, during authorization or in the tool, is
reported as ``temporarily_unavailable`` without its details, which are logged
by exception type only.

Each call is traced as an OpenInference tool span, nested under the MCP SDK's
server span, which continues the worker's trace from the request's ``_meta``.
The span records the authorization outcome, the investigation as its session,
and any error code; its arguments and redacted result only if
``OTEL_CAPTURE_CONTENT`` is enabled. The credential is never recorded.
"""

import functools
import inspect
import json
import logging
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry.trace import Span, Status, StatusCode
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from agentic_technical_intelligence.database import get_session_factory
from agentic_technical_intelligence.identity.authorization import CustomerAccessDeniedError
from agentic_technical_intelligence.investigations.tool_access import (
    CUSTOMER_NOT_ACCESSIBLE,
    NOT_AUTHENTICATED,
    TEMPORARILY_UNAVAILABLE,
    ToolAuthenticationError,
    ToolErrorCode,
    authenticate_tool_call,
    parse_tool_error,
    require_investigation_customer,
    tool_error_text,
)
from agentic_technical_intelligence.redaction import redact_text_values
from agentic_technical_intelligence.telemetry import get_tracer

logger = logging.getLogger(__name__)

READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)

# Names of the tools registered with customer_data_tool.
CUSTOMER_DATA_TOOLS: set[str] = set()

# The parameters every customer data tool function starts with.
REQUIRED_PARAMETERS = ["session", "customer_id"]
CONTEXT_PARAMETER = "ctx"

# Attributes and values recorded on each tool call's span.
AUTHORIZATION = "tool.authorization"
AUTHORIZED = "authorized"
UNAUTHENTICATED = "unauthenticated"
CUSTOMER_DENIED = "customer_denied"
TOOL_ERROR_CODE = "tool.error_code"


def tool_error(code: ToolErrorCode, message: str) -> ToolError:
    """Return a tool error the worker can classify and show the agent.

    Args:
        code: Why the call failed.
        message: A safe, application-written explanation; never exception
            details, credentials, or another customer's data.

    Returns:
        The error to raise from a tool.
    """
    return ToolError(tool_error_text(code, message))


def _redacted_result[T](result: T) -> T:
    """Return a tool result with every string passed through text redaction."""
    if not isinstance(result, BaseModel):
        raise TypeError("Customer data tools must return a Pydantic model.")
    return result.model_validate(redact_text_values(result.model_dump()))


def bearer_token(ctx: Context) -> uuid.UUID | None:
    """Return the lease token from the HTTP ``Authorization`` header, if well formed.

    Args:
        ctx: The MCP request context.

    Returns:
        The lease token, or ``None`` if the call has no HTTP request or no
        well-formed ``Bearer`` credential.
    """
    request = ctx.request_context.request
    if request is None:
        return None
    scheme, _, credentials = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    try:
        return uuid.UUID(credentials.strip())
    except ValueError:
        return None


@contextmanager
def _authorized_session(
    tool_name: str, ctx: Context, customer_id: uuid.UUID, span: Span
) -> Generator[Session]:
    """Provide a database session once the call may access the customer's data.

    Records the authorization outcome, and the investigation once authenticated,
    on the call's span.

    Raises:
        ToolError: If the call is not authenticated or may not access the customer.
    """
    lease_token = bearer_token(ctx)
    if lease_token is None:
        logger.warning("Tool call rejected: tool=%s reason=missing credential", tool_name)
        span.set_attribute(AUTHORIZATION, UNAUTHENTICATED)
        raise tool_error(ToolErrorCode.ACCESS_DENIED, NOT_AUTHENTICATED)
    with get_session_factory()() as session:
        try:
            caller = authenticate_tool_call(session, lease_token)
            span.set_attribute(SpanAttributes.SESSION_ID, str(caller.investigation_id))
            require_investigation_customer(session, caller, customer_id)
        except ToolAuthenticationError:
            span.set_attribute(AUTHORIZATION, UNAUTHENTICATED)
            raise tool_error(ToolErrorCode.ACCESS_DENIED, NOT_AUTHENTICATED) from None
        except CustomerAccessDeniedError:
            span.set_attribute(AUTHORIZATION, CUSTOMER_DENIED)
            raise tool_error(ToolErrorCode.ACCESS_DENIED, CUSTOMER_NOT_ACCESSIBLE) from None
        span.set_attribute(AUTHORIZATION, AUTHORIZED)
        yield session


@contextmanager
def _tool_span(tool_name: str, arguments: dict[str, Any]) -> Generator[Span]:
    """Trace a tool call as the current span, recording a tool error's code.

    Error messages are not recorded: the span's status names the error code only.
    """
    tracer = get_tracer(__name__)
    with tracer.start_as_current_span(
        f"tool {tool_name}",
        attributes={
            SpanAttributes.TOOL_NAME: tool_name,
            SpanAttributes.INPUT_VALUE: json.dumps(arguments, default=str),
            SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
        },
        record_exception=False,
        set_status_on_exception=False,
        openinference_span_kind=OpenInferenceSpanKindValues.TOOL,
    ) as span:
        try:
            yield span
        except ToolError as exc:
            parsed = parse_tool_error(str(exc))
            code = parsed[0].value if parsed else "tool_error"
            span.set_attribute(TOOL_ERROR_CODE, code)
            span.set_status(Status(StatusCode.ERROR, code))
            raise


def _run_tool[T](fn: Callable[..., T], ctx: Context, arguments: dict[str, Any], span: Span) -> T:
    """Authorize a call, run the tool, and return its redacted result.

    Raises:
        ToolError: If the call is not authorized, the tool fails, or the
            database is unavailable.
    """
    try:
        with _authorized_session(fn.__name__, ctx, arguments["customer_id"], span) as session:
            result = _redacted_result(fn(session, **arguments))
    except SQLAlchemyError as exc:
        # The exception's text can name the database; only its type is logged.
        logger.warning(
            "Tool call failed: tool=%s reason=database error error=%s",
            fn.__name__,
            type(exc).__name__,
        )
        raise tool_error(ToolErrorCode.TEMPORARILY_UNAVAILABLE, TEMPORARILY_UNAVAILABLE) from None
    if isinstance(result, BaseModel):
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, result.model_dump_json())
        span.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.JSON.value)
    return result


def customer_data_tool[T](
    server: MCPServer, *, title: str
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Register a read-only MCP tool that returns data about one customer.

    The decorated function's first parameters must be ``session: Session`` and
    ``customer_id: uuid.UUID``. Clients see every parameter except ``session``.
    Before each call, the caller is authenticated from its bearer credential and
    must be allowed to access ``customer_id``; only then is the function called,
    with a database session for the same check. Failures are reported with a
    ``ToolErrorCode``: ``access_denied`` for a rejected caller, and
    ``temporarily_unavailable`` for a database failure. The function reports its
    own failures with ``tool_error``. It must return a Pydantic model, whose
    strings are redacted before they are returned.

    Args:
        server: The MCP server to register the tool with.
        title: The tool's human-readable title.

    Returns:
        A decorator that registers the function and returns the registered tool.

    Raises:
        TypeError: If the function does not start with the required parameters.
    """

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        signature = inspect.signature(fn)
        parameters = list(signature.parameters.values())
        names = [parameter.name for parameter in parameters]
        if names[: len(REQUIRED_PARAMETERS)] != REQUIRED_PARAMETERS or CONTEXT_PARAMETER in names:
            raise TypeError(
                f"Customer data tool {fn.__name__!r} must start with parameters "
                f"{REQUIRED_PARAMETERS} and must not have a {CONTEXT_PARAMETER!r} parameter."
            )

        @functools.wraps(fn)
        def tool(ctx: Context, **arguments: Any) -> T:
            with _tool_span(fn.__name__, arguments) as span:
                return _run_tool(fn, ctx, arguments, span)

        # Clients see the function's parameters without the session, and the SDK
        # injects the request context.
        context = inspect.Parameter(
            CONTEXT_PARAMETER, inspect.Parameter.KEYWORD_ONLY, annotation=Context
        )
        visible = [*parameters[1:], context]
        visible_signature = signature.replace(parameters=visible)
        tool.__signature__ = visible_signature  # pyrefly: ignore[missing-attribute]
        tool.__annotations__ = {
            **{parameter.name: parameter.annotation for parameter in visible},
            "return": signature.return_annotation,
        }
        server.tool(annotations=READ_ONLY.model_copy(update={"title": title}))(tool)
        CUSTOMER_DATA_TOOLS.add(fn.__name__)
        return tool

    return decorator
