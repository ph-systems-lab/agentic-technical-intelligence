"""Redaction of query strings, headers, and ASGI messages from Uvicorn request logs."""

import ipaddress
import logging

UVICORN_ACCESS_LOGGER = "uvicorn.access"
# Uvicorn logs WebSocket handshakes, accepted or rejected, on its error logger.
UVICORN_ERROR_LOGGER = "uvicorn.error"
WEBSOCKET_LOG_MARKER = '"WebSocket %s"'
# At DEBUG, the websockets library logs the handshake request line on Uvicorn's error logger.
WEBSOCKET_REQUEST_LINE_FORMATS = frozenset({"< %s %s %s", "< GET %s HTTP/1.1"})
# At DEBUG, it also logs each handshake request and response header, including cookies and
# credentials, so these records are dropped.
WEBSOCKET_HEADER_LINE_FORMATS = frozenset({"< %s: %s", "> %s: %s"})
REDACTED_QUERY = "[redacted]"
MAX_PORT = 65535
# Access and WebSocket handshake records start with the client address, "host:port" or "".
# With proxy headers enabled, Uvicorn takes it from the X-Forwarded-For header of a trusted peer.
CLIENT_ADDRESS_FORMAT_PREFIX = "%s - "
# At TRACE, Uvicorn logs every ASGI scope and message on this logger.
UVICORN_ASGI_LOGGER = "uvicorn.asgi"
# The TRACE record formats of Uvicorn's message logger. Records in any other format are replaced.
ASGI_RECORD_FORMATS = frozenset(
    {
        "%s [%d] Started scope=%s",
        "%s [%d] Receive %s",
        "%s [%d] Send %s",
        "%s [%d] Raised exception",
        "%s [%d] Completed",
    }
)
REDACTED_ASGI_RECORD = "ASGI record [redacted]"
ASGI_PREFIX = "ASGI"
ASGI_CLIENT_PREFIX_SUFFIX = " - ASGI"
# Scope and message keys whose scalar values are logged at TRACE. Every other value, including
# the query string, raw path, headers, bodies, subprotocols, close reasons, lifespan failure
# messages, and application state, is redacted.
ASGI_SCALAR_KEYS = frozenset(
    {"type", "http_version", "scheme", "method", "path", "root_path", "status", "more_body", "code"}
)
# Address keys, logged only when they hold an IP address and port. With proxy headers enabled,
# Uvicorn copies the client address from the X-Forwarded-For header of a trusted peer.
ASGI_ADDRESS_KEYS = frozenset({"client", "server"})
# Keys logged inside the scope's "asgi" mapping.
ASGI_VERSION_KEYS = frozenset({"version", "spec_version"})


def _redact(value: object) -> object:
    if not isinstance(value, str) or "?" not in value:
        return value
    # Uvicorn percent-encodes the path, so the first "?" starts the query.
    path, _query = value.split("?", 1)
    return f"{path}?{REDACTED_QUERY}"


def _is_ip_address(host: object) -> bool:
    # An IPv6 scope ID ("%...") can hold arbitrary text, so it is not accepted.
    if not isinstance(host, str) or "%" in host:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _is_ip_address_and_port(value: object) -> bool:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return False
    host, port = value
    return _is_ip_address(host) and type(port) is int and 0 <= port <= MAX_PORT


def _redact_client_address(value: object) -> object:
    """Keep a ``host:port`` client address only for an IP address and a valid port."""
    if isinstance(value, str):
        host, _, port = value.rpartition(":")
        if _is_ip_address(host) and port.isascii() and port.isdigit() and int(port) <= MAX_PORT:
            return value
    return REDACTED_QUERY


def _redact_asgi_prefix(prefix: object) -> object:
    """Keep Uvicorn's ``host:port - ASGI`` prefix only when the host is an IP address."""
    if prefix == ASGI_PREFIX:
        return prefix
    if isinstance(prefix, str) and prefix.endswith(ASGI_CLIENT_PREFIX_SUFFIX):
        address = prefix.removesuffix(ASGI_CLIENT_PREFIX_SUFFIX)
        return f"{_redact_client_address(address)}{ASGI_CLIENT_PREFIX_SUFFIX}"
    return f"{REDACTED_QUERY}{ASGI_CLIENT_PREFIX_SUFFIX}"


def _redact_asgi_value(key: str, value: object) -> object:
    if key in ASGI_SCALAR_KEYS and isinstance(value, (str, int, float, type(None))):
        return value
    if key in ASGI_ADDRESS_KEYS and (value is None or _is_ip_address_and_port(value)):
        return value
    if key == "asgi" and isinstance(value, dict):
        return {
            name: item if name in ASGI_VERSION_KEYS and isinstance(item, str) else REDACTED_QUERY
            for name, item in value.items()
        }
    return REDACTED_QUERY


def _redact_asgi_message(message: object) -> object:
    if not isinstance(message, dict):
        return REDACTED_QUERY
    return {key: _redact_asgi_value(str(key), value) for key, value in message.items()}


def _redact_asgi_record(record: logging.LogRecord) -> None:
    """Redact a TRACE record in a known format, or replace a record in any other format."""
    args = record.args
    if (
        not isinstance(record.msg, str)
        or record.msg not in ASGI_RECORD_FORMATS
        or not isinstance(args, tuple)
        or len(args) != record.msg.count("%")
        or type(args[1]) is not int
    ):
        record.msg, record.args = REDACTED_ASGI_RECORD, ()
        return
    prefix, counter, *message = args
    record.args = (
        _redact_asgi_prefix(prefix),
        counter,
        *(_redact_asgi_message(item) for item in message),
    )


def _redact_request_args(record: logging.LogRecord, args: tuple[object, ...]) -> tuple[object, ...]:
    if str(record.msg).startswith(CLIENT_ADDRESS_FORMAT_PREFIX) and args and args[0] != "":
        args = (_redact_client_address(args[0]), *args[1:])
    return tuple(_redact(arg) for arg in args)


def _is_request_record(record: logging.LogRecord) -> bool:
    return (
        record.name == UVICORN_ACCESS_LOGGER
        or WEBSOCKET_LOG_MARKER in str(record.msg)
        or (isinstance(record.msg, str) and record.msg in WEBSOCKET_REQUEST_LINE_FORMATS)
    )


class QueryRedactionFilter(logging.Filter):
    """Replace the query string of every request in Uvicorn's request logs.

    Query strings can carry OIDC authorization codes and ``state``, other
    credentials, and customer data, so they are never logged. The method,
    path, protocol, and status stay visible. Uvicorn passes the request path
    with its query string as a log record argument, so the arguments of HTTP
    access records, WebSocket handshake records, and DEBUG WebSocket request
    lines are rewritten before any handler formats them. The client address of
    access and handshake records is kept only when it is an IP address, since
    with proxy headers it comes from a trusted peer's ``X-Forwarded-For``.

    DEBUG WebSocket header lines are dropped, because headers carry session
    cookies and credentials.

    TRACE ASGI scope and message records keep only an allowlist of scalar
    values, such as the message type, method, path, and status, the ASGI
    version, and client and server addresses that are IP addresses. Every
    other value is replaced, so query strings, headers, bodies, other ASGI
    content, and non-IP client values from forwarded headers are never
    logged. TRACE records in an unknown format are replaced entirely. Other
    records are left unchanged.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact request and ASGI records and drop WebSocket header lines.

        Args:
            record: A record from Uvicorn's access, error, or ASGI logger.

        Returns:
            ``False`` for a WebSocket header line, so it is not logged;
            otherwise ``True``.
        """
        if isinstance(record.msg, str) and record.msg in WEBSOCKET_HEADER_LINE_FORMATS:
            return False
        if record.name == UVICORN_ASGI_LOGGER:
            _redact_asgi_record(record)
        elif _is_request_record(record) and isinstance(record.args, tuple):
            record.args = _redact_request_args(record, record.args)
        return True


def install_access_log_redaction() -> None:
    """Add the redaction filter to Uvicorn's access, error, and ASGI loggers, once.

    Call this before the server starts. Filters on a logger survive Uvicorn's
    logging configuration, which replaces the logger's handlers but not its
    filters.
    """
    for name in (UVICORN_ACCESS_LOGGER, UVICORN_ERROR_LOGGER, UVICORN_ASGI_LOGGER):
        uvicorn_logger = logging.getLogger(name)
        if not any(isinstance(f, QueryRedactionFilter) for f in uvicorn_logger.filters):
            uvicorn_logger.addFilter(QueryRedactionFilter())
