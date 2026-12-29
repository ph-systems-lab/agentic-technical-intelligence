"""MCP server process entry point.

Serves the MCP Streamable HTTP transport at ``http://<host>:<port>/mcp``.
"""

import logging
import os
import signal
from types import FrameType
from typing import NoReturn

from mcp.server.transport_security import TransportSecuritySettings

from agentic_technical_intelligence.access_log import install_access_log_redaction
from agentic_technical_intelligence.database import get_database_url
from agentic_technical_intelligence.logging_config import configure_logging
from agentic_technical_intelligence.telemetry import configure_tracing

logger = logging.getLogger(__name__)

HOST_ENV_VAR = "MCP_SERVER_HOST"
PORT_ENV_VAR = "MCP_SERVER_PORT"
ALLOWED_HOSTS_ENV_VAR = "MCP_SERVER_ALLOWED_HOSTS"
# Local development defaults: loopback only, next to the API's default port 8000.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001

# The service.name of the MCP server's traces.
SERVICE_NAME = "ati-mcp-server"

# Host and Origin header values accepted from loopback clients, on any port.
LOOPBACK_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
LOOPBACK_ORIGINS = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]


def get_port() -> int:
    """Return the port configured in ``MCP_SERVER_PORT``, or the default.

    Returns:
        The TCP port to listen on.

    Raises:
        ValueError: If ``MCP_SERVER_PORT`` is not an integer from 1 to 65535.
    """
    raw = os.environ.get(PORT_ENV_VAR)
    if not raw:
        return DEFAULT_PORT
    if not raw.isdigit() or not 1 <= int(raw) <= 65535:
        raise ValueError(f"{PORT_ENV_VAR} must be an integer from 1 to 65535, got {raw!r}.")
    return int(raw)


def get_extra_allowed_hosts() -> list[str]:
    """Return the ``Host`` header values configured in ``MCP_SERVER_ALLOWED_HOSTS``.

    Values are comma-separated ``host:port`` pairs, or ``host:*`` for any port,
    such as ``mcp-server:8001``. They name the hosts clients use to reach the
    MCP server other than loopback, for example a Docker Compose service name.
    The server accepts requests for them, and the worker trusts them for plain
    HTTP.

    Returns:
        The configured values, without surrounding whitespace or empty entries.
    """
    extra_hosts = os.environ.get(ALLOWED_HOSTS_ENV_VAR, "")
    return [host.strip() for host in extra_hosts.split(",") if host.strip()]


def get_transport_security() -> TransportSecuritySettings:
    """Return Host and Origin header validation settings for the HTTP transport.

    Validation protects against DNS rebinding and is always enabled, whatever
    address the server binds to. The SDK enables it by default only for
    loopback addresses. Loopback hosts and origins are always allowed;
    ``MCP_SERVER_ALLOWED_HOSTS`` adds comma-separated ``Host`` header values,
    such as ``mcp-server:8001``, for clients that reach the server by another
    name, for example over a Docker network. Requests without an ``Origin``
    header, as sent by server-side clients, are allowed by the SDK.

    Returns:
        The transport security settings.
    """
    allowed_hosts = LOOPBACK_HOSTS + get_extra_allowed_hosts()
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=list(LOOPBACK_ORIGINS),
    )


def _exit_cleanly(_signum: int, _frame: FrameType | None) -> NoReturn:
    raise SystemExit(0)


def install_shutdown_handlers() -> None:
    """Make SIGINT and SIGTERM end the process with exit code ``0``.

    While serving, uvicorn handles these signals with a graceful shutdown and then
    re-raises them with the previously installed handlers; without these handlers
    the process would be killed by the re-raised signal. Before serving starts,
    these handlers stop startup directly.
    """
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, _exit_cleanly)


def main() -> int:
    """Start the MCP server and return its exit code.

    The server stops cleanly on SIGINT or SIGTERM.

    Returns:
        ``0`` after a clean shutdown, or ``1`` if the configuration is invalid,
        including a missing ``DATABASE_URL`` or an invalid ``OTEL_CAPTURE_CONTENT``,
        or the server cannot start, for example because the port is in use.
    """
    configure_logging()
    install_access_log_redaction()
    # Imported after logging is configured: creating the MCP SDK server configures root
    # logging in its own format, unless the root logger already has a handler.
    from agentic_technical_intelligence.mcp_server.server import server

    try:
        port = get_port()
        # Customer data tools read PostgreSQL; the connection is opened on first use.
        get_database_url()
        configure_tracing(SERVICE_NAME)
    except (ValueError, RuntimeError) as exc:
        logger.error("MCP server startup failed: %s", exc)
        return 1
    host = os.environ.get(HOST_ENV_VAR) or DEFAULT_HOST

    logger.info("MCP server starting: url=http://%s:%s/mcp", host, port)
    install_shutdown_handlers()
    try:
        server.run(
            "streamable-http",
            host=host,
            port=port,
            transport_security=get_transport_security(),
        )
    except SystemExit as exc:
        if exc.code not in (0, None):
            logger.error("MCP server failed: exit_code=%s", exc.code)
            return 1
    logger.info("MCP server stopped.")
    return 0
