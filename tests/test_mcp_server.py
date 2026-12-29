import http.client
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from typing import Any

import pytest
from mcp import Client
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import LATEST_PROTOCOL_VERSION
from starlette.testclient import TestClient
from uvicorn.logging import TRACE_LOG_LEVEL
from uvicorn.middleware.message_logger import MessageLoggerMiddleware

from agentic_technical_intelligence.access_log import UVICORN_ASGI_LOGGER
from agentic_technical_intelligence.mcp_server import main as mcp_main
from agentic_technical_intelligence.mcp_server.main import (
    DEFAULT_PORT,
    LOOPBACK_HOSTS,
    LOOPBACK_ORIGINS,
    get_port,
    get_transport_security,
)
from agentic_technical_intelligence.mcp_server.server import server

SERVER_COMMAND = [sys.executable, "-m", "agentic_technical_intelligence.mcp_server"]
SECRET = "do-not-expose-this-password"
TIMEOUT_SECONDS = 30
TEST_HOST = "127.0.0.1"
INITIALIZE_REQUEST = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": LATEST_PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    },
}
MCP_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _server_env(port: int | str) -> dict[str, str]:
    """Return a subprocess environment that ignores any inherited MCP server settings."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("MCP_SERVER_")}
    return {
        **env,
        "MCP_SERVER_HOST": TEST_HOST,
        "MCP_SERVER_PORT": str(port),
        "DATABASE_URL": f"postgresql+psycopg://ati:{SECRET}@localhost:5432/ati",
    }


def _start_server(port: int, stdout: int | None = None) -> subprocess.Popen[str]:
    process = subprocess.Popen(
        SERVER_COMMAND, env=_server_env(port), stdout=stdout, stderr=subprocess.PIPE, text=True
    )
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(f"MCP server exited during startup:\n{process.communicate()[1]}")
        try:
            socket.create_connection((TEST_HOST, port), timeout=1).close()
            return process
        except OSError:
            time.sleep(0.1)
    process.kill()
    pytest.fail("MCP server did not start listening in time.")


def _stop_server(process: subprocess.Popen[str], signum: signal.Signals) -> str:
    try:
        process.send_signal(signum)
        _, stderr = process.communicate(timeout=TIMEOUT_SECONDS)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    return stderr


@pytest.fixture
def running_server() -> Iterator[tuple[subprocess.Popen[str], int]]:
    port = _free_port()
    process = _start_server(port)
    try:
        yield process, port
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.mark.anyio
async def test_client_discovers_health_tool_as_read_only() -> None:
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    [tool] = [tool for tool in tools if tool.name == "get_health"]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.output_schema is not None


@pytest.mark.anyio
async def test_health_tool_returns_mcp_structured_result() -> None:
    async with Client(server) as client:
        result = await client.call_tool("get_health", {})

    assert result.is_error is False
    assert result.structured_content == {"status": "ok"}
    [content] = result.content
    assert content.type == "text"
    assert json.loads(content.text) == {"status": "ok"}


@pytest.mark.anyio
async def test_health_tool_exposes_no_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", f"postgresql+psycopg://ati:{SECRET}@db:5432/ati")
    monkeypatch.setenv("MCP_SERVER_HOST", "10.1.2.3")

    async with Client(server) as client:
        result = await client.call_tool("get_health", {})

    serialized = result.model_dump_json()
    for value in (SECRET, "DATABASE_URL", "postgresql", "10.1.2.3", os.getcwd()):
        assert value not in serialized


@pytest.mark.parametrize(
    ("value", "expected"), [(None, DEFAULT_PORT), ("", DEFAULT_PORT), ("9100", 9100)]
)
def test_get_port_reads_environment(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: int
) -> None:
    if value is None:
        monkeypatch.delenv("MCP_SERVER_PORT", raising=False)
    else:
        monkeypatch.setenv("MCP_SERVER_PORT", value)

    assert get_port() == expected


@pytest.mark.parametrize("value", ["abc", "0", "65536", "-1", "80.5"])
def test_get_port_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("MCP_SERVER_PORT", value)

    with pytest.raises(ValueError, match="MCP_SERVER_PORT"):
        get_port()


def test_mcp_server_does_not_import_api_or_worker_modules() -> None:
    # The MCP server reads PostgreSQL through shared capability modules, but stays a
    # separate process from the API and the worker.
    code = (
        "import sys, agentic_technical_intelligence.mcp_server.main; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'fastapi' "
        "or m.startswith(('agentic_technical_intelligence.api', "
        "'agentic_technical_intelligence.worker'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=30
    )

    assert result.stdout.strip() == "[]"


@pytest.mark.anyio
async def test_server_process_serves_tools_over_streamable_http(
    running_server: tuple[subprocess.Popen[str], int],
) -> None:
    process, port = running_server

    async with Client(f"http://{TEST_HOST}:{port}/mcp") as client:
        tools = [tool.name for tool in (await client.list_tools()).tools]
        result = await client.call_tool("get_health", {})

    assert sorted(tools) == [
        "get_api_authentication_diagnostics",
        "get_customer",
        "get_health",
        "get_import_diagnostics",
        "get_service_incidents",
    ]
    assert result.structured_content == {"status": "ok"}
    assert SECRET not in result.model_dump_json()
    assert process.poll() is None


@pytest.mark.anyio
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT], ids=lambda s: s.name)
async def test_server_process_shuts_down_cleanly_with_open_client_session(
    running_server: tuple[subprocess.Popen[str], int], signum: signal.Signals
) -> None:
    process, port = running_server

    async with Client(f"http://{TEST_HOST}:{port}/mcp") as client:
        await client.call_tool("get_health", {})
        # Signal the server while this client's session is still open.
        stderr = _stop_server(process, signum)

    assert process.returncode == 0
    assert "Finished server process" in stderr
    assert "MCP server stopped." in stderr
    assert SECRET not in stderr


def test_server_process_exits_nonzero_when_port_is_in_use(
    running_server: tuple[subprocess.Popen[str], int],
) -> None:
    _, port = running_server

    # Same explicit host as the running server, so the two really conflict.
    result = subprocess.run(
        SERVER_COMMAND,
        env=_server_env(port),
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
    )

    assert result.returncode == 1
    assert "MCP server failed" in result.stderr


def test_server_process_exits_nonzero_for_invalid_port() -> None:
    result = subprocess.run(
        SERVER_COMMAND,
        env=_server_env("not-a-port"),
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
    )

    assert result.returncode == 1
    assert "MCP server startup failed: MCP_SERVER_PORT must be an integer" in result.stderr


def test_server_process_exits_nonzero_without_database_url() -> None:
    env = {key: value for key, value in _server_env(_free_port()).items() if key != "DATABASE_URL"}

    result = subprocess.run(
        SERVER_COMMAND, env=env, capture_output=True, text=True, timeout=TIMEOUT_SECONDS
    )

    assert result.returncode == 1
    assert "MCP server startup failed: The DATABASE_URL environment variable is not set." in (
        result.stderr
    )


def test_transport_security_allows_loopback_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCP_SERVER_ALLOWED_HOSTS", raising=False)

    settings = get_transport_security()

    assert settings.enable_dns_rebinding_protection is True
    assert settings.allowed_hosts == LOOPBACK_HOSTS
    assert settings.allowed_origins == LOOPBACK_ORIGINS


def test_transport_security_adds_configured_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_SERVER_ALLOWED_HOSTS", " mcp-server:8001, mcp:* ,,")

    settings = get_transport_security()

    assert settings.enable_dns_rebinding_protection is True
    assert settings.allowed_hosts == [*LOOPBACK_HOSTS, "mcp-server:8001", "mcp:*"]
    assert settings.allowed_origins == LOOPBACK_ORIGINS


@pytest.mark.parametrize("bind_host", ["127.0.0.1", "0.0.0.0", "mcp-server"])
def test_main_enables_header_validation_for_any_bind_address(
    monkeypatch: pytest.MonkeyPatch, bind_host: str
) -> None:
    run_calls: list[dict[str, Any]] = []
    monkeypatch.setenv("DATABASE_URL", f"postgresql+psycopg://ati:{SECRET}@db:5432/ati")
    monkeypatch.setenv("MCP_SERVER_HOST", bind_host)
    monkeypatch.delenv("MCP_SERVER_PORT", raising=False)
    # Keep pytest's own signal handlers and logging, and record the run instead of binding a port.
    monkeypatch.setattr(mcp_main, "install_shutdown_handlers", lambda: None)
    monkeypatch.setattr(mcp_main, "configure_logging", lambda: None)
    monkeypatch.setattr(server, "run", lambda transport, **kwargs: run_calls.append(kwargs))

    assert mcp_main.main() == 0

    [kwargs] = run_calls
    assert kwargs["host"] == bind_host
    settings = kwargs["transport_security"]
    assert isinstance(settings, TransportSecuritySettings)
    assert settings.enable_dns_rebinding_protection is True
    assert settings.allowed_hosts[: len(LOOPBACK_HOSTS)] == LOOPBACK_HOSTS


def _post_initialize(host_header: str, origin: str | None = None) -> int:
    """POST an MCP initialize request to an app bound to all interfaces, as in Docker."""
    app = server.streamable_http_app(host="0.0.0.0", transport_security=get_transport_security())
    headers = {**MCP_HEADERS, "Host": host_header}
    if origin is not None:
        headers["Origin"] = origin
    with TestClient(app, base_url="http://127.0.0.1:8001") as client:
        return client.post("/mcp", json=INITIALIZE_REQUEST, headers=headers).status_code


@pytest.mark.parametrize(
    ("host_header", "origin", "expected_status"),
    [
        ("127.0.0.1:8001", None, 200),
        ("localhost:8001", "http://localhost:3000", 200),
        ("evil.example:8001", None, 421),
        ("127.0.0.1:8001", "http://evil.example", 403),
        ("mcp-server:8001", None, 421),
    ],
    ids=[
        "loopback-host",
        "loopback-origin",
        "forged-host",
        "foreign-origin",
        "unconfigured-docker-host",
    ],
)
def test_all_interfaces_binding_still_validates_host_and_origin(
    monkeypatch: pytest.MonkeyPatch, host_header: str, origin: str | None, expected_status: int
) -> None:
    monkeypatch.delenv("MCP_SERVER_ALLOWED_HOSTS", raising=False)

    assert _post_initialize(host_header, origin) == expected_status


def test_configured_docker_host_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_SERVER_ALLOWED_HOSTS", "mcp-server:8001")

    assert _post_initialize("mcp-server:8001") == 200
    assert _post_initialize("mcp-server:9999") == 421
    assert _post_initialize("mcp-server:8001", "http://mcp-server:8001") == 403


def test_server_process_rejects_forged_host_header(
    running_server: tuple[subprocess.Popen[str], int],
) -> None:
    _, port = running_server
    connection = http.client.HTTPConnection(TEST_HOST, port, timeout=TIMEOUT_SECONDS)
    try:
        connection.request(
            "POST",
            "/mcp",
            body=json.dumps(INITIALIZE_REQUEST),
            headers={**MCP_HEADERS, "Host": "evil.example"},
        )
        status = connection.getresponse().status
    finally:
        connection.close()

    assert status == 421


@pytest.mark.anyio
async def test_server_process_uses_shared_log_format_without_library_info(
    running_server: tuple[subprocess.Popen[str], int],
) -> None:
    process, port = running_server

    async with Client(f"http://{TEST_HOST}:{port}/mcp") as client:
        await client.call_tool("get_health", {})
        await client.call_tool("no_such_tool", {})
    stderr = _stop_server(process, signal.SIGTERM)

    app_logger = "agentic_technical_intelligence.mcp_server.main"
    assert stderr.count(f"INFO [{app_logger}] MCP server starting: url=") == 1
    assert stderr.count(f"INFO [{app_logger}] MCP server stopped.") == 1
    # The MCP SDK's INFO messages are not logged, in its format or ours.
    assert "StreamableHTTP session manager" not in stderr
    assert "no_such_tool" not in stderr
    # Uvicorn's own logs are unchanged.
    assert stderr.count("Finished server process") == 1


def test_server_process_redacts_query_strings_from_access_logs() -> None:
    port = _free_port()
    # Uvicorn writes access logs to stdout and other logs to stderr.
    process = _start_server(port, stdout=subprocess.PIPE)
    query_secret = "secret-mcp-query-value"
    connection = http.client.HTTPConnection(TEST_HOST, port, timeout=TIMEOUT_SECONDS)
    try:
        connection.request(
            "POST",
            f"/mcp?code={query_secret};Token=%zz{query_secret}&code={query_secret}",
            body=json.dumps(INITIALIZE_REQUEST),
            headers={
                **MCP_HEADERS,
                "Cookie": f"session={query_secret}",
                "Authorization": f"Bearer {query_secret}",
            },
        )
        status = connection.getresponse().status
    finally:
        connection.close()
        process.send_signal(signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=TIMEOUT_SECONDS)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    output = stdout + stderr

    assert status == 200
    # Method, path, protocol, and status stay visible, once; application logs are not duplicated.
    assert output.count('"POST /mcp?[redacted] HTTP/1.1" 200') == 1
    assert (
        output.count("INFO [agentic_technical_intelligence.mcp_server.main] MCP server starting")
        == 1
    )
    assert query_secret not in output


def test_main_redacts_asgi_trace_records(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"postgresql+psycopg://ati:{SECRET}@db:5432/ati")
    monkeypatch.delenv("MCP_SERVER_PORT", raising=False)
    monkeypatch.setattr(mcp_main, "install_shutdown_handlers", lambda: None)
    monkeypatch.setattr(mcp_main, "configure_logging", lambda: None)
    monkeypatch.setattr(server, "run", lambda transport, **kwargs: None)
    # Start without the filter, so this test shows that main() installs it.
    monkeypatch.setattr(logging.getLogger(UVICORN_ASGI_LOGGER), "filters", [])
    assert mcp_main.main() == 0
    caplog.set_level(TRACE_LOG_LEVEL, logger=UVICORN_ASGI_LOGGER)
    query_secret = "secret-mcp-query-value"
    # Uvicorn wraps the app this way when it runs at TRACE. Uvicorn and Starlette type the
    # same ASGI interface with different aliases.
    mcp_app = server.streamable_http_app(transport_security=get_transport_security())
    app = MessageLoggerMiddleware(mcp_app)  # pyrefly: ignore[bad-argument-type]

    with TestClient(app, base_url="http://127.0.0.1:8001") as client:  # pyrefly: ignore[bad-argument-type]
        response = client.post(
            f"/mcp?code={query_secret}",
            json={**INITIALIZE_REQUEST, "params": {**INITIALIZE_REQUEST["params"], "x": SECRET}},
            headers={
                **MCP_HEADERS,
                "Cookie": f"session={query_secret}",
                "Authorization": f"Bearer {query_secret}",
            },
        )

    assert response.status_code == 200
    session_id = response.headers["mcp-session-id"]
    output = "\n".join(record.getMessage() for record in caplog.records)
    # The scope, request, and response are logged without their sensitive values.
    assert "Started scope={'type': 'http'" in output
    assert "'path': '/mcp'" in output
    assert "'query_string': '[redacted]'" in output
    assert "'type': 'http.request', 'body': '[redacted]'" in output
    assert "'type': 'http.response.start', 'status': 200, 'headers': '[redacted]'" in output
    for secret in (query_secret, SECRET, session_id):
        assert secret not in output
