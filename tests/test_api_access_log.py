import http.client
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from urllib.parse import urlencode, urlsplit

import pytest

from agentic_technical_intelligence.access_log import (
    UVICORN_ACCESS_LOGGER,
    UVICORN_ASGI_LOGGER,
    UVICORN_ERROR_LOGGER,
    QueryRedactionFilter,
    install_access_log_redaction,
)

HOST = "127.0.0.1"
TIMEOUT_SECONDS = 30
CODE = "secret-authorization-code-value"
STATE = "secret-state-value"
ERROR_DESCRIPTION = "secret-error-description-value"
SESSION_STATE = "secret-session-state-value"
EXTRA = "secret-extra-parameter-value"
SECRETS = (CODE, STATE, ERROR_DESCRIPTION, SESSION_STATE, EXTRA)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def _server_env() -> dict[str, str]:
    # Rejected callbacks never connect to the database or the provider; these only satisfy
    # configuration lookups.
    return {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "DATABASE_URL": "postgresql+psycopg://ati:unused@127.0.0.1:1/ati",
        "OIDC_ISSUER": "https://idp.example.test",
        "OIDC_CLIENT_ID": "ati-api",
        "OIDC_CLIENT_SECRET": "unused-client-secret",
        "OIDC_REDIRECT_URI": "https://ati.example.test/auth/callback",
    }


@pytest.fixture
def start_uvicorn() -> Iterator[Callable[..., tuple[subprocess.Popen[str], int]]]:
    """Start the API with Uvicorn and its default logging configuration."""
    processes: list[subprocess.Popen[str]] = []

    def start(*extra_args: str) -> tuple[subprocess.Popen[str], int]:
        port = _free_port()
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            "agentic_technical_intelligence.api.main:app",
            "--host",
            HOST,
            "--port",
            str(port),
            *extra_args,
        ]
        process = subprocess.Popen(
            command,
            env=_server_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        processes.append(process)
        _wait_until_listening(process, port)
        return process, port

    try:
        yield start
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def _wait_until_listening(process: subprocess.Popen[str], port: int) -> None:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(f"Uvicorn exited during startup:\n{process.communicate()}")
        try:
            socket.create_connection((HOST, port), timeout=1).close()
            return
        except OSError:
            time.sleep(0.1)
    pytest.fail("Uvicorn did not start listening in time.")


WEBSOCKET_UPGRADE_HEADERS = {
    "Upgrade": "websocket",
    "Connection": "Upgrade",
    "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
    "Sec-WebSocket-Version": "13",
}


def _get(port: int, path: str, headers: dict[str, str] | None = None) -> tuple[int, str | None]:
    """Send a GET request and return the status and ``Location`` header, without redirects."""
    connection = http.client.HTTPConnection(HOST, port, timeout=TIMEOUT_SECONDS)
    try:
        connection.request("GET", path, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.getheader("Location")
    finally:
        connection.close()


def _stop(process: subprocess.Popen[str]) -> str:
    process.send_signal(signal.SIGINT)
    stdout, stderr = process.communicate(timeout=TIMEOUT_SECONDS)
    return stdout + stderr


@pytest.mark.parametrize("root_path", ["", "/api"], ids=["no-root-path", "root-path"])
def test_uvicorn_access_log_redacts_oidc_callback_query(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]], root_path: str
) -> None:
    process, port = start_uvicorn(*(["--root-path", root_path] if root_path else []))
    callback_queries = [
        urlencode({"code": CODE, "state": STATE}),
        urlencode({"error": "access_denied", "error_description": ERROR_DESCRIPTION}),
        urlencode({"state": STATE, "code": CODE, "session_state": SESSION_STATE, "x": EXTRA}),
    ]

    slash_responses = [_get(port, f"/auth/callback/?{query}") for query in callback_queries]
    # Follow each redirect the way a reverse proxy that strips the root path would.
    canonical_statuses = [
        _get(port, urlsplit(location or "").path.removeprefix(root_path) + "?" + query)[0]
        for (_, location), query in zip(slash_responses, callback_queries, strict=True)
    ]
    health_status, _ = _get(port, "/health?probe=visible")
    output = _stop(process)

    # The trailing-slash request is redirected to the callback with its query intact.
    for (status, location), query in zip(slash_responses, callback_queries, strict=True):
        assert status == 307
        assert location == f"http://{HOST}:{port}{root_path}/auth/callback?{query}"
    assert canonical_statuses == [401, 401, 401]
    assert health_status == 200
    assert output.count(f'"GET {root_path}/auth/callback/?[redacted] HTTP/1.1" 307') == 3
    assert output.count(f'"GET {root_path}/auth/callback?[redacted] HTTP/1.1" 401') == 3
    assert f'"GET {root_path}/health?[redacted] HTTP/1.1" 200' in output
    for secret in SECRETS:
        assert secret not in output


# Each request's raw query and the path and status its access-log line must keep.
HTTP_QUERIES = [
    pytest.param("/health", f"probe={EXTRA}&unknown={CODE}", 200, id="unknown-parameters"),
    pytest.param("/health", f"code={CODE};state={STATE};probe=1", 200, id="semicolons"),
    pytest.param("/health", f"code={CODE}&code={STATE}&%63ode={EXTRA}", 200, id="repeated-encoded"),
    pytest.param(
        "/health", f"CODE={CODE}&State={STATE}&Access_Token={EXTRA}", 200, id="mixed-case"
    ),
    pytest.param("/health", f"token={CODE}%zz&state=%{STATE}%", 200, id="malformed-escapes"),
    pytest.param("/customers", f"q={EXTRA}&limit=5", 401, id="customer-search"),
    pytest.param(
        "/investigations", f"customer_reference={EXTRA}&status=queued", 401, id="customer-reference"
    ),
    pytest.param("/no-such-path", f"x={EXTRA}", 404, id="unknown-path"),
]


@pytest.mark.parametrize(("path", "query", "status"), HTTP_QUERIES)
def test_uvicorn_access_log_redacts_every_query(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]],
    path: str,
    query: str,
    status: int,
) -> None:
    process, port = start_uvicorn()

    response_status, _ = _get(port, f"{path}?{query}")
    output = _stop(process)

    assert response_status == status
    # Method, path, protocol, and status stay visible, once.
    assert output.count(f'"GET {path}?[redacted] HTTP/1.1" {status}') == 1
    for secret in SECRETS:
        assert secret not in output


def test_uvicorn_logs_requests_without_a_query_unchanged(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]],
) -> None:
    process, port = start_uvicorn()

    status, _ = _get(port, "/health")
    output = _stop(process)

    assert status == 200
    assert output.count('"GET /health HTTP/1.1" 200') == 1
    assert "[redacted]" not in output


LOG_LEVELS = ["info", "debug"]


@pytest.mark.parametrize("log_level", LOG_LEVELS)
@pytest.mark.parametrize("path", ["/ws", "/auth/callback"])
def test_uvicorn_redacts_query_of_rejected_websocket_upgrade(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]], path: str, log_level: str
) -> None:
    process, port = start_uvicorn("--log-level", log_level)

    status, _ = _get(
        port, f"{path}?{urlencode({'code': CODE, 'token': EXTRA})}", WEBSOCKET_UPGRADE_HEADERS
    )
    output = _stop(process)

    # The API serves no WebSocket routes, so Uvicorn rejects the handshake.
    assert status == 403
    assert output.count(f'"WebSocket {path}?[redacted]" 403') == 1
    if log_level == "debug":
        # The websockets library's request and response lines remain; its header lines do not.
        assert output.count(f"< GET {path}?[redacted] HTTP/1.1") == 1
        assert output.count("> HTTP/1.1 403 Forbidden") == 1
        assert "sec-websocket-version" not in output.lower()
    for secret in SECRETS:
        assert secret not in output


@pytest.mark.parametrize("log_level", LOG_LEVELS)
def test_uvicorn_never_logs_cookie_or_authorization_header_values(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]], log_level: str
) -> None:
    process, port = start_uvicorn("--log-level", log_level)
    cookie = "ati_session=secret-session-cookie-value"
    authorization = "Bearer secret-authorization-header-value"
    credentials = {"Cookie": cookie, "Authorization": authorization}

    websocket_status, _ = _get(port, "/ws", {**WEBSOCKET_UPGRADE_HEADERS, **credentials})
    http_status, _ = _get(port, "/health", credentials)
    output = _stop(process)

    assert (websocket_status, http_status) == (403, 200)
    # Handshake outcomes and access logs remain.
    assert output.count('"WebSocket /ws" 403') == 1
    assert output.count('"GET /health HTTP/1.1" 200') == 1
    assert output.count("INFO [agentic_technical_intelligence.api.main] API started.") == 1
    if log_level == "debug":
        assert output.count("< GET /ws HTTP/1.1") == 1
    assert "secret-session-cookie-value" not in output
    assert "secret-authorization-header-value" not in output


@pytest.mark.parametrize("log_level", LOG_LEVELS)
def test_uvicorn_logs_websocket_upgrade_without_a_query_unchanged(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]], log_level: str
) -> None:
    process, port = start_uvicorn("--log-level", log_level)

    status, _ = _get(port, "/ws", WEBSOCKET_UPGRADE_HEADERS)
    output = _stop(process)

    assert status == 403
    assert output.count('"WebSocket /ws" 403') == 1
    if log_level == "debug":
        assert output.count("< GET /ws HTTP/1.1") == 1
    assert "[redacted]" not in output


def _record(logger_name: str, msg: str, args: tuple[object, ...]) -> logging.LogRecord:
    return logging.LogRecord(logger_name, logging.INFO, __file__, 1, msg, args, None)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/auth/callback?code=c&state=s", "/auth/callback?[redacted]"),
        ("/api/health?probe=1;x=%zz", "/api/health?[redacted]"),
        ("/health%3Fpath?q=1?2", "/health%3Fpath?[redacted]"),
        ("/health", "/health"),
    ],
    ids=["callback", "any-path", "encoded-question-mark-in-path", "no-query"],
)
def test_filter_redacts_access_record_query(path: str, expected: str) -> None:
    record = _record(
        UVICORN_ACCESS_LOGGER,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", path, "1.1", 401),
    )

    assert QueryRedactionFilter().filter(record) is True
    assert record.getMessage() == f'127.0.0.1:5000 - "GET {expected} HTTP/1.1" 401'


def test_filter_redacts_websocket_records_and_leaves_other_error_records() -> None:
    websocket = _record(
        UVICORN_ERROR_LOGGER, '%s - "WebSocket %s" 403', ("127.0.0.1:5000", "/ws?t=1")
    )
    other = _record(UVICORN_ERROR_LOGGER, "Unexpected value: %s", ("why?",))

    assert QueryRedactionFilter().filter(websocket) is True
    assert QueryRedactionFilter().filter(other) is True
    assert websocket.getMessage() == '127.0.0.1:5000 - "WebSocket /ws?[redacted]" 403'
    assert other.getMessage() == "Unexpected value: why?"


@pytest.mark.parametrize(
    ("msg", "args", "expected"),
    [
        ("< %s %s %s", ("GET", "/ws?t=1", "HTTP/1.1"), "< GET /ws?[redacted] HTTP/1.1"),
        ("< GET %s HTTP/1.1", ("/ws?t=1",), "< GET /ws?[redacted] HTTP/1.1"),
        ("< %s %s %s", ("GET", "/ws", "HTTP/1.1"), "< GET /ws HTTP/1.1"),
        ("> HTTP/1.1 %d %s", (403, "Forbidden?"), "> HTTP/1.1 403 Forbidden?"),
        ("Selected value: %s", ("why?",), "Selected value: why?"),
    ],
    ids=["request-line", "legacy-request-line", "no-query", "response-line", "unrelated"],
)
def test_filter_redacts_only_debug_websocket_request_lines(
    msg: str, args: tuple[object, ...], expected: str
) -> None:
    record = logging.LogRecord(UVICORN_ERROR_LOGGER, logging.DEBUG, __file__, 1, msg, args, None)

    assert QueryRedactionFilter().filter(record) is True
    assert record.getMessage() == expected


@pytest.mark.parametrize("msg", ["< %s: %s", "> %s: %s"], ids=["request-header", "response-header"])
def test_filter_drops_debug_websocket_header_lines(msg: str) -> None:
    record = logging.LogRecord(
        UVICORN_ERROR_LOGGER, logging.DEBUG, __file__, 1, msg, ("cookie", "s=secret"), None
    )

    assert QueryRedactionFilter().filter(record) is False


def test_redaction_is_installed_once_on_access_error_and_asgi_loggers() -> None:
    install_access_log_redaction()
    install_access_log_redaction()

    for name in (UVICORN_ACCESS_LOGGER, UVICORN_ERROR_LOGGER, UVICORN_ASGI_LOGGER):
        filters = logging.getLogger(name).filters
        assert sum(isinstance(f, QueryRedactionFilter) for f in filters) == 1


def _asgi_record(msg: str, message: object) -> logging.LogRecord:
    return logging.LogRecord(
        UVICORN_ASGI_LOGGER, 5, __file__, 1, msg, ("127.0.0.1:5000 - ASGI", 1, message), None
    )


def test_filter_keeps_only_allowlisted_asgi_scope_values() -> None:
    # A scope as Uvicorn's message logger passes it, with headers already replaced.
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0", "spec_version": "2.4", "extra": EXTRA},
        "http_version": "1.1",
        "scheme": "ws",
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 5000),
        "root_path": "/api",
        "path": "/api/ws",
        "raw_path": b"/api/ws",
        "query_string": f"code={CODE}&state={STATE}".encode(),
        "headers": "<...>",
        "subprotocols": [f"bearer.{EXTRA}"],
        "state": {"session": SESSION_STATE},
        "extensions": {"websocket.http.response": {}},
    }
    record = _asgi_record("%s [%d] Started scope=%s", scope)

    assert QueryRedactionFilter().filter(record) is True
    message = record.getMessage()
    assert message.startswith("127.0.0.1:5000 - ASGI [1] Started scope={'type': 'websocket', ")
    for kept in [
        "'asgi': {'version': '3.0', 'spec_version': '2.4', 'extra': '[redacted]'}",
        "'scheme': 'ws'",
        "'server': ('127.0.0.1', 8000)",
        "'client': ('127.0.0.1', 5000)",
        "'path': '/api/ws'",
    ]:
        assert kept in message
    for key in ["raw_path", "query_string", "headers", "subprotocols", "state", "extensions"]:
        assert f"'{key}': '[redacted]'" in message
    for secret in SECRETS:
        assert secret not in message


@pytest.mark.parametrize(
    "message",
    [
        {"type": "http.request", "body": f"code={CODE}".encode(), "more_body": False},
        {"type": "http.response.start", "status": 302, "headers": [(b"location", CODE.encode())]},
        {"type": "websocket.accept", "subprotocol": EXTRA, "headers": []},
        {"type": "websocket.receive", "text": EXTRA},
        {"type": "websocket.close", "code": 1008, "reason": EXTRA},
        {"type": "lifespan.startup.failed", "message": EXTRA},
    ],
    ids=["request-body", "response-headers", "accept", "receive", "close", "lifespan-failure"],
)
def test_filter_redacts_asgi_message_content(message: dict[str, object]) -> None:
    record = _asgi_record("%s [%d] Send %s", message)

    assert QueryRedactionFilter().filter(record) is True
    logged = record.getMessage()
    assert f"'type': '{message['type']}'" in logged
    assert "[redacted]" in logged
    for secret in SECRETS:
        assert secret not in logged


def test_filter_leaves_asgi_records_without_messages_unchanged() -> None:
    record = logging.LogRecord(
        UVICORN_ASGI_LOGGER, 5, __file__, 1, "%s [%d] Completed", ("ASGI", 3), None
    )

    assert QueryRedactionFilter().filter(record) is True
    assert record.getMessage() == "ASGI [3] Completed"


FORWARDED = "secret-forwarded-header-value"
# A valid IP address with a port number out of range, as a trusted proxy can forward it.
OUT_OF_RANGE_PORT = "1234567890123456"
FORWARDED_PORT = f"[2001:db8::1]:{OUT_OF_RANGE_PORT}"


@pytest.mark.parametrize(
    ("prefix", "client", "expected_prefix", "expected_client"),
    [
        ("ASGI", None, "ASGI", "None"),
        ("203.0.113.7:0 - ASGI", ("203.0.113.7", 0), "203.0.113.7:0 - ASGI", "('203.0.113.7', 0)"),
        ("::1:5000 - ASGI", ("::1", 5000), "::1:5000 - ASGI", "('::1', 5000)"),
        (f"{FORWARDED}:0 - ASGI", (FORWARDED, 0), "[redacted] - ASGI", "'[redacted]'"),
        (
            f"fe80::1%{FORWARDED}:0 - ASGI",
            (f"fe80::1%{FORWARDED}", 0),
            "[redacted] - ASGI",
            "'[redacted]'",
        ),
        (f"{FORWARDED} - ASGI:1", ("127.0.0.1", "1"), "[redacted] - ASGI", "'[redacted]'"),
        ("::1:65535 - ASGI", ("::1", 65535), "::1:65535 - ASGI", "('::1', 65535)"),
        ("::1:65536 - ASGI", ("::1", 65536), "[redacted] - ASGI", "'[redacted]'"),
        ("::1:-1 - ASGI", ("::1", -1), "[redacted] - ASGI", "'[redacted]'"),
        ("::1:\u0663 - ASGI", ("::1", 3), "[redacted] - ASGI", "('::1', 3)"),
    ],
    ids=[
        "no-client",
        "ipv4",
        "ipv6",
        "forwarded-text",
        "ipv6-scope-id",
        "malformed",
        "max-port",
        "port-out-of-range",
        "negative-port",
        "non-ascii-port-digit",
    ],
)
def test_filter_keeps_only_ip_client_addresses(
    prefix: str, client: object, expected_prefix: str, expected_client: str
) -> None:
    record = logging.LogRecord(
        UVICORN_ASGI_LOGGER,
        5,
        __file__,
        1,
        "%s [%d] Started scope=%s",
        (prefix, 1, {"type": "http", "client": client}),
        None,
    )

    assert QueryRedactionFilter().filter(record) is True
    message = record.getMessage()
    assert message.startswith(f"{expected_prefix} [1] Started scope=")
    assert f"'client': {expected_client}" in message
    assert FORWARDED not in message


@pytest.mark.parametrize(
    ("msg", "args"),
    [
        ("%s [%d] Received %s", ("ASGI", 1, {"type": "http.request"})),
        ("%s", (f"ASGI [1] Started scope={{'query_string': '{CODE}'}}",)),
        ("%s [%d] Send %s", ("ASGI", 1)),
        ("%s [%d] Send %s", ("ASGI", "1", {"type": "http.request"})),
        ("ASGI scope %(query)s", {"query": CODE}),
        ({"query_string": CODE}, None),
    ],
    ids=[
        "unknown-format",
        "preformatted",
        "missing-argument",
        "non-integer-counter",
        "mapping",
        "message-object",
    ],
)
def test_filter_replaces_asgi_records_in_unknown_formats(
    msg: object, args: tuple[object, ...] | dict[str, object] | None
) -> None:
    record = logging.LogRecord(UVICORN_ASGI_LOGGER, 5, __file__, 1, msg, None, None)
    record.args = args  # Set directly, so a mapping is kept as LogRecord would keep it.

    assert QueryRedactionFilter().filter(record) is True
    assert record.getMessage() == "ASGI record [redacted]"


def test_filter_passes_unhashable_messages_on_other_loggers() -> None:
    message = {"type": "custom"}
    record = logging.LogRecord(UVICORN_ERROR_LOGGER, logging.INFO, __file__, 1, message, None, None)

    assert QueryRedactionFilter().filter(record) is True
    assert record.getMessage() == str(message)


def test_filter_redacts_asgi_messages_that_are_not_mappings() -> None:
    record = _asgi_record("%s [%d] Receive %s", f"code={CODE}")

    assert QueryRedactionFilter().filter(record) is True
    assert record.getMessage() == "127.0.0.1:5000 - ASGI [1] Receive [redacted]"


def test_uvicorn_trace_logs_redact_asgi_scopes_and_messages(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]],
) -> None:
    process, port = start_uvicorn("--log-level", "trace")
    credentials = {
        "Cookie": "ati_session=secret-session-cookie-value",
        "Authorization": "Bearer secret-authorization-header-value",
    }
    query = urlencode({"code": CODE, "state": STATE})

    callback_status, _ = _get(port, f"/auth/callback?{query}", credentials)
    websocket_status, _ = _get(
        port,
        f"/ws?{query}",
        {**WEBSOCKET_UPGRADE_HEADERS, **credentials, "Sec-WebSocket-Protocol": f"bearer.{EXTRA}"},
    )
    output = _stop(process)

    assert (callback_status, websocket_status) == (401, 403)
    # ASGI TRACE records are logged, with their type, path, and status but no sensitive values.
    assert output.count("Started scope={'type': 'http'") == 1
    assert output.count("Started scope={'type': 'websocket'") == 1
    assert "'path': '/auth/callback'" in output
    assert "'type': 'http.response.start', 'status': 401" in output
    assert output.count("'query_string': '[redacted]'") == 2
    assert "'subprotocols': '[redacted]'" in output
    # Access and WebSocket handshake logs stay redacted.
    assert output.count('"GET /auth/callback?[redacted] HTTP/1.1" 401') == 1
    assert output.count('"WebSocket /ws?[redacted]" 403') == 1
    for secret in [*SECRETS, "secret-session-cookie-value", "secret-authorization-header-value"]:
        assert secret not in output


def test_uvicorn_trace_logs_redact_forwarded_client_values_from_trusted_proxy(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]],
) -> None:
    # The test client is the trusted proxy, so Uvicorn takes the client from X-Forwarded-For.
    process, port = start_uvicorn(
        "--log-level", "trace", "--proxy-headers", "--forwarded-allow-ips", HOST
    )

    statuses = [
        _get(port, "/health", {"X-Forwarded-For": forwarded})[0]
        for forwarded in [FORWARDED, FORWARDED_PORT, "203.0.113.7", "[2001:db8::1]:65535"]
    ]
    output = _stop(process)

    assert statuses == [200, 200, 200, 200]
    # A forwarded IP address and valid port stay visible; any other forwarded value is redacted.
    assert "203.0.113.7:0 - ASGI [" in output
    assert "'client': ('203.0.113.7', 0)" in output
    assert "2001:db8::1:65535 - ASGI [" in output
    assert "'client': ('2001:db8::1', 65535)" in output
    assert "[redacted] - ASGI [" in output
    assert output.count("'client': '[redacted]'") == 2
    assert FORWARDED not in output
    assert OUT_OF_RANGE_PORT not in output


def test_uvicorn_logs_redact_forwarded_client_values_at_default_log_level(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]],
) -> None:
    # The test client is the trusted proxy, so Uvicorn takes the client from X-Forwarded-For.
    process, port = start_uvicorn("--proxy-headers", "--forwarded-allow-ips", HOST)
    forwarded_text = {"X-Forwarded-For": FORWARDED}
    forwarded_port = {"X-Forwarded-For": FORWARDED_PORT}
    forwarded_ip = {"X-Forwarded-For": "203.0.113.7"}

    statuses = [
        _get(port, "/health", forwarded_text)[0],
        _get(port, "/health", forwarded_port)[0],
        _get(port, "/health", forwarded_ip)[0],
        _get(port, "/ws", {**WEBSOCKET_UPGRADE_HEADERS, **forwarded_text})[0],
        _get(port, "/ws", {**WEBSOCKET_UPGRADE_HEADERS, **forwarded_port})[0],
        _get(port, "/ws", {**WEBSOCKET_UPGRADE_HEADERS, **forwarded_ip})[0],
    ]
    output = _stop(process)

    assert statuses == [200, 200, 200, 403, 403, 403]
    # A forwarded IP address and valid port stay visible; any other forwarded value is redacted.
    assert output.count('[redacted] - "GET /health HTTP/1.1" 200') == 2
    assert output.count('203.0.113.7:0 - "GET /health HTTP/1.1" 200') == 1
    assert output.count('[redacted] - "WebSocket /ws" 403') == 2
    assert output.count('203.0.113.7:0 - "WebSocket /ws" 403') == 1
    assert FORWARDED not in output
    assert OUT_OF_RANGE_PORT not in output


@pytest.mark.parametrize(
    ("logger_name", "msg", "args", "expected"),
    [
        (
            UVICORN_ACCESS_LOGGER,
            '%s - "%s %s HTTP/%s" %d',
            (f"{FORWARDED}:0", "GET", "/health?x=1", "1.1", 200),
            '[redacted] - "GET /health?[redacted] HTTP/1.1" 200',
        ),
        (
            UVICORN_ACCESS_LOGGER,
            '%s - "%s %s HTTP/%s" %d',
            ("::1:5000", "GET", "/health", "1.1", 200),
            '::1:5000 - "GET /health HTTP/1.1" 200',
        ),
        (
            UVICORN_ACCESS_LOGGER,
            '%s - "%s %s HTTP/%s" %d',
            (f"2001:db8::1:{OUT_OF_RANGE_PORT}", "GET", "/health", "1.1", 200),
            '[redacted] - "GET /health HTTP/1.1" 200',
        ),
        (
            UVICORN_ACCESS_LOGGER,
            '%s - "%s %s HTTP/%s" %d',
            ("", "GET", "/health", "1.1", 200),
            ' - "GET /health HTTP/1.1" 200',
        ),
        (
            UVICORN_ERROR_LOGGER,
            '%s - "WebSocket %s" [accepted]',
            (f"{FORWARDED}?x:1", "/ws"),
            '[redacted] - "WebSocket /ws" [accepted]',
        ),
        (
            UVICORN_ERROR_LOGGER,
            '%s - "WebSocket %s" %d',
            ("203.0.113.7:0", "/ws?t=1", 403),
            '203.0.113.7:0 - "WebSocket /ws?[redacted]" 403',
        ),
        (
            UVICORN_ERROR_LOGGER,
            "< %s %s %s",
            ("GET", "/ws", "HTTP/1.1"),
            "< GET /ws HTTP/1.1",
        ),
    ],
    ids=[
        "access-forwarded-text",
        "access-ipv6",
        "access-port-out-of-range",
        "access-no-client",
        "websocket-forwarded-text",
        "websocket-ip",
        "debug-request-line",
    ],
)
def test_filter_keeps_only_ip_client_addresses_in_request_records(
    logger_name: str, msg: str, args: tuple[object, ...], expected: str
) -> None:
    record = logging.LogRecord(logger_name, logging.INFO, __file__, 1, msg, args, None)

    assert QueryRedactionFilter().filter(record) is True
    assert record.getMessage() == expected


def test_uvicorn_shows_application_logs_once_with_uvicorn_logs(
    start_uvicorn: Callable[..., tuple[subprocess.Popen[str], int]],
) -> None:
    process, port = start_uvicorn()

    callback_status, _ = _get(port, "/auth/callback?" + urlencode({"code": CODE, "state": STATE}))
    health_status, _ = _get(port, "/health")
    output = _stop(process)

    assert (callback_status, health_status) == (401, 200)
    # Application INFO and WARNING records use the shared format, exactly once each.
    assert output.count("INFO [agentic_technical_intelligence.api.main] API started.") == 1
    assert output.count("WARNING [agentic_technical_intelligence.identity.api] Login failed:") == 1
    # Uvicorn's own logs and access log are unchanged, still redacted, and not duplicated.
    assert output.count("Application startup complete.") == 1
    assert output.count('"GET /health HTTP/1.1" 200') == 1
    assert output.count('"GET /auth/callback?[redacted] HTTP/1.1" 401') == 1
    for secret in SECRETS:
        assert secret not in output
