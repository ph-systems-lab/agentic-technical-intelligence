import io
import logging
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import cast

import pytest
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from agentic_technical_intelligence.database import CONNECT_TIMEOUT_SECONDS
from agentic_technical_intelligence.demo.config import get_demo_settings
from agentic_technical_intelligence.demo.worker_recovery import DEMO_INTERRUPTION_WATCH
from agentic_technical_intelligence.environment import get_app_environment
from agentic_technical_intelligence.investigations.checkpoints import UnsupportedDatabaseError
from agentic_technical_intelligence.investigations.job_queue import LEASE_DURATION_SECONDS
from agentic_technical_intelligence.logging_config import APP_LOGGER_NAME
from agentic_technical_intelligence.worker import main as worker_main
from agentic_technical_intelligence.worker.main import (
    DEBUG_LEASE_ENV_VAR,
    METRICS_PORT_ENV_VAR,
    SHUTDOWN_SIGNALS,
    STARTUP_TIMEOUT_SECONDS,
    ShutdownFlag,
    check_database,
    get_lease_duration_seconds,
    install_signal_handlers,
    run,
    startup_deadline,
)

WORKER_COMMAND = [sys.executable, "-m", "agentic_technical_intelligence.worker"]

# run() only passes the session factory through to process_next_job, which these tests replace.
UNUSED_SESSION_FACTORY = sessionmaker()


def _stub_process_next_job(
    monkeypatch: pytest.MonkeyPatch, behavior: Callable[[], bool]
) -> list[int]:
    """Replace job processing with ``behavior`` and return a list that records each call."""
    calls: list[int] = []

    def fake_process_next_job(_session_factory: object, **_options: object) -> bool:
        calls.append(len(calls) + 1)
        return behavior()

    monkeypatch.setattr(worker_main, "process_next_job", fake_process_next_job)
    return calls


def _start_worker_thread(shutdown: ShutdownFlag, poll_interval: float) -> threading.Thread:
    # A daemon thread cannot keep pytest alive if a regression stops run() from returning.
    worker = threading.Thread(
        target=run, args=(UNUSED_SESSION_FACTORY, shutdown, poll_interval), daemon=True
    )
    worker.start()
    return worker


@pytest.fixture(autouse=True)
def inference_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure the inference model, which worker startup requires; nothing calls it."""
    monkeypatch.setenv("INFERENCE_MODEL", "test-model")


@pytest.fixture(autouse=True)
def default_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the production lease unless a test sets the debug override."""
    monkeypatch.delenv(DEBUG_LEASE_ENV_VAR, raising=False)


@pytest.fixture
def restore_signal_handlers() -> Iterator[None]:
    previous = {signum: signal.getsignal(signum) for signum in SHUTDOWN_SIGNALS}
    yield
    for signum, handler in previous.items():
        signal.signal(signum, handler)


def _run_worker_process(database_url: str | None) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "DATABASE_URL"}
    if database_url is not None:
        env["DATABASE_URL"] = database_url
    return subprocess.run(WORKER_COMMAND, env=env, capture_output=True, text=True, timeout=30)


def _stalled_database_url(port: int) -> str:
    # Disable SSL/GSS negotiation so the fake server only has to handle a plain startup message.
    return f"postgresql+psycopg://ati:x@127.0.0.1:{port}/ati?sslmode=disable&gssencmode=disable"


def _send_signal_and_collect(
    process: subprocess.Popen[str], signum: signal.Signals, timeout: float
) -> str:
    try:
        process.send_signal(signum)
        _, stderr = process.communicate(timeout=timeout)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    return stderr


def _backend_message(kind: bytes, payload: bytes) -> bytes:
    return kind + struct.pack("!i", len(payload) + 4) + payload


def _receive_exactly(connection: socket.socket, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = connection.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Client closed the connection during startup.")
        data += chunk
    return data


def _authenticate_then_stall(server: socket.socket, query_received: threading.Event) -> None:
    """Complete the PostgreSQL startup handshake, then never answer a query."""
    connection, _ = server.accept()
    with connection:
        (length,) = struct.unpack("!i", _receive_exactly(connection, 4))
        _receive_exactly(connection, length - 4)  # Startup message.
        connection.sendall(
            _backend_message(b"R", struct.pack("!i", 0))  # AuthenticationOk
            + _backend_message(b"S", b"server_version\x0018.0\x00")
            + _backend_message(b"S", b"client_encoding\x00UTF8\x00")
            + _backend_message(b"K", struct.pack("!ii", 1, 1))  # BackendKeyData
            + _backend_message(b"Z", b"I")  # ReadyForQuery
        )
        while connection.recv(4096):
            query_received.set()


def test_run_starts_and_stops_when_requested(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = _stub_process_next_job(monkeypatch, lambda: False)
    shutdown = ShutdownFlag()
    shutdown.set()

    with caplog.at_level(logging.INFO):
        run(UNUSED_SESSION_FACTORY, shutdown)

    assert calls == []
    assert caplog.messages == [
        "Worker started; polling for queued jobs.",
        "Shutdown requested; stopping.",
        "Worker stopped.",
    ]


def test_run_sleeps_between_empty_polls_and_stops_promptly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_process_next_job(monkeypatch, lambda: False)
    shutdown = ShutdownFlag()
    # A long interval: a busy loop would poll many times, and a stop must not wait it out.
    worker = _start_worker_thread(shutdown, poll_interval=60)
    try:
        worker.join(timeout=0.5)
        assert worker.is_alive(), "run() returned before stop was requested."
        assert calls == [1], "run() polled again without waiting for the poll interval."
    finally:
        shutdown.set()
        worker.join(timeout=5)

    assert not worker.is_alive(), "run() did not stop promptly during its idle wait."


def test_run_processes_available_jobs_without_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    shutdown = ShutdownFlag()
    results = iter([True, True, True, False])

    def next_result() -> bool:
        result = next(results)
        if not result:
            shutdown.set()
        return result

    calls = _stub_process_next_job(monkeypatch, next_result)
    # With a 60-second interval, any wait between jobs would exceed the join timeout.
    worker = _start_worker_thread(shutdown, poll_interval=60)
    try:
        worker.join(timeout=5)
        assert not worker.is_alive(), "run() waited between available jobs."
    finally:
        shutdown.set()

    assert calls == [1, 2, 3, 4]


def test_run_logs_processing_errors_and_keeps_running(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    shutdown = ShutdownFlag()

    def fail_then_stop() -> bool:
        if shutdown.is_set():
            return False
        shutdown.set()
        raise RuntimeError("database unavailable")

    calls = _stub_process_next_job(monkeypatch, fail_then_stop)

    with caplog.at_level(logging.INFO):
        run(UNUSED_SESSION_FACTORY, shutdown, poll_interval=0)

    assert calls == [1]
    [failure] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert failure.getMessage() == "Job processing failed; retrying after the poll interval."
    assert failure.exc_info is not None
    assert "Worker stopped." in caplog.messages


class _FakeConnection:
    def __init__(self, version_num: str, version: str) -> None:
        self._settings = {"server_version_num": version_num, "server_version": version}

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def execute(self, statement: object) -> SimpleNamespace:
        name = str(statement).removeprefix("SHOW ")
        return SimpleNamespace(scalar_one=lambda: self._settings[name])


class _FakeEngine:
    """An engine whose server reports a PostgreSQL version."""

    def __init__(self, version_num: str, version: str) -> None:
        self._connection = _FakeConnection(version_num, version)
        self.disposed = False

    def connect(self) -> _FakeConnection:
        return self._connection

    def dispose(self) -> None:
        self.disposed = True


@pytest.mark.parametrize(
    ("version_num", "version"), [("170000", "17.0"), ("180006", "18.6 (Debian 18.6-1)")]
)
def test_check_database_accepts_postgresql_17_and_later(version_num: str, version: str) -> None:
    check_database(cast(Engine, _FakeEngine(version_num, version)))


@pytest.mark.parametrize(("version_num", "version"), [("160004", "16.4"), ("90624", "9.6.24")])
def test_check_database_rejects_older_postgresql(version_num: str, version: str) -> None:
    with pytest.raises(
        UnsupportedDatabaseError, match="PostgreSQL 17 or later is required"
    ) as raised:
        check_database(cast(Engine, _FakeEngine(version_num, version)))

    assert f"runs PostgreSQL {version}" in str(raised.value)
    assert "Upgrade the database server" in str(raised.value)


@pytest.fixture
def startup(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Run main() in-process with recorded runs; the engine is set per test."""
    calls: list[str] = []
    monkeypatch.delenv(METRICS_PORT_ENV_VAR, raising=False)
    monkeypatch.setattr(worker_main, "configure_logging", lambda: None)
    monkeypatch.setattr(worker_main, "install_signal_handlers", lambda shutdown: None)
    monkeypatch.setattr(worker_main, "get_session_factory", lambda: None)
    monkeypatch.setattr(worker_main, "run", lambda *args, **kwargs: calls.append("run"))
    return calls


def test_worker_startup_refuses_older_postgresql_before_processing(
    startup: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    engine = _FakeEngine("160004", "16.4")
    monkeypatch.setattr(worker_main, "get_engine", lambda: engine)

    with caplog.at_level(logging.ERROR, logger="agentic_technical_intelligence"):
        assert worker_main.main() == 1

    assert startup == []
    assert engine.disposed
    assert "Worker startup failed: PostgreSQL 17 or later is required" in caplog.text


def test_worker_startup_processes_jobs_on_supported_postgresql(
    startup: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_main, "get_engine", lambda: _FakeEngine("180006", "18.6"))

    assert worker_main.main() == 0
    assert startup == ["run"]


@pytest.mark.parametrize("lease_seconds", [0.5, 10_000_000, 1.7e308])
def test_worker_startup_refuses_unsupported_lease_before_connecting(
    startup: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    lease_seconds: float,
) -> None:
    monkeypatch.setattr(worker_main, "LEASE_DURATION_SECONDS", lease_seconds)

    def unexpected_engine() -> None:
        raise AssertionError("The database must not be used with an unsupported lease.")

    monkeypatch.setattr(worker_main, "get_engine", unexpected_engine)
    with caplog.at_level(logging.ERROR, logger="agentic_technical_intelligence"):
        assert worker_main.main() == 1

    assert startup == []
    assert "Worker startup failed: Lease duration must be from 1.0 to" in caplog.text


def test_lease_duration_defaults_to_the_production_lease(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert get_lease_duration_seconds() == LEASE_DURATION_SECONDS == 30

    assert caplog.messages == []


def test_debug_lease_override_lengthens_the_lease_and_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(DEBUG_LEASE_ENV_VAR, " 1800 ")

    with caplog.at_level(logging.WARNING):
        assert get_lease_duration_seconds() == 1800

    [warning] = caplog.records
    assert warning.levelno == logging.WARNING
    assert DEBUG_LEASE_ENV_VAR in warning.getMessage()
    assert "never set it in production" in warning.getMessage()


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("long", "must be a number, got 'long'"),
        ("10", "must be at least 30.0 seconds, got '10'"),
        ("nan", "must be at least 30.0 seconds, got 'nan'"),
    ],
    ids=["not-a-number", "shorter-than-default", "nan"],
)
def test_debug_lease_override_cannot_shorten_the_lease(
    monkeypatch: pytest.MonkeyPatch, value: str, message: str
) -> None:
    monkeypatch.setenv(DEBUG_LEASE_ENV_VAR, value)

    with pytest.raises(ValueError, match=f"{DEBUG_LEASE_ENV_VAR} {message}"):
        get_lease_duration_seconds()


@pytest.mark.parametrize("value", ["10", "inf", "10000000"])
def test_worker_startup_refuses_invalid_debug_lease_before_connecting(
    startup: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    value: str,
) -> None:
    monkeypatch.setenv(DEBUG_LEASE_ENV_VAR, value)

    def unexpected_engine() -> None:
        raise AssertionError("The database must not be used with an invalid lease.")

    monkeypatch.setattr(worker_main, "get_engine", unexpected_engine)
    with caplog.at_level(logging.ERROR, logger="agentic_technical_intelligence"):
        assert worker_main.main() == 1

    assert startup == []
    assert "Worker startup failed:" in caplog.text


def test_worker_startup_refuses_invalid_metrics_port_before_connecting(
    startup: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(METRICS_PORT_ENV_VAR, "not-a-port")

    def unexpected_engine() -> None:
        raise AssertionError("The database must not be used with an invalid metrics port.")

    monkeypatch.setattr(worker_main, "get_engine", unexpected_engine)
    with caplog.at_level(logging.ERROR, logger="agentic_technical_intelligence"):
        assert worker_main.main() == 1

    assert startup == []
    assert f"Worker startup failed: {METRICS_PORT_ENV_VAR} must be a port" in caplog.text


def test_worker_startup_serves_metrics_on_the_configured_port_before_processing(
    startup: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(METRICS_PORT_ENV_VAR, "9101")
    monkeypatch.setattr(worker_main, "get_engine", lambda: _FakeEngine("180006", "18.6"))
    monkeypatch.setattr(
        worker_main, "start_metrics_server", lambda port: startup.append(f"metrics:{port}")
    )

    assert worker_main.main() == 0
    assert startup == ["metrics:9101", "run"]


def test_worker_processes_jobs_under_the_debug_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEBUG_LEASE_ENV_VAR, "1800")
    shutdowns: list[ShutdownFlag] = []
    monkeypatch.setattr(worker_main, "configure_logging", lambda: None)
    monkeypatch.setattr(worker_main, "install_signal_handlers", shutdowns.append)
    monkeypatch.setattr(worker_main, "get_session_factory", lambda: UNUSED_SESSION_FACTORY)
    monkeypatch.setattr(worker_main, "get_engine", lambda: _FakeEngine("180006", "18.6"))
    leases: list[float] = []

    def fake_process_next_job(
        _session_factory: object,
        lease_seconds: float,
        shutdown_requested: Callable[[], bool],
        interruption_watch: object,
    ) -> bool:
        leases.append(lease_seconds)
        shutdowns[0].set()  # Stop after the first claim attempt.
        return True

    monkeypatch.setattr(worker_main, "process_next_job", fake_process_next_job)

    assert worker_main.main() == 0
    assert leases == [1800]


@pytest.mark.parametrize(
    "url",
    ["http://mcp.example.com/mcp", "http://mcp-server:8001/mcp"],
    ids=["remote-name", "unlisted-service-name"],
)
def test_worker_startup_refuses_plaintext_untrusted_mcp_server_before_connecting(
    startup: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    url: str,
) -> None:
    monkeypatch.delenv("MCP_SERVER_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("MCP_SERVER_URL", url)

    def unexpected_engine() -> None:
        raise AssertionError("The database must not be used with an untrusted MCP server URL.")

    monkeypatch.setattr(worker_main, "get_engine", unexpected_engine)
    with caplog.at_level(logging.ERROR, logger="agentic_technical_intelligence"):
        assert worker_main.main() == 1

    assert startup == []
    assert "Worker startup failed: MCP_SERVER_URL must use HTTPS" in caplog.text


@pytest.mark.parametrize(
    ("variable", "value", "message"),
    [
        ("INFERENCE_MODEL", "", "The INFERENCE_MODEL environment variable is not set."),
        ("INVESTIGATION_MAX_STEPS", "0", "Investigation step and tool call limits must be"),
        ("OTEL_CAPTURE_CONTENT", "yes", "OTEL_CAPTURE_CONTENT must be true or false"),
        (
            "VALIDATOR_MAX_INPUT_TOKENS",
            "16000",
            "VALIDATOR_MAX_INPUT_TOKENS (16000) plus VALIDATOR_MAX_TOKENS (8192) must not exceed",
        ),
        (
            "VALIDATOR_BASE_URL",
            "https://validator.example.com/v1",
            "The VALIDATOR_BASE_URL and VALIDATOR_MODEL environment variables are required",
        ),
        (
            "INVESTIGATION_MAX_ASSESSMENT_SECONDS",
            "0",
            "The assessment time limit must be a positive number.",
        ),
        (
            "INVESTIGATION_MAX_DURATION_SECONDS",
            "1e12",
            "The investigation duration limit is too large for a deadline.",
        ),
    ],
    ids=[
        "no-inference-model",
        "invalid-limit",
        "invalid-content-capture",
        "validator-budget",
        "validator-endpoint",
        "assessment-limit",
        "unrepresentable-deadline",
    ],
)
def test_worker_startup_refuses_invalid_investigation_configuration_before_connecting(
    startup: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    variable: str,
    value: str,
    message: str,
) -> None:
    monkeypatch.setenv(variable, value)

    def unexpected_engine() -> None:
        raise AssertionError("The database must not be used with an invalid configuration.")

    monkeypatch.setattr(worker_main, "get_engine", unexpected_engine)
    with caplog.at_level(logging.ERROR, logger="agentic_technical_intelligence"):
        assert worker_main.main() == 1

    assert startup == []
    assert f"Worker startup failed: {message}" in caplog.text


@pytest.fixture
def demo_settings_cache() -> Iterator[None]:
    get_demo_settings.cache_clear()
    get_app_environment.cache_clear()
    yield
    get_demo_settings.cache_clear()
    get_app_environment.cache_clear()


@pytest.mark.parametrize(("demo_mode", "watched"), [("false", False), ("true", True)])
def test_worker_watches_for_demo_interruptions_only_with_demo_mode_enabled(
    demo_settings_cache: None,
    startup: list[str],
    monkeypatch: pytest.MonkeyPatch,
    demo_mode: str,
    watched: bool,
) -> None:
    monkeypatch.setenv("APP_ENVIRONMENT", "development")
    monkeypatch.setenv("DEMO_MODE_ENABLED", demo_mode)
    monkeypatch.setattr(worker_main, "get_engine", lambda: _FakeEngine("180006", "18.6"))
    watches: list[object] = []
    monkeypatch.setattr(
        worker_main, "run", lambda *args, **kwargs: watches.append(kwargs["interruption_watch"])
    )

    assert worker_main.main() == 0
    assert watches == [DEMO_INTERRUPTION_WATCH if watched else None]


@pytest.mark.parametrize("environment", [None, "production"])
def test_worker_startup_refuses_demo_mode_outside_development_before_connecting(
    demo_settings_cache: None,
    startup: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    environment: str | None,
) -> None:
    monkeypatch.setenv("DEMO_MODE_ENABLED", "true")
    if environment is None:
        monkeypatch.delenv("APP_ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("APP_ENVIRONMENT", environment)

    def unexpected_engine() -> None:
        raise AssertionError("The database must not be used with invalid Demo Mode settings.")

    monkeypatch.setattr(worker_main, "get_engine", unexpected_engine)
    with caplog.at_level(logging.ERROR, logger="agentic_technical_intelligence"):
        assert worker_main.main() == 1

    assert startup == []
    assert "Worker startup failed: DEMO_MODE_ENABLED is for local development" in caplog.text


def test_run_cancels_the_current_job_when_shutdown_is_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown = ShutdownFlag()
    observed: list[bool] = []

    def fake_process_next_job(
        _session_factory: object,
        lease_seconds: float,
        shutdown_requested: Callable[[], bool],
        interruption_watch: object,
    ) -> bool:
        observed.append(shutdown_requested())
        shutdown.set()  # A shutdown signal arrives while the job runs.
        observed.append(shutdown_requested())
        return True

    monkeypatch.setattr(worker_main, "process_next_job", fake_process_next_job)

    run(UNUSED_SESSION_FACTORY, shutdown, poll_interval=60)

    assert observed == [False, True]


def test_check_database_raises_when_database_is_unreachable() -> None:
    engine = create_engine("sqlite:////nonexistent-directory/worker.db")

    with pytest.raises(OperationalError):
        check_database(engine)


def test_startup_deadline_is_cleared_when_block_finishes_in_time() -> None:
    previous_handler = signal.getsignal(signal.SIGALRM)

    with startup_deadline(5):
        pass

    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    assert signal.getsignal(signal.SIGALRM) is previous_handler


@pytest.mark.parametrize("signum", SHUTDOWN_SIGNALS, ids=lambda s: s.name)
@pytest.mark.usefixtures("restore_signal_handlers")
def test_shutdown_signal_sets_flag(signum: signal.Signals) -> None:
    shutdown = ShutdownFlag()
    install_signal_handlers(shutdown)

    os.kill(os.getpid(), signum)

    # Python runs the handler on this thread before os.kill returns.
    assert shutdown.is_set()


# Runs the worker loop idle with a 60-second poll interval and delivers the signal
# from inside the idle wait, on the main thread: where an Event-based handler
# deadlocked when the signal arrived while Event.wait() held the Event's lock.
SIGNAL_DURING_IDLE_WAIT = """
import os, signal, sys, time
from agentic_technical_intelligence.worker import main as worker_main

signum = signal.Signals[sys.argv[1]]
shutdown = worker_main.ShutdownFlag()
worker_main.install_signal_handlers(shutdown)
real_sleep = time.sleep
signaled = []

def sleep_then_signal(seconds):
    if not signaled:
        signaled.append(True)
        os.kill(os.getpid(), signum)  # The handler runs here, inside the idle wait.
    real_sleep(seconds)

time.sleep = sleep_then_signal
worker_main._process_next_job_safely = lambda *args: False
worker_main.run(None, shutdown, poll_interval=60)
print("stopped", flush=True)
"""


@pytest.mark.parametrize("signum", SHUTDOWN_SIGNALS, ids=lambda s: s.name)
def test_shutdown_signal_during_idle_wait_stops_worker_promptly(signum: signal.Signals) -> None:
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-c", SIGNAL_DURING_IDLE_WAIT, signum.name],
        capture_output=True,
        text=True,
        timeout=30,
    )
    elapsed = time.monotonic() - started

    assert result.returncode == 0, result.stderr
    assert result.stdout == "stopped\n"
    # Well under the 60-second poll interval: the wait ended because of the signal.
    assert elapsed < 10


class _InterruptedStream(io.StringIO):
    """A stream that receives a shutdown signal in the middle of a write.

    Like a buffered stream, it rejects a write that starts while another is in
    progress, which is what a signal handler that logs runs into.
    """

    def __init__(self, signum: signal.Signals) -> None:
        super().__init__()
        self.signum = signum
        self.writing = False
        self.interrupt = True

    def write(self, text: str) -> int:
        if self.writing:
            raise RuntimeError("reentrant call inside stream")
        self.writing = True
        try:
            if self.interrupt:
                self.interrupt = False
                # Python runs the signal handler before this call returns to the write.
                os.kill(os.getpid(), self.signum)
            return super().write(text)
        finally:
            self.writing = False


@pytest.mark.parametrize("signum", SHUTDOWN_SIGNALS, ids=lambda s: s.name)
@pytest.mark.usefixtures("restore_signal_handlers")
def test_shutdown_signal_during_log_write_still_stops_worker(
    monkeypatch: pytest.MonkeyPatch,
    signum: signal.Signals,
) -> None:
    stream = _InterruptedStream(signum)
    # Logging reports its own errors to stderr, which is the same stream in the worker.
    monkeypatch.setattr(sys, "stderr", stream)
    app_logger = logging.getLogger(APP_LOGGER_NAME)
    app_logger.addHandler(logging.StreamHandler(stream))
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False
    shutdown = ShutdownFlag()
    install_signal_handlers(shutdown)

    logging.getLogger(f"{APP_LOGGER_NAME}.worker.main").info("Job completed: job_id=1")

    assert shutdown.is_set(), "The signal was lost while a log message was being written."
    assert stream.getvalue() == "Job completed: job_id=1\n"


def test_startup_deadline_exits_even_if_logging_blocks() -> None:
    code = """
import threading
from agentic_technical_intelligence.logging_config import configure_logging
from agentic_technical_intelligence.worker.main import logger, startup_deadline

configure_logging()

def blocking_log(*args, **kwargs):
    threading.Event().wait()

with startup_deadline(0.5):
    logger.error = blocking_log
    logger.error("Stalled log write")
print("deadline did not fire", flush=True)
"""
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=10
    )
    elapsed = time.monotonic() - started

    # The deadline ended the process: with exit code 1, mid-block, and no sooner than it.
    assert result.returncode == 1
    assert "deadline did not fire" not in result.stdout
    assert elapsed >= 0.5
    assert "Checking PostgreSQL (timeout: 0.5 seconds)." in result.stderr
    assert "Traceback" not in result.stderr


def test_worker_exits_nonzero_when_database_url_is_missing() -> None:
    result = _run_worker_process(database_url=None)

    assert result.returncode == 1
    # The error is logged once, in the shared format.
    assert (
        result.stderr.count(
            "ERROR [agentic_technical_intelligence.worker.main] Worker startup failed"
        )
        == 1
    )
    assert "DATABASE_URL" in result.stderr


def test_worker_exits_nonzero_when_database_url_is_invalid() -> None:
    result = _run_worker_process("not-a-database-url")

    assert result.returncode == 1
    assert "Worker startup failed" in result.stderr


def test_worker_exits_nonzero_without_leaking_password_when_database_is_unreachable() -> None:
    secret = "do-not-log-this-password"
    # Port 1 on localhost is not a PostgreSQL server, so the connection is refused.
    result = _run_worker_process(f"postgresql+psycopg://ati:{secret}@127.0.0.1:1/ati")

    assert result.returncode == 1
    assert "Worker startup failed: cannot connect to PostgreSQL" in result.stderr
    assert secret not in result.stderr + result.stdout


def test_worker_does_not_import_fastapi() -> None:
    code = "import sys, agentic_technical_intelligence.worker.main; print('fastapi' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=30
    )

    assert result.stdout.strip() == "False"


def test_shutdown_signal_during_stalled_connection_exits_within_connect_timeout() -> None:
    # A server that accepts TCP connections but never responds.
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(30)
        env = {**os.environ, "DATABASE_URL": _stalled_database_url(server.getsockname()[1])}
        process = subprocess.Popen(WORKER_COMMAND, env=env, stderr=subprocess.PIPE, text=True)
        # Accepting proves the worker is inside its connection attempt.
        connection, _ = server.accept()
        with connection:
            stderr = _send_signal_and_collect(
                process, signal.SIGTERM, timeout=CONNECT_TIMEOUT_SECONDS + 5
            )

    assert process.returncode == 1
    assert "Worker startup failed: cannot connect to PostgreSQL" in stderr


def test_shutdown_signal_during_stall_after_authentication_exits_within_startup_deadline() -> None:
    # A server that authenticates the worker, then never answers its first query.
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(30)
        query_received = threading.Event()
        fake_server = threading.Thread(
            target=_authenticate_then_stall, args=(server, query_received), daemon=True
        )
        fake_server.start()
        env = {**os.environ, "DATABASE_URL": _stalled_database_url(server.getsockname()[1])}
        started = time.monotonic()
        process = subprocess.Popen(WORKER_COMMAND, env=env, stderr=subprocess.PIPE, text=True)

        if not query_received.wait(timeout=30):
            process.kill()
            _, stderr = process.communicate()
            pytest.fail(f"Worker did not send a query after authentication. Output:\n{stderr}")
        stderr = _send_signal_and_collect(
            process, signal.SIGTERM, timeout=STARTUP_TIMEOUT_SECONDS + 5
        )
        elapsed = time.monotonic() - started
        fake_server.join(timeout=5)

    # SIGTERM does not interrupt the stalled check; the startup deadline ends the process.
    # Every other startup failure logs an error, and the deadline exits without one.
    assert process.returncode == 1
    assert elapsed >= STARTUP_TIMEOUT_SECONDS
    assert f"Checking PostgreSQL (timeout: {STARTUP_TIMEOUT_SECONDS} seconds)." in stderr
    assert "Connected to PostgreSQL." not in stderr
    assert "Worker startup failed" not in stderr
