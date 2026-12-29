"""Background worker process.

The worker runs independently of the API. It verifies database connectivity,
processes queued investigation jobs, waits idle between polls without
busy-waiting, and shuts down cleanly when asked to stop.
"""

import logging
import os
import signal
import time
from collections.abc import Generator
from contextlib import contextmanager
from types import FrameType

from prometheus_client import start_http_server
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.database import get_engine, get_session_factory
from agentic_technical_intelligence.demo.config import get_demo_settings
from agentic_technical_intelligence.demo.worker_recovery import DEMO_INTERRUPTION_WATCH
from agentic_technical_intelligence.inference.config import (
    get_inference_settings,
    get_validator_settings,
)
from agentic_technical_intelligence.investigations.checkpoints import (
    UnsupportedDatabaseError,
    require_supported_postgresql,
)
from agentic_technical_intelligence.investigations.job_queue import (
    LEASE_DURATION_SECONDS,
    lease_timings,
)
from agentic_technical_intelligence.investigations.limits import get_investigation_limits
from agentic_technical_intelligence.investigations.metrics import (
    WORKER_REGISTRY,
    record_processing_error,
)
from agentic_technical_intelligence.investigations.processing import (
    InterruptionWatch,
    process_next_job,
)
from agentic_technical_intelligence.investigations.tool_execution import get_mcp_server_url
from agentic_technical_intelligence.logging_config import configure_logging
from agentic_technical_intelligence.telemetry import configure_tracing, instrument_langgraph

logger = logging.getLogger(__name__)

# The service.name of the worker's traces.
SERVICE_NAME = "ati-worker"

SHUTDOWN_SIGNALS = (signal.SIGTERM, signal.SIGINT)

# Client-side deadline for the whole startup check: connecting, authenticating, and querying.
STARTUP_TIMEOUT_SECONDS = 10

# How long the worker waits before checking an empty queue again, or retrying after an error.
POLL_INTERVAL_SECONDS = 1.0

# How often an idle worker checks for a shutdown request, which bounds how long
# shutdown waits while the worker is idle.
SHUTDOWN_CHECK_SECONDS = 0.1

# Development only: lengthens job leases so a worker paused at a debugger breakpoint, which
# also pauses its lease heartbeat, keeps its job. Never set it in production.
DEBUG_LEASE_ENV_VAR = "WORKER_DEBUG_LEASE_DURATION_SECONDS"

# The port on which the worker serves Prometheus metrics; unset or empty disables them. Each
# worker process needs its own port.
METRICS_PORT_ENV_VAR = "WORKER_METRICS_PORT"

# Metrics are served on loopback only, where the local Prometheus scrapes them.
METRICS_ADDRESS = "127.0.0.1"


class ShutdownFlag:
    """A shutdown request that signal handlers can set safely.

    Setting the flag only assigns an attribute: it acquires no lock and
    performs no I/O. Python runs signal handlers on the main thread between
    bytecode instructions, so a handler that acquired a lock, such as the one
    inside ``threading.Event``, would deadlock if the signal arrived while the
    main thread held that lock. Other threads may set the flag too.
    """

    def __init__(self) -> None:
        self._requested = False

    def set(self) -> None:
        """Request shutdown."""
        self._requested = True

    def is_set(self) -> bool:
        """Return whether shutdown was requested."""
        return self._requested

    def wait(self, timeout: float) -> None:
        """Sleep for up to ``timeout`` seconds, returning soon after shutdown is requested.

        The flag is checked every ``SHUTDOWN_CHECK_SECONDS``.

        Args:
            timeout: The longest time to sleep, in seconds.
        """
        deadline = time.monotonic() + timeout
        while not self._requested:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, SHUTDOWN_CHECK_SECONDS))


def check_database(engine: Engine) -> None:
    """Verify that the database accepts queries and runs a supported PostgreSQL version.

    Args:
        engine: The engine to check.

    Raises:
        sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached or queried.
        UnsupportedDatabaseError: If the server is older than PostgreSQL 17.
    """
    with engine.connect() as connection:
        version_num = connection.execute(text("SHOW server_version_num")).scalar_one()
        version = connection.execute(text("SHOW server_version")).scalar_one()
    require_supported_postgresql(int(version_num), version)


@contextmanager
def startup_deadline(seconds: float) -> Generator[None]:
    """Terminate the process with exit code 1 if the block runs longer than ``seconds``.

    Psycopg offers no client-side deadline for queries, and a stalled server
    ignores cancellation requests, so the deadline is enforced with SIGALRM.
    Exiting immediately is safe during startup because no work has begun, and
    it cannot itself block on cleanup of a stalled connection. Must be used
    from the main thread.

    Args:
        seconds: The maximum time the block may run.

    Yields:
        None.
    """

    def exit_on_timeout(_signum: int, _frame: FrameType | None) -> None:
        # Logging and stream writes can block indefinitely; exit without diagnostics here.
        os._exit(1)

    logger.info("Checking PostgreSQL (timeout: %s seconds).", seconds)
    previous_handler = signal.signal(signal.SIGALRM, exit_on_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def install_signal_handlers(shutdown: ShutdownFlag) -> None:
    """Set ``shutdown`` when the process receives SIGTERM or SIGINT.

    The handler only sets the flag. It neither logs nor acquires locks: a
    signal can interrupt the main thread while it writes a log message or holds
    a lock, and the handler could then fail or deadlock before the flag is set.
    The worker logs the shutdown once it notices the flag. Must be called from
    the main thread.

    Args:
        shutdown: The flag that tells the worker to stop.
    """

    def request_stop(_signum: int, _frame: FrameType | None) -> None:
        shutdown.set()

    for signum in SHUTDOWN_SIGNALS:
        signal.signal(signum, request_stop)


def get_lease_duration_seconds() -> float:
    """Return the job lease duration, lengthened by the development debug override if set.

    ``WORKER_DEBUG_LEASE_DURATION_SECONDS`` is meant only for local debugging.
    It cannot shorten the lease, and a warning is logged whenever it is set.
    Lease ownership is still fenced by the lease token; a longer lease only
    delays recovery of a job whose worker crashed.

    Returns:
        The lease duration in seconds.

    Raises:
        ValueError: If the override is not a number or is shorter than the
            default lease.
    """
    raw = os.environ.get(DEBUG_LEASE_ENV_VAR, "").strip()
    if not raw:
        return LEASE_DURATION_SECONDS
    try:
        lease_seconds = float(raw)
    except ValueError:
        raise ValueError(f"{DEBUG_LEASE_ENV_VAR} must be a number, got {raw!r}.") from None
    if not lease_seconds >= LEASE_DURATION_SECONDS:
        raise ValueError(
            f"{DEBUG_LEASE_ENV_VAR} must be at least {LEASE_DURATION_SECONDS} seconds, got {raw!r}."
        )
    logger.warning(
        "%s is set: job leases last %s seconds instead of %s. This is for local debugging only;"
        " never set it in production.",
        DEBUG_LEASE_ENV_VAR,
        lease_seconds,
        LEASE_DURATION_SECONDS,
    )
    return lease_seconds


def get_metrics_port() -> int | None:
    """Return the port configured for the worker's Prometheus metrics.

    Returns:
        The port, or ``None`` if ``WORKER_METRICS_PORT`` is unset or empty.

    Raises:
        ValueError: If the port is not an integer from 1 to 65535.
    """
    raw = os.environ.get(METRICS_PORT_ENV_VAR, "").strip()
    if not raw:
        return None
    try:
        port = int(raw)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise ValueError(f"{METRICS_PORT_ENV_VAR} must be a port from 1 to 65535, got {raw!r}.")
    return port


def start_metrics_server(port: int) -> None:
    """Serve the worker's Prometheus metrics on ``METRICS_ADDRESS`` in a background thread.

    Metrics are best effort: if the port cannot be bound, the worker logs a
    warning and processes jobs without serving metrics.

    Args:
        port: The port to listen on.
    """
    try:
        start_http_server(port, addr=METRICS_ADDRESS, registry=WORKER_REGISTRY)
    except OSError as exc:
        logger.warning(
            "Cannot serve metrics on %s:%s; continuing without them: %s",
            METRICS_ADDRESS,
            port,
            exc,
        )
        return
    logger.info("Serving metrics on http://%s:%s/metrics", METRICS_ADDRESS, port)


def _process_next_job_safely(
    session_factory: sessionmaker[Session],
    shutdown: ShutdownFlag,
    lease_seconds: float,
    interruption_watch: InterruptionWatch | None = None,
) -> bool:
    try:
        return process_next_job(
            session_factory,
            lease_seconds=lease_seconds,
            shutdown_requested=shutdown.is_set,
            interruption_watch=interruption_watch,
        )
    except Exception:
        record_processing_error()
        # Keep the worker alive; the poll interval prevents a tight retry loop.
        logger.exception("Job processing failed; retrying after the poll interval.")
        return False


def run(
    session_factory: sessionmaker[Session],
    shutdown: ShutdownFlag,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    lease_seconds: float = LEASE_DURATION_SECONDS,
    interruption_watch: InterruptionWatch | None = None,
) -> None:
    """Process queued jobs until ``shutdown`` is set.

    Jobs are processed back to back while the queue has work. When it is empty,
    or processing fails, the worker sleeps for ``poll_interval`` without
    consuming CPU; setting ``shutdown`` ends the sleep within
    ``SHUTDOWN_CHECK_SECONDS``. A job in progress is canceled cooperatively:
    it stops before its next workflow step, its active inference request or
    tool call is interrupted, and it is recovered from its last checkpoint
    after its lease expires.

    Args:
        session_factory: Creates the database sessions used to process jobs.
        shutdown: The flag that tells the worker to stop.
        poll_interval: Seconds to wait before polling again.
        lease_seconds: How long each claimed job's lease lasts between renewals.
        interruption_watch: Watches each job for a Demo Mode interruption request;
            ``None`` unless Demo Mode is enabled.
    """
    logger.info("Worker started; polling for queued jobs.")
    while not shutdown.is_set():
        if not _process_next_job_safely(
            session_factory, shutdown, lease_seconds, interruption_watch
        ):
            shutdown.wait(poll_interval)
    logger.info("Shutdown requested; stopping.")
    logger.info("Worker stopped.")


def main() -> int:
    """Start the worker process and return its exit code.

    A shutdown signal received during startup takes effect once the startup
    check finishes, which happens within ``STARTUP_TIMEOUT_SECONDS``.

    Startup fails, before any job is claimed, if the configured lease is
    unsupported, ``WORKER_DEBUG_LEASE_DURATION_SECONDS``, ``MCP_SERVER_URL``,
    the inference or validator configuration, the investigation limits, the Demo Mode
    settings, ``OTEL_CAPTURE_CONTENT``, or ``WORKER_METRICS_PORT`` are invalid,
    the database cannot be reached, or it runs a PostgreSQL version older than 17.

    Returns:
        ``0`` after a graceful shutdown, or ``1`` if startup fails.
    """
    configure_logging()
    shutdown = ShutdownFlag()
    install_signal_handlers(shutdown)

    try:
        # The configured lease must give consistent timeouts before any job is claimed.
        lease_seconds = get_lease_duration_seconds()
        lease_timings(lease_seconds)
        get_mcp_server_url()
        get_inference_settings()
        get_validator_settings()
        get_investigation_limits()
        # With Demo Mode enabled, which requires a development environment, the worker
        # honors demo operators' requests to interrupt it; otherwise it never checks for them.
        demo_enabled = get_demo_settings().enabled
        metrics_port = get_metrics_port()
        if configure_tracing(SERVICE_NAME):
            instrument_langgraph()
        engine = get_engine()
    except (RuntimeError, ValueError, SQLAlchemyError) as exc:
        logger.error("Worker startup failed: %s", exc)
        return 1

    try:
        with startup_deadline(STARTUP_TIMEOUT_SECONDS):
            check_database(engine)
        logger.info("Connected to PostgreSQL.")
        if metrics_port is not None:
            start_metrics_server(metrics_port)
        run(
            get_session_factory(),
            shutdown,
            lease_seconds=lease_seconds,
            interruption_watch=DEMO_INTERRUPTION_WATCH if demo_enabled else None,
        )
    except SQLAlchemyError as exc:
        logger.error("Worker startup failed: cannot connect to PostgreSQL: %s", exc)
        return 1
    except UnsupportedDatabaseError as exc:
        logger.error("Worker startup failed: %s", exc)
        return 1
    finally:
        engine.dispose()
    return 0
