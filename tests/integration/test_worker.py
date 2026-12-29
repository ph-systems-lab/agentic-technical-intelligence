import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from model_fakes import is_validation_request
from sqlalchemy import URL, create_engine, pool
from sqlalchemy.orm import sessionmaker

from agentic_technical_intelligence.inference.provider import ChatMessage
from agentic_technical_intelligence.investigations.job_queue import enqueue_job
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)
from agentic_technical_intelligence.worker.main import SHUTDOWN_SIGNALS, check_database

from .access_helpers import authorized_investigation_fields
from .inference_helpers import INVESTIGATOR_MODEL, running_mock_inference_server

pytestmark = pytest.mark.integration

WORKER_COMMAND = [sys.executable, "-m", "agentic_technical_intelligence.worker"]
STARTED_MESSAGE = "Worker started"
TIMEOUT_SECONDS = 30


def _read_until(process: subprocess.Popen[bytes], marker: str) -> str:
    """Return the worker's stderr up to and including ``marker``.

    Reads the raw pipe so no output is hidden in a Python buffer from ``select``.
    """
    assert process.stderr is not None
    fd = process.stderr.fileno()
    output = b""
    deadline = time.monotonic() + TIMEOUT_SECONDS
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while marker.encode() not in output:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(timeout=remaining):
                pytest.fail(f"Timed out waiting for {marker!r}. Output so far:\n{output.decode()}")
            chunk = os.read(fd, 4096)
            if not chunk:
                pytest.fail(f"Worker exited before {marker!r}. Output:\n{output.decode()}")
            output += chunk
    return output.decode()


def _cpu_seconds(pid: int) -> float:
    # /proc/<pid>/stat fields 14 and 15 (after the command name) are user and system time.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def test_check_database_succeeds_against_postgresql(database_url: str) -> None:
    engine = create_engine(database_url)
    try:
        check_database(engine)
    finally:
        engine.dispose()


def _start_worker(
    database_url: URL, inference_base_url: str | None = None
) -> subprocess.Popen[bytes]:
    inference = {"INFERENCE_BASE_URL": inference_base_url} if inference_base_url else {}
    return subprocess.Popen(
        WORKER_COMMAND,
        env={
            **os.environ,
            "DATABASE_URL": database_url.render_as_string(hide_password=False),
            "INFERENCE_MODEL": INVESTIGATOR_MODEL,
            **inference,
        },
        stderr=subprocess.PIPE,
    )


def _stop_worker(process: subprocess.Popen[bytes], signum: signal.Signals) -> str:
    """Send ``signum``, wait for exit, and return the remaining stderr."""
    try:
        process.send_signal(signum)
        _, remaining_stderr = process.communicate(timeout=TIMEOUT_SECONDS)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    return remaining_stderr.decode()


@pytest.mark.parametrize("signum", SHUTDOWN_SIGNALS, ids=lambda s: s.name)
def test_worker_runs_idle_and_shuts_down_gracefully_on_signal(
    migrated_database_url: URL, signum: signal.Signals
) -> None:
    process = _start_worker(migrated_database_url)
    try:
        startup_output = _read_until(process, STARTED_MESSAGE)
        assert "Connected to PostgreSQL." in startup_output

        if Path("/proc").is_dir():
            cpu_before = _cpu_seconds(process.pid)
            time.sleep(2)  # Spans at least one poll of the empty queue.
            assert process.poll() is None, "Worker exited while idle."
            assert _cpu_seconds(process.pid) - cpu_before < 0.2, "Worker busy-waits while idle."
    finally:
        remaining_output = _stop_worker(process, signum)

    output = startup_output + remaining_output
    assert process.returncode == 0
    assert "Shutdown requested; stopping." in output
    assert "Worker stopped." in output
    assert "Job processing failed" not in output


def test_worker_completes_queued_job(migrated_database_url: URL) -> None:
    engine = create_engine(migrated_database_url, poolclass=pool.NullPool)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        authorization = authorized_investigation_fields(session_factory)
        with session_factory.begin() as session:
            investigation = Investigation(
                **authorization, customer_reference="CUST-1001", problem_description="Imports fail."
            )
            session.add(investigation)
            session.flush()
            job_id = enqueue_job(session, investigation.id).id

        with running_mock_inference_server() as inference:
            process = _start_worker(migrated_database_url, inference.base_url)
            output = ""
            try:
                output = _read_until(process, f"Job completed: job_id={job_id}")
            finally:
                output += _stop_worker(process, signal.SIGTERM)

        with session_factory() as session:
            job = session.get(Job, job_id)
            assert job is not None
            assert job.status == JobStatus.COMPLETED
            completed_investigation = session.get(Investigation, investigation.id)
            assert completed_investigation is not None
            assert completed_investigation.status == InvestigationStatus.COMPLETED
            assert completed_investigation.result is not None
            # Without an MCP server, no tool result was observed, so the application reported
            # insufficient evidence itself and nothing was submitted for validation.
            assert completed_investigation.validation_outcome == "not_required"
        assert not any(
            is_validation_request([ChatMessage(**message) for message in request["messages"]])
            for request in inference.state.requests
        )
    finally:
        engine.dispose()

    assert process.returncode == 0
    assert f"Job claimed: job_id={job_id}" in output
    assert "Job processing failed" not in output
