import threading
import uuid
from typing import cast

import pytest
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.demo import worker_recovery
from agentic_technical_intelligence.demo.models import WorkerInterruption
from agentic_technical_intelligence.demo.worker_recovery import (
    RecoveryPhase,
    watch_for_interruption,
)
from agentic_technical_intelligence.investigations.models import (
    InvestigationStatus,
    Job,
    JobStatus,
)

UNUSED_SESSION_FACTORY = cast(sessionmaker[Session], None)
TOKEN = uuid.uuid4()


@pytest.fixture(autouse=True)
def _fast_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_recovery, "INTERRUPTION_CHECK_SECONDS", 0.01)
    monkeypatch.setattr(worker_recovery, "WATCH_STOP_TIMEOUT_SECONDS", 0.1)


def _watch_threads() -> list[threading.Thread]:
    return [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("demo-interruption-watch-")
    ]


def test_watch_reports_a_recorded_interruption(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(
        _factory: object, job_id: int, lease_token: uuid.UUID, _stopped: threading.Event
    ) -> bool:
        assert (job_id, lease_token) == (7, TOKEN)
        return True

    monkeypatch.setattr(worker_recovery, "_check", check)

    with watch_for_interruption(UNUSED_SESSION_FACTORY, 7, TOKEN) as interrupted:
        for _ in range(500):
            if interrupted():
                break
            threading.Event().wait(0.01)
        assert interrupted()


def test_watch_repeats_a_check_whose_commit_response_was_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The first check committed, but its response was lost; the repeated check is idempotent.
    results = iter([ConnectionError("server closed the connection"), True])

    def check(
        _factory: object, _job_id: int, _lease_token: uuid.UUID, _stopped: threading.Event
    ) -> bool:
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(worker_recovery, "_check", check)

    with watch_for_interruption(UNUSED_SESSION_FACTORY, 7, TOKEN) as interrupted:
        for _ in range(500):
            if interrupted():
                break
            threading.Event().wait(0.01)
    assert interrupted()


def test_watch_without_a_request_reports_no_interruption(monkeypatch: pytest.MonkeyPatch) -> None:
    checked = threading.Event()

    def check(
        _factory: object, _job_id: int, _lease_token: uuid.UUID, _stopped: threading.Event
    ) -> bool:
        checked.set()
        return False

    monkeypatch.setattr(worker_recovery, "_check", check)

    with watch_for_interruption(UNUSED_SESSION_FACTORY, 7, TOKEN) as interrupted:
        assert checked.wait(timeout=5)
    assert not interrupted()
    assert _watch_threads() == []


def test_stalled_watch_neither_blocks_nor_reports_an_interruption(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    stalled = threading.Event()
    release = threading.Event()
    stopped_seen: list[bool] = []

    def check(
        _factory: object, _job_id: int, _lease_token: uuid.UUID, stopped: threading.Event
    ) -> bool:
        stalled.set()
        release.wait(timeout=5)
        # A late check sees that the watch stopped, so it records nothing.
        stopped_seen.append(stopped.is_set())
        return False

    monkeypatch.setattr(worker_recovery, "_check", check)

    try:
        with watch_for_interruption(UNUSED_SESSION_FACTORY, 7, TOKEN) as interrupted:
            assert stalled.wait(timeout=5)
    finally:
        release.set()

    # The attempt is free to finish; the finishing transaction decides.
    assert not interrupted()
    assert "Demo interruption check still running after the attempt ended" in caplog.text
    # The thread ends on its own once its check returns, and checks no more.
    for thread in _watch_threads():
        thread.join(timeout=5)
    assert _watch_threads() == []
    assert stopped_seen == [True]


def test_stalled_checks_across_consecutive_jobs_hold_at_most_one_thread(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Every check stalls until released, as one blocked on database I/O would.
    release = threading.Event()
    started: list[int] = []
    most_threads = 0

    def check(
        _factory: object, job_id: int, _lease_token: uuid.UUID, _stopped: threading.Event
    ) -> bool:
        started.append(job_id)
        release.wait(timeout=5)
        return False

    monkeypatch.setattr(worker_recovery, "_check", check)

    try:
        for job_id in range(1, 6):
            with watch_for_interruption(UNUSED_SESSION_FACTORY, job_id, TOKEN) as interrupted:
                # Many check intervals pass while each job runs.
                threading.Event().wait(0.1)
                most_threads = max(most_threads, len(_watch_threads()))
            assert not interrupted()
    finally:
        release.set()

    # Only the first job's check ran; later jobs skipped theirs while it stalled.
    assert started == [1]
    # The stalled watch and the current job's watch at most.
    assert most_threads <= 2
    assert "Demo interruption check skipped; an earlier check is still running" in caplog.text
    for thread in _watch_threads():
        thread.join(timeout=5)
    assert _watch_threads() == []


def test_watch_checks_again_once_a_stalled_check_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    stalled = threading.Event()
    release = threading.Event()

    def check(
        _factory: object, job_id: int, _lease_token: uuid.UUID, _stopped: threading.Event
    ) -> bool:
        if job_id == 1:
            stalled.set()
            release.wait(timeout=5)
            return False
        return True

    monkeypatch.setattr(worker_recovery, "_check", check)

    try:
        with watch_for_interruption(UNUSED_SESSION_FACTORY, 1, TOKEN):
            assert stalled.wait(timeout=5)
        with watch_for_interruption(UNUSED_SESSION_FACTORY, 2, TOKEN) as interrupted:
            threading.Event().wait(0.1)
            assert not interrupted()
            release.set()
            for _ in range(500):
                if interrupted():
                    break
                threading.Event().wait(0.01)
            assert interrupted()
    finally:
        release.set()


@pytest.mark.parametrize(
    ("requested", "interrupted", "job_status", "attempts", "investigation", "phase"),
    [
        (1, None, JobStatus.RUNNING, 1, InvestigationStatus.RUNNING, RecoveryPhase.REQUESTED),
        (1, None, JobStatus.RUNNING, 2, InvestigationStatus.RUNNING, "not_interrupted"),
        (1, None, JobStatus.COMPLETED, 1, InvestigationStatus.COMPLETED, "not_interrupted"),
        (1, None, JobStatus.FAILED, 1, InvestigationStatus.FAILED, "not_interrupted"),
        (1, 1, JobStatus.RUNNING, 1, InvestigationStatus.RUNNING, RecoveryPhase.INTERRUPTED),
        (1, 1, JobStatus.RUNNING, 2, InvestigationStatus.RUNNING, RecoveryPhase.RECLAIMED),
        (1, 1, JobStatus.RUNNING, 3, InvestigationStatus.RUNNING, RecoveryPhase.RECLAIMED),
        (1, 1, JobStatus.COMPLETED, 2, InvestigationStatus.COMPLETED, RecoveryPhase.RECOVERED),
        (1, 1, JobStatus.FAILED, 2, InvestigationStatus.FAILED, RecoveryPhase.RECOVERY_FAILED),
    ],
)
def test_recovery_phase_reports_only_what_persisted_state_proves(
    requested: int,
    interrupted: int | None,
    job_status: JobStatus,
    attempts: int,
    investigation: InvestigationStatus,
    phase: str,
) -> None:
    interruption = WorkerInterruption(requested_attempt=requested, interrupted_attempt=interrupted)
    job = Job(status=job_status, attempts=attempts)

    assert worker_recovery._phase(interruption, job, investigation) == phase
