import threading
import time
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import timedelta

import pytest
from sqlalchemy import Engine, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.investigations import processing
from agentic_technical_intelligence.investigations.cancellation import Cancellation
from agentic_technical_intelligence.investigations.diagnosis import (
    InvestigationOutcome,
    insufficient_evidence_diagnosis,
)
from agentic_technical_intelligence.investigations.job_queue import (
    JobLeaseLostError,
    claim_next_job,
    complete_job,
    fail_job,
    holds_active_lease,
    renew_lease,
)
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
    ValidationOutcome,
)
from agentic_technical_intelligence.investigations.processing import process_next_job
from agentic_technical_intelligence.investigations.tool_execution import ToolCallRejectedError
from agentic_technical_intelligence.investigations.workflow import InvestigationFailedError
from agentic_technical_intelligence.worker import main as worker_main

from .job_helpers import claim, enqueue_investigations, get_job, investigation_status

pytestmark = pytest.mark.integration

SHORT_LEASE_SECONDS = 1.0


def _claim_with_token(
    session_factory: sessionmaker[Session], lease_seconds: float = 30
) -> tuple[int, uuid.UUID]:
    with session_factory.begin() as session:
        job = claim_next_job(session, lease_seconds)
        assert job is not None and job.lease_token is not None
        return job.id, job.lease_token


def _expire_lease(session_factory: sessionmaker[Session], job_id: int) -> None:
    """Simulate time passing until the job's lease has expired."""
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )


def _heartbeat_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("lease-heartbeat-")]


def test_claim_issues_lease(session_factory: sessionmaker[Session]) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)

    _claim_with_token(session_factory, lease_seconds=30)

    job = get_job(session_factory, job_id)
    assert job.lease_token is not None
    assert job.attempts == 1
    assert job.started_at is not None and job.lease_expires_at is not None
    assert job.lease_expires_at - job.started_at == timedelta(seconds=30)


def test_job_with_active_lease_is_not_recovered(session_factory: sessionmaker[Session]) -> None:
    enqueue_investigations(session_factory, 1)
    _claim_with_token(session_factory)

    assert claim(session_factory) is None


def test_crashed_worker_job_is_recovered_after_lease_expires(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    # A worker claims the job and then crashes: it never renews or completes it.
    _, crashed_token = _claim_with_token(session_factory, lease_seconds=SHORT_LEASE_SECONDS)
    assert claim(session_factory) is None

    threading.Event().wait(SHORT_LEASE_SECONDS + 0.5)
    assert process_next_job(session_factory) is True

    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.attempts == 2
    assert job.lease_token is None
    assert investigation_status(session_factory, investigation_id) == InvestigationStatus.COMPLETED
    with pytest.raises(JobLeaseLostError), session_factory.begin() as session:
        complete_job(session, job_id, crashed_token)


def test_recovery_issues_new_token_and_keeps_investigation_running(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    _, first_token = _claim_with_token(session_factory)
    _expire_lease(session_factory, job_id)

    recovered_id, second_token = _claim_with_token(session_factory)

    assert recovered_id == job_id
    assert second_token != first_token
    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.RUNNING
    assert job.attempts == 2
    assert investigation_status(session_factory, investigation_id) == InvestigationStatus.RUNNING


def test_concurrent_workers_recover_each_expired_job_once(
    session_factory: sessionmaker[Session],
) -> None:
    job_ids = enqueue_investigations(session_factory, 20)
    for _ in job_ids:
        _claim_with_token(session_factory)
    for job_id in job_ids:
        _expire_lease(session_factory, job_id)

    worker_count = 8
    recovered_by_worker: list[list[int]] = [[] for _ in range(worker_count)]
    errors: list[BaseException] = []
    start = threading.Barrier(worker_count)

    def recover_until_empty(recovered: list[int]) -> None:
        try:
            start.wait(timeout=10)
            while (job_id := claim(session_factory)) is not None:
                recovered.append(job_id)
        except BaseException as exc:  # Surface failures from worker threads.
            errors.append(exc)

    workers = [
        threading.Thread(target=recover_until_empty, args=(recovered,), daemon=True)
        for recovered in recovered_by_worker
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)

    assert not errors
    assert not any(worker.is_alive() for worker in workers)
    all_recovered = [job_id for recovered in recovered_by_worker for job_id in recovered]
    assert sorted(all_recovered) == job_ids
    assert {get_job(session_factory, job_id).attempts for job_id in job_ids} == {2}


def test_stale_worker_cannot_renew_or_complete_recovered_job(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    _, stale_token = _claim_with_token(session_factory)
    _expire_lease(session_factory, job_id)
    _, current_token = _claim_with_token(session_factory)

    with session_factory.begin() as session:
        assert renew_lease(session, job_id, stale_token) is False
    with pytest.raises(JobLeaseLostError), session_factory.begin() as session:
        complete_job(session, job_id, stale_token)
    assert get_job(session_factory, job_id).lease_token == current_token

    with session_factory.begin() as session:
        complete_job(session, job_id, current_token)
    # The stale worker still cannot overwrite the current owner's result.
    with pytest.raises(JobLeaseLostError), session_factory.begin() as session:
        complete_job(session, job_id, stale_token)
    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.attempts == 2


def test_owner_can_renew_expired_lease_until_it_is_reclaimed(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    _, token = _claim_with_token(session_factory)
    _expire_lease(session_factory, job_id)

    with session_factory.begin() as session:
        assert renew_lease(session, job_id, token) is True

    assert claim(session_factory) is None
    assert get_job(session_factory, job_id).lease_token == token


def test_active_lease_is_held_only_while_running_unexpired_under_the_token(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    _, token = _claim_with_token(session_factory)

    def held(lease_token: uuid.UUID = token) -> bool:
        with session_factory() as session:
            return holds_active_lease(session, job_id, lease_token)

    assert held() is True
    assert held(uuid.uuid4()) is False
    _expire_lease(session_factory, job_id)
    assert held() is False
    with session_factory.begin() as session:
        assert renew_lease(session, job_id, token) is True
    assert held() is True
    with session_factory.begin() as session:
        fail_job(session, job_id, token)
    assert held() is False


def test_heartbeat_keeps_lease_during_long_execution(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    claims_during_execution: list[int | None] = []

    def long_handler(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # Runs for well over the lease duration while other workers try to recover the job.
        for _ in range(5):
            threading.Event().wait(SHORT_LEASE_SECONDS / 2)
            claims_during_execution.append(claim(session_factory))
        return InvestigationOutcome("test result")

    assert process_next_job(session_factory, long_handler, SHORT_LEASE_SECONDS) is True

    assert claims_during_execution == [None] * 5
    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.attempts == 1
    assert _heartbeat_threads() == []


def test_worker_that_loses_lease_during_execution_discards_result(
    session_factory: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    tokens: list[uuid.UUID] = []

    def handler_that_stalls(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # While this worker stalls, its lease expires and another worker recovers the job.
        _expire_lease(session_factory, job_id)
        tokens.append(_claim_with_token(session_factory)[1])
        threading.Event().wait(SHORT_LEASE_SECONDS)
        return InvestigationOutcome("test result")

    assert process_next_job(session_factory, handler_that_stalls, SHORT_LEASE_SECONDS) is True

    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.RUNNING
    assert job.lease_token == tokens[0]
    assert job.attempts == 2
    assert "Lease lost; another worker may now own the job: job_id=" in caplog.text
    assert "Job result discarded; another worker owns the job" in caplog.text


def test_stalled_renewal_does_not_block_or_complete_and_stays_fenced(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    renewal_started = threading.Event()
    release_renewal = threading.Event()
    late_renewal_outcomes: list[object] = []
    original_tokens: list[uuid.UUID | None] = []
    real_renew_lease = renew_lease

    def stalled_renew_lease(
        session: Session, job_id: int, lease_token: uuid.UUID, lease_seconds: float
    ) -> bool:
        # Simulates stalled database communication that no server-side timeout ends.
        renewal_started.set()
        release_renewal.wait(timeout=30)
        try:
            result = real_renew_lease(session, job_id, lease_token, lease_seconds)
        except Exception as exc:
            # PostgreSQL may already have ended the idle transaction, so the renewal fails.
            late_renewal_outcomes.append(exc)
            raise
        late_renewal_outcomes.append(result)
        return result

    def handler(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        original_tokens.append(get_job(session_factory, job_id).lease_token)
        assert renewal_started.wait(timeout=10)
        return InvestigationOutcome("test result")

    monkeypatch.setattr(processing, "renew_lease", stalled_renew_lease)
    try:
        started = time.monotonic()
        assert process_next_job(session_factory, handler, SHORT_LEASE_SECONDS) is True
        elapsed = time.monotonic() - started

        assert elapsed < 5, f"Processing waited {elapsed:.1f}s for a stalled heartbeat."
        job = get_job(session_factory, job_id)
        assert job.status == JobStatus.RUNNING, "An unresolved lease must not be completed."
        assert "Lease heartbeat did not stop; treating lease as lost" in caplog.text
        assert "Job result discarded; another worker owns the job" in caplog.text

        # The job is recovered by another worker; then the stalled renewal finally goes through.
        _expire_lease(session_factory, job_id)
        _, current_token = _claim_with_token(session_factory)
    finally:
        release_renewal.set()
        for thread in _heartbeat_threads():
            thread.join(timeout=10)

    assert _heartbeat_threads() == []
    # The late renewal either fails or is fenced by its stale token; it never renews.
    assert len(late_renewal_outcomes) == 1
    assert late_renewal_outcomes[0] is not True
    [original_token] = original_tokens
    job = get_job(session_factory, job_id)
    assert original_token is not None
    assert job.lease_token == current_token
    assert current_token != original_token
    assert job.status == JobStatus.RUNNING
    assert job.attempts == 2


def test_renewal_blocked_by_row_lock_is_cancelled_by_timeout(
    engine: Engine, session_factory: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)

    def handler_while_job_row_is_locked(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # Another transaction holds the job row lock for several heartbeat intervals.
        with engine.begin() as locker:
            locker.execute(select(Job.id).where(Job.id == job_id).with_for_update())
            threading.Event().wait(SHORT_LEASE_SECONDS * 1.2)
        threading.Event().wait(SHORT_LEASE_SECONDS * 0.8)
        return InvestigationOutcome("test result")

    started = time.monotonic()
    assert (
        process_next_job(session_factory, handler_while_job_row_is_locked, SHORT_LEASE_SECONDS)
        is True
    )
    elapsed = time.monotonic() - started

    assert elapsed < SHORT_LEASE_SECONDS * 2 + 2
    assert "Lease renewal failed" in caplog.text
    assert "canceling statement due to statement timeout" in caplog.text
    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.attempts == 1
    assert _heartbeat_threads() == []


def test_failed_handler_leaves_job_recoverable(session_factory: sessionmaker[Session]) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)

    def failing_handler(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        raise RuntimeError("investigation failed")

    with pytest.raises(RuntimeError, match="investigation failed"):
        process_next_job(session_factory, failing_handler)

    assert _heartbeat_threads() == []
    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.RUNNING
    assert claim(session_factory) is None
    _expire_lease(session_factory, job_id)
    assert claim(session_factory) == job_id
    assert get_job(session_factory, job_id).attempts == 2


def _cooperative_handler(executing: threading.Event, canceled: list[str]) -> processing.JobHandler:
    """Return a long-running handler that stops when cancellation is requested."""

    def handler(
        _job_id: int, _investigation_id: uuid.UUID, cancellation: Cancellation
    ) -> InvestigationOutcome:
        executing.set()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            reason = cancellation.reason()
            if reason is not None:
                canceled.append(reason)
                cancellation.raise_if_canceled()
            threading.Event().wait(0.05)
        return InvestigationOutcome("test result")

    return handler


def test_graceful_shutdown_cancels_current_job_and_leaves_it_to_recovery(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_ids = enqueue_investigations(session_factory, 2)
    shutdown = worker_main.ShutdownFlag()
    executing = threading.Event()
    canceled: list[str] = []
    handler = _cooperative_handler(executing, canceled)

    monkeypatch.setattr(
        worker_main,
        "process_next_job",
        lambda factory, **options: process_next_job(factory, handler, **options),
    )
    worker = threading.Thread(
        target=worker_main.run,
        args=(session_factory, shutdown, 60, SHORT_LEASE_SECONDS),
        daemon=True,
    )
    worker.start()
    try:
        assert executing.wait(timeout=10)
        claimed_token = get_job(session_factory, job_ids[0]).lease_token
        shutdown.set()  # A shutdown signal arrives while the first job executes.
        stopping = time.monotonic()
        worker.join(timeout=15)
        assert not worker.is_alive(), "Worker did not stop after canceling its job."
        assert time.monotonic() - stopping < 5
    finally:
        shutdown.set()

    assert canceled == ["worker shutdown"]
    first, second = (get_job(session_factory, job_id) for job_id in job_ids)
    # Neither completed nor failed: the job keeps its lease until it expires.
    assert (first.status, first.lease_token) == (JobStatus.RUNNING, claimed_token)
    assert investigation_status(session_factory, first.investigation_id) == (
        InvestigationStatus.RUNNING
    )
    assert second.status == JobStatus.QUEUED
    assert "Job execution canceled; leaving the job to recovery" in caplog.text
    assert "reason=worker shutdown" in caplog.text
    assert _heartbeat_threads() == []
    # Once the lease expires, another worker recovers the job.
    _expire_lease(session_factory, job_ids[0])
    assert claim(session_factory) == job_ids[0]


def test_lease_loss_cancels_long_running_handler_without_affecting_the_new_owner(
    session_factory: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    executing = threading.Event()
    canceled: list[str] = []
    cooperative = _cooperative_handler(executing, canceled)
    tokens: list[uuid.UUID] = []

    def handler(
        job: int, investigation_id: uuid.UUID, cancellation: Cancellation
    ) -> InvestigationOutcome:
        # While this worker runs, its lease expires and another worker recovers the job.
        _expire_lease(session_factory, job_id)
        tokens.append(_claim_with_token(session_factory)[1])
        return cooperative(job, investigation_id, cancellation)

    started = time.monotonic()
    assert process_next_job(session_factory, handler, SHORT_LEASE_SECONDS) is True

    # The heartbeat found the lease lost within about one interval, well before the
    # handler's own 30-second run time.
    assert time.monotonic() - started < 5
    assert canceled == ["lease lost"]
    job = get_job(session_factory, job_id)
    assert (job.status, job.lease_token) == (JobStatus.RUNNING, tokens[0])
    assert "reason=lease lost" in caplog.text
    assert "Job result discarded" not in caplog.text
    assert _heartbeat_threads() == []


def test_database_rejects_running_job_without_lease(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    _claim_with_token(session_factory)

    with pytest.raises(IntegrityError, match="ck_jobs_lease"), session_factory.begin() as session:
        session.execute(update(Job).where(Job.id == job_id).values(lease_token=None))


class _RecordedInterruptions:
    """An interruption watch whose watch never reports, as if stalled; only ``recorded`` decides."""

    def __init__(self) -> None:
        self.attempts: set[tuple[int, int]] = set()
        self.checked_in_finishing_transaction: list[bool] = []

    @contextmanager
    def watch(
        self, _factory: sessionmaker[Session], _job_id: int, _lease_token: uuid.UUID
    ) -> Generator[Callable[[], bool]]:
        yield lambda: False

    def recorded(self, session: Session, job_id: int, attempt: int) -> bool:
        # The finishing transaction has already locked the job row by its fenced update.
        locked = session.scalar(
            text(
                "SELECT count(*) FROM pg_locks WHERE locktype = 'transactionid'"
                " AND pid = pg_backend_pid() AND mode = 'ExclusiveLock'"
            )
        )
        self.checked_in_finishing_transaction.append(bool(locked))
        return (job_id, attempt) in self.attempts

    def as_watch(self) -> processing.InterruptionWatch:
        return processing.InterruptionWatch(watch=self.watch, recorded=self.recorded)


def _finish(outcome: str) -> InvestigationOutcome:
    """Return the handler's outcome, or raise the exception that fails the investigation."""
    if outcome == "failed":
        raise ToolCallRejectedError("denied")
    if outcome == "unsuccessful_validation":
        raise InvestigationFailedError("diagnosis_failed", ValidationOutcome.UNSUCCESSFUL)
    # An accepted outcome describes a diagnosis; this one cites no evidence, so it is storable.
    diagnosis = insufficient_evidence_diagnosis({}, "the model found no further evidence")
    return InvestigationOutcome(
        "test result", diagnosis, validation_outcome=ValidationOutcome.ACCEPTED
    )


def _validation_outcome(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> str | None:
    with session_factory() as session:
        return session.scalar(
            select(Investigation.validation_outcome).where(Investigation.id == investigation_id)
        )


FINISHED_OUTCOMES = ["completed", "failed", "unsuccessful_validation"]


@pytest.mark.parametrize("outcome", FINISHED_OUTCOMES)
def test_interruption_recorded_but_unseen_by_the_watch_still_stops_the_attempt(
    session_factory: sessionmaker[Session], caplog: pytest.LogCaptureFixture, outcome: str
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    interruptions = _RecordedInterruptions()

    def handler(
        job: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # Recorded after the handler's last cancellation check, or by a check whose response
        # the worker never received.
        interruptions.attempts.add((job, 1))
        return _finish(outcome)

    assert process_next_job(session_factory, handler, interruption_watch=interruptions.as_watch())

    job = get_job(session_factory, job_id)
    assert (job.status, job.attempts) == (JobStatus.RUNNING, 1)
    assert job.lease_token is not None
    assert investigation_status(session_factory, job.investigation_id) == (
        InvestigationStatus.RUNNING
    )
    assert _validation_outcome(session_factory, job.investigation_id) is None
    assert interruptions.checked_in_finishing_transaction == [True]
    assert "reason=interruption requested" in caplog.text
    _expire_lease(session_factory, job_id)
    assert claim(session_factory) == job_id


@pytest.mark.parametrize("outcome", FINISHED_OUTCOMES)
def test_stalled_watch_without_a_recorded_interruption_does_not_suppress_finishing(
    session_factory: sessionmaker[Session], outcome: str
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    # Another job's interruption, or another attempt's, never affects this attempt.
    interruptions = _RecordedInterruptions()
    interruptions.attempts.update({(job_id + 1, 1), (job_id, 2)})

    def handler(
        _job: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        return _finish(outcome)

    assert process_next_job(session_factory, handler, interruption_watch=interruptions.as_watch())

    expected = JobStatus.COMPLETED if outcome == "completed" else JobStatus.FAILED
    job = get_job(session_factory, job_id)
    assert (job.status, job.lease_token) == (expected, None)
    validation_outcomes = {
        "completed": "accepted",
        "failed": None,
        "unsuccessful_validation": "unsuccessful",
    }
    assert (
        _validation_outcome(session_factory, job.investigation_id) == validation_outcomes[outcome]
    )
