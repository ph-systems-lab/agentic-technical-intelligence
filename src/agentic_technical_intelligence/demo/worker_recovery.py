"""Controlled worker interruption for the Worker Recovery demonstration.

A demo operator asks to interrupt the worker executing one of the operator's
own investigations. The request is accepted only at a verified processing
point: the investigation is running, a worker holds its job under an active
lease, and the investigation has stored evidence, so a checkpoint has already
committed. The request is stored in PostgreSQL for the job's current attempt;
the API never signals or stops a process.

Workers with Demo Mode enabled watch their running job with
``DEMO_INTERRUPTION_WATCH``. The worker executing the requested attempt
records the interruption under the same fence as checkpoint writes: it
share-locks the job row and checks its lease token, so the interruption is
recorded only by the current owner, never once the job has been reclaimed or
finished, and never for a later attempt. The worker then cancels execution as
a worker shutdown does: the workflow stops before its next step or aborts its
active inference request or tool call, and the lease heartbeat stops. The
transaction that would complete or fail the job checks for a recorded
interruption after locking the job row, so an interrupted attempt never
finishes the job, even if the worker's watch missed the interruption.
Recovery then uses the job queue unchanged: the lease expires, a worker
reclaims the job with a new lease token and attempt, and the workflow resumes
from its last checkpoint. Nothing about recovery is simulated.

Isolation limitation: workers are shared, so demo investigations run on the
same workers as other investigations. An interruption only stops one attempt
of one job; the worker process keeps running and continues with other queued
jobs. Each investigation can be interrupted once, which bounds repeated
demonstrations to one lease period of delay per investigation.
"""

import logging
import threading
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from sqlalchemy import exists, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.demo.models import WorkerInterruption
from agentic_technical_intelligence.investigations.models import (
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)
from agentic_technical_intelligence.investigations.processing import InterruptionWatch

logger = logging.getLogger(__name__)

# How often a worker checks for a request to interrupt its running job.
INTERRUPTION_CHECK_SECONDS = 1.0

# PostgreSQL's statement and idle-in-transaction timeouts for one check, so a check cannot hold
# the job row, or wait for it, for long. A check that times out is retried at the next interval.
CHECK_TIMEOUT_MS = 1000

# How long stopping a watch waits for a check in progress. A check still running afterwards
# finishes on its own; whether it recorded the interruption is decided when the job finishes.
WATCH_STOP_TIMEOUT_SECONDS = 2.0

# Held by the one check that may run at a time in a worker process. Client-side database I/O
# and pool checkout are not bounded by PostgreSQL's timeouts, so a check can stall past its
# watch. Watches skip their checks while it is held, so stalled checks cannot accumulate
# threads or pooled connections across consecutive jobs and starve lease renewals.
_CHECK_SLOT = threading.Lock()


class InterruptionRejectedError(Exception):
    """Raised when an investigation cannot be interrupted now.

    Attributes:
        reason: Why, in words safe to show the demo operator.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class RecoveryPhase(StrEnum):
    """Where a demonstration's interruption and recovery stand.

    Each phase is derived only from persisted job and investigation state.
    """

    # Requested; the requested attempt is still the job's current attempt and has not
    # recorded the interruption.
    REQUESTED = "requested"
    # The requested attempt ended without being interrupted: the job finished or was
    # reclaimed first. Final.
    NOT_INTERRUPTED = "not_interrupted"
    # The interrupted attempt is still the job's latest: its lease has not been reclaimed.
    INTERRUPTED = "interrupted"
    # A later attempt has claimed the job and it is running. It may still fail or be
    # interrupted again, for example by a worker shutdown, so recovery is not yet proven.
    RECLAIMED = "reclaimed"
    # A later attempt completed the investigation. Final.
    RECOVERED = "recovered"
    # A later attempt failed the investigation, for example because the operator's
    # customer access was revoked or no valid diagnosis was produced. Final.
    RECOVERY_FAILED = "recovery_failed"


@dataclass(frozen=True)
class RecoveryState:
    """The persisted state of a demonstration's interruption and recovery.

    Attributes:
        investigation_id: The interrupted investigation.
        investigation_status: The investigation's current status.
        phase: Where the interruption and recovery stand.
        requested_at: When the demo operator requested the interruption.
        requested_attempt: The job's execution attempt the request applies to.
        interrupted_at: When the requested attempt recorded the interruption, if it has.
        interrupted_attempt: The attempt that was interrupted, if any.
        current_attempt: The job's latest execution attempt.
        lease_expires_at: When the job's current lease expires, while it runs.
    """

    investigation_id: uuid.UUID
    investigation_status: InvestigationStatus
    phase: RecoveryPhase
    requested_at: datetime
    requested_attempt: int
    interrupted_at: datetime | None
    interrupted_attempt: int | None
    current_attempt: int
    lease_expires_at: datetime | None


def request_interruption(
    session: Session, investigation: Investigation, engineer_id: uuid.UUID
) -> None:
    """Request that the worker executing an investigation be interrupted.

    The caller must have checked that the engineer is a demo operator who may
    use this investigation. Runs in the caller's transaction, without committing.

    Args:
        session: The session whose transaction stores the request.
        investigation: The investigation to interrupt.
        engineer_id: The demo operator requesting the interruption.

    Raises:
        InterruptionRejectedError: If the investigation is not running, no
            worker holds its job under an active lease, it has no stored
            evidence yet, or it was already interrupted.
    """
    if investigation.status is not InvestigationStatus.RUNNING:
        raise InterruptionRejectedError("The investigation is not running.")
    job = session.scalars(
        select(Job).where(
            Job.investigation_id == investigation.id,
            Job.status == JobStatus.RUNNING,
            Job.lease_expires_at > func.now(),
        )
    ).one_or_none()
    if job is None:
        raise InterruptionRejectedError("No worker is executing the investigation.")
    has_evidence = session.scalar(
        select(
            exists().where(
                EvidenceRecord.investigation_id == investigation.id,
                EvidenceRecord.customer_id == investigation.customer_id,
            )
        )
    )
    if not has_evidence:
        raise InterruptionRejectedError("The investigation has not stored evidence yet.")
    stored = session.execute(
        insert(WorkerInterruption)
        .values(
            investigation_id=investigation.id,
            job_id=job.id,
            requested_by_engineer_id=engineer_id,
            requested_attempt=job.attempts,
        )
        .on_conflict_do_nothing(index_elements=[WorkerInterruption.investigation_id])
        .returning(WorkerInterruption.investigation_id)
    ).one_or_none()
    if stored is None:
        raise InterruptionRejectedError("The investigation was already interrupted.")
    logger.info(
        "Worker interruption requested: investigation_id=%s job_id=%s attempt=%s engineer_id=%s",
        investigation.id,
        job.id,
        job.attempts,
        engineer_id,
    )


def _locked_attempt(session: Session, job_id: int, lease_token: uuid.UUID) -> int | None:
    # Share-locks the job row until the transaction ends, as checkpoint writes do. Claiming
    # skips locked rows and finishing a job waits for the lock, so the job is neither
    # reclaimed nor finished between this check and recording the interruption.
    return session.scalar(
        select(Job.attempts)
        .where(Job.id == job_id, Job.status == JobStatus.RUNNING, Job.lease_token == lease_token)
        .with_for_update(read=True)
    )


def interruption_recorded(session: Session, job_id: int, attempt: int) -> bool:
    """Return whether an interruption was recorded for an attempt of a job.

    Args:
        session: The database session.
        job_id: The job.
        attempt: The job's execution attempt.

    Returns:
        ``True`` if the attempt recorded an interruption.
    """
    return bool(
        session.scalar(
            select(
                exists().where(
                    WorkerInterruption.job_id == job_id,
                    WorkerInterruption.interrupted_attempt == attempt,
                )
            )
        )
    )


def acknowledge_interruption(
    session: Session,
    job_id: int,
    lease_token: uuid.UUID,
    executing: Callable[[], bool] = lambda: True,
) -> bool:
    """Record a requested interruption of the caller's attempt, if there is one.

    Only the job's current owner can record it: the job row is share-locked
    and must be running under ``lease_token``. Only a request for the attempt
    that token belongs to is recorded. Acknowledging the same attempt again
    returns ``True`` without changing anything, so a check whose commit
    succeeded but whose response was lost can be repeated. Runs in the
    caller's transaction, without committing.

    Args:
        session: The session whose transaction records the interruption.
        job_id: The job the caller executes.
        lease_token: The token issued when the caller claimed the job.
        executing: Whether the caller is still executing the attempt, checked
            once the job row is locked; nothing is recorded otherwise.

    Returns:
        ``True`` if an interruption is recorded for the caller's attempt, so
        the caller must stop executing the job.
    """
    attempt = _locked_attempt(session, job_id, lease_token)
    if attempt is None:
        return False
    if interruption_recorded(session, job_id, attempt):
        return True
    if not executing():
        return False
    recorded = session.execute(
        update(WorkerInterruption)
        .where(
            WorkerInterruption.job_id == job_id,
            WorkerInterruption.requested_attempt == attempt,
            WorkerInterruption.interrupted_at.is_(None),
        )
        .values(interrupted_at=func.now(), interrupted_attempt=attempt)
        .returning(WorkerInterruption.investigation_id)
    ).one_or_none()
    if recorded is None:
        return False
    logger.warning(
        "Demo worker interruption recorded; leaving the job to lease recovery:"
        " investigation_id=%s job_id=%s attempt=%s",
        recorded.investigation_id,
        job_id,
        attempt,
    )
    return True


def _check(
    session_factory: sessionmaker[Session],
    job_id: int,
    lease_token: uuid.UUID,
    stopped: threading.Event,
) -> bool:
    timeout = str(CHECK_TIMEOUT_MS)
    with session_factory.begin() as session:
        # Both settings last for this transaction only.
        session.execute(
            text(
                "SELECT set_config('statement_timeout', :timeout, true), "
                "set_config('idle_in_transaction_session_timeout', :timeout, true)"
            ),
            {"timeout": timeout},
        )
        return acknowledge_interruption(
            session, job_id, lease_token, executing=lambda: not stopped.is_set()
        )


def _watch_until_stopped(
    session_factory: sessionmaker[Session],
    job_id: int,
    lease_token: uuid.UUID,
    stopped: threading.Event,
    interrupted: threading.Event,
) -> None:
    skip_logged = False
    while not stopped.wait(INTERRUPTION_CHECK_SECONDS):
        if not _CHECK_SLOT.acquire(blocking=False):
            if not skip_logged:
                logger.warning(
                    "Demo interruption check skipped; an earlier check is still running: job_id=%s",
                    job_id,
                )
                skip_logged = True
            continue
        try:
            if _check(session_factory, job_id, lease_token, stopped):
                interrupted.set()
                return
        except Exception:
            # A transient database error, or a lost commit response; the next check repeats
            # it, and acknowledging the same attempt again is safe.
            logger.exception("Demo interruption check failed: job_id=%s", job_id)
        finally:
            _CHECK_SLOT.release()


@contextmanager
def watch_for_interruption(
    session_factory: sessionmaker[Session], job_id: int, lease_token: uuid.UUID
) -> Generator[Callable[[], bool]]:
    """Watch for a demo request to interrupt a job's current attempt.

    A background thread checks every ``INTERRUPTION_CHECK_SECONDS``, each time
    in one short transaction bounded by ``CHECK_TIMEOUT_MS``, and records a
    pending interruption through ``acknowledge_interruption``. On exit, it
    stops checking and waits at most ``WATCH_STOP_TIMEOUT_SECONDS`` for a check
    in progress. A check that outlasts that wait never changes the outcome: it
    records nothing once the watch has stopped, and the transaction finishing
    the job decides whether an interruption was recorded. The thread then ends
    on its own, returning its connection to the pool.

    At most one check runs at a time in the process. While one is still
    running, for example a check stalled past an earlier watch, this watch
    skips its checks, so stalled checks hold at most one thread and one
    connection beyond the current watch's thread. Polling resumes on the
    next interval after the slot clears, provided the attempt is still running.
    If the attempt ends first, an unrecorded request may go unacknowledged.

    Args:
        session_factory: Creates the sessions used for each check.
        job_id: The job being executed.
        lease_token: The token issued when the worker claimed the job.

    Yields:
        Whether this watch saw the interruption recorded; cheap, thread-safe,
        and non-blocking.
    """
    stopped = threading.Event()
    interrupted = threading.Event()
    watch = threading.Thread(
        target=_watch_until_stopped,
        args=(session_factory, job_id, lease_token, stopped, interrupted),
        name=f"demo-interruption-watch-{job_id}",
        daemon=True,
    )
    watch.start()
    try:
        yield interrupted.is_set
    finally:
        stopped.set()
        watch.join(timeout=WATCH_STOP_TIMEOUT_SECONDS)
        if watch.is_alive():
            logger.warning(
                "Demo interruption check still running after the attempt ended; it will stop on"
                " its own: job_id=%s",
                job_id,
            )


# The interruption watch of workers with Demo Mode enabled.
DEMO_INTERRUPTION_WATCH = InterruptionWatch(
    watch=watch_for_interruption, recorded=interruption_recorded
)


def _phase(
    interruption: WorkerInterruption, job: Job, investigation_status: InvestigationStatus
) -> RecoveryPhase:
    interrupted_attempt = interruption.interrupted_attempt
    if interrupted_attempt is None:
        if job.status is JobStatus.RUNNING and job.attempts == interruption.requested_attempt:
            return RecoveryPhase.REQUESTED
        return RecoveryPhase.NOT_INTERRUPTED
    if job.attempts == interrupted_attempt:
        # An interrupted attempt never finishes the job, so the job is still running.
        return RecoveryPhase.INTERRUPTED
    if job.status is JobStatus.RUNNING:
        return RecoveryPhase.RECLAIMED
    if job.status is JobStatus.COMPLETED and investigation_status is InvestigationStatus.COMPLETED:
        return RecoveryPhase.RECOVERED
    return RecoveryPhase.RECOVERY_FAILED


def read_recovery_state(session: Session, investigation: Investigation) -> RecoveryState | None:
    """Read the persisted state of an investigation's interruption and recovery.

    The caller must have checked that the engineer may use this investigation.

    Args:
        session: The database session.
        investigation: The investigation.

    Returns:
        The state, or ``None`` if no interruption was requested for the investigation.
    """
    row = session.execute(
        select(WorkerInterruption, Job, Investigation.status)
        .join(Job, Job.id == WorkerInterruption.job_id)
        .join(Investigation, Investigation.id == WorkerInterruption.investigation_id)
        .where(
            WorkerInterruption.investigation_id == investigation.id,
            Investigation.customer_id == investigation.customer_id,
        )
    ).one_or_none()
    if row is None:
        return None
    interruption, job, investigation_status = row
    return RecoveryState(
        investigation_id=interruption.investigation_id,
        investigation_status=investigation_status,
        phase=_phase(interruption, job, investigation_status),
        requested_at=interruption.requested_at,
        requested_attempt=interruption.requested_attempt,
        interrupted_at=interruption.interrupted_at,
        interrupted_attempt=interruption.interrupted_attempt,
        current_attempt=job.attempts,
        lease_expires_at=job.lease_expires_at,
    )
