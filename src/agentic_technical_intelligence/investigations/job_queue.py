"""PostgreSQL-backed FIFO job queue for investigations.

These functions run inside the caller's transaction and never commit, so
callers can combine them with other changes atomically.
"""

import logging
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import ColumnElement, and_, func, or_, select, update
from sqlalchemy.orm import Session

from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)

logger = logging.getLogger(__name__)

# How long a claimed job stays owned by its worker without a lease renewal.
LEASE_DURATION_SECONDS = 30.0

# The shortest supported lease. At one second, checkpoint transactions may still
# last 166 ms, about 40 times the slowest measured checkpoint write, and every
# derived timeout keeps its ordering after rounding to whole milliseconds. Shorter
# leases leave timeouts within reach of ordinary database latency.
MIN_LEASE_DURATION_SECONDS = 1.0

# PostgreSQL's millisecond timeout settings (statement_timeout,
# idle_in_transaction_session_timeout, transaction_timeout) are signed 32-bit integers.
POSTGRESQL_MAX_TIMEOUT_MS = 2_147_483_647

# The longest supported lease: the longest whose largest derived setting, the
# heartbeat timeout of a third of the lease in whole milliseconds, still fits
# (about 74.6 days).
MAX_LEASE_DURATION_SECONDS = (3 * POSTGRESQL_MAX_TIMEOUT_MS + 2) / 1000


class LeaseConfigurationError(ValueError):
    """Raised for a lease duration whose derived timeouts cannot be honored."""


@dataclass(frozen=True)
class LeaseTimings:
    """The timing of a job lease and the PostgreSQL timeouts derived from it.

    Heartbeats renew the lease every third of its duration. A renewal may take
    at most one heartbeat interval, and a checkpoint transaction, which holds
    the job row a renewal may wait for, at most half of one. So a renewal
    blocked by a checkpoint write still succeeds within its own limit, and
    three renewal attempts fit in one lease.

    Attributes:
        lease_seconds: How long the lease lasts without renewal.
        heartbeat_interval_seconds: How often the lease is renewed.
        heartbeat_timeout_ms: PostgreSQL's statement and idle-in-transaction
            timeouts for a lease renewal.
        checkpoint_transaction_timeout_ms: PostgreSQL's ``transaction_timeout``
            for the job's checkpoint connection.
    """

    lease_seconds: float
    heartbeat_interval_seconds: float
    heartbeat_timeout_ms: int
    checkpoint_transaction_timeout_ms: int


def lease_timings(lease_seconds: float) -> LeaseTimings:
    """Return the timeouts derived from a lease duration, after validating it.

    The PostgreSQL timeouts are the whole milliseconds the database will
    enforce, and are checked as such, after rounding.

    Args:
        lease_seconds: The lease duration.

    Returns:
        The lease's timings.

    Raises:
        LeaseConfigurationError: If the lease is not a finite number from
            ``MIN_LEASE_DURATION_SECONDS`` to ``MAX_LEASE_DURATION_SECONDS``, or
            its rounded timeouts fall outside PostgreSQL's range or lose their
            required ordering.
    """
    # Compared before any arithmetic, so huge values cannot overflow below.
    try:
        supported = (
            math.isfinite(lease_seconds)
            and MIN_LEASE_DURATION_SECONDS <= lease_seconds <= MAX_LEASE_DURATION_SECONDS
        )
    except TypeError:
        supported = False
    if not supported:
        raise LeaseConfigurationError(
            f"Lease duration must be from {MIN_LEASE_DURATION_SECONDS} to "
            f"{MAX_LEASE_DURATION_SECONDS} seconds, got {lease_seconds!r}."
        )
    lease_ms = int(lease_seconds * 1000)
    heartbeat_timeout_ms = lease_ms // 3
    checkpoint_transaction_timeout_ms = lease_ms // 6
    if not (
        checkpoint_transaction_timeout_ms > 0
        and 2 * checkpoint_transaction_timeout_ms <= heartbeat_timeout_ms
        and heartbeat_timeout_ms <= POSTGRESQL_MAX_TIMEOUT_MS
        and 3 * heartbeat_timeout_ms <= lease_ms
    ):
        raise LeaseConfigurationError(
            f"Lease duration {lease_seconds!r} seconds gives unsupported timeouts: "
            f"checkpoint {checkpoint_transaction_timeout_ms} ms, heartbeat "
            f"{heartbeat_timeout_ms} ms, lease {lease_ms} ms; PostgreSQL allows at most "
            f"{POSTGRESQL_MAX_TIMEOUT_MS} ms."
        )
    return LeaseTimings(
        lease_seconds=lease_seconds,
        heartbeat_interval_seconds=lease_seconds / 3,
        heartbeat_timeout_ms=heartbeat_timeout_ms,
        checkpoint_transaction_timeout_ms=checkpoint_transaction_timeout_ms,
    )


class JobLeaseLostError(Exception):
    """Raised when completing a job the caller no longer owns.

    This happens when the job is not ``running`` or its lease token has changed
    because another worker reclaimed it after the lease expired.
    """


def enqueue_job(session: Session, investigation_id: uuid.UUID) -> Job:
    """Add a ``queued`` job for an investigation.

    Args:
        session: The session whose transaction the job is added to.
        investigation_id: The investigation the job executes.

    Returns:
        The new job, with its ID assigned.
    """
    job = Job(investigation_id=investigation_id)
    session.add(job)
    session.flush()
    logger.info("Job queued: job_id=%s investigation_id=%s", job.id, investigation_id)
    return job


def _lease_expiry(lease_seconds: float) -> ColumnElement[datetime]:
    # Lease times use the database clock, so workers' clocks do not need to agree.
    return func.now() + timedelta(seconds=lease_seconds)


def claim_next_job(session: Session, lease_seconds: float = LEASE_DURATION_SECONDS) -> Job | None:
    """Claim the oldest eligible job under a new lease and mark it ``running``.

    A job is eligible when it is ``queued`` and its investigation is ``pending``,
    or when it is ``running`` with an expired lease, which means its worker
    crashed or stopped renewing. Claiming a queued job also marks its
    investigation ``running``; a recovered job's investigation is already
    ``running``. Each claim issues a new lease token, so the previous owner of a
    recovered job can no longer renew or complete it.

    The job and investigation rows stay locked until the caller's transaction
    ends, and jobs whose job or investigation row is locked by another
    transaction are skipped. So concurrent workers never claim the same job, nor
    two jobs of the same investigation. Commit the transaction before executing
    the job so the new state is visible to others.

    The claimed job's ``started_at`` is the transaction's ``now()``, read by
    the claiming query itself, so it and ``created_at`` are available without
    another query, for example to measure the time the job spent queued.

    Args:
        session: The session whose transaction claims the job.
        lease_seconds: How long the lease lasts without renewal.

    Returns:
        The claimed job, with its new ``lease_token``, or ``None`` if no eligible
        job is available.
    """
    queued = and_(
        Job.status == JobStatus.QUEUED, Investigation.status == InvestigationStatus.PENDING
    )
    expired = and_(
        Job.status == JobStatus.RUNNING,
        Job.lease_expires_at < func.now(),
        Investigation.status == InvestigationStatus.RUNNING,
    )
    claimed = session.execute(
        select(Job, func.now())
        .join(Investigation, Investigation.id == Job.investigation_id)
        .where(or_(queued, expired))
        .order_by(Job.id)
        .limit(1)
        .with_for_update(of=(Job, Investigation), skip_locked=True)
    ).one_or_none()
    if claimed is None:
        return None
    job, claimed_at = claimed

    recovered = job.status == JobStatus.RUNNING
    job.status = JobStatus.RUNNING
    # The lease token also authenticates the job's tool calls, so it must be unpredictable:
    # uuid4 draws 122 random bits from os.urandom. Never log or return it outside the worker.
    job.lease_token = uuid.uuid4()
    job.lease_expires_at = _lease_expiry(lease_seconds)
    job.attempts += 1
    # The transaction's now(), as func.now() would set, but already loaded.
    job.started_at = claimed_at
    if not recovered:
        session.execute(
            update(Investigation)
            .where(
                Investigation.id == job.investigation_id,
                Investigation.status == InvestigationStatus.PENDING,
            )
            .values(status=InvestigationStatus.RUNNING, updated_at=func.now())
        )
    session.flush()
    logger.info(
        "Job %s: job_id=%s investigation_id=%s attempt=%s",
        "recovered after lease expiry" if recovered else "claimed",
        job.id,
        job.investigation_id,
        job.attempts,
    )
    return job


def holds_active_lease(session: Session, job_id: int, lease_token: uuid.UUID) -> bool:
    """Return whether a job is running under a lease token whose lease has not expired.

    This is the condition under which the job's lease token authenticates its
    MCP tool calls.

    Args:
        session: The database session.
        job_id: The job to check.
        lease_token: The token issued when the caller claimed the job.

    Returns:
        ``True`` if the job is running under ``lease_token`` with an unexpired lease.
    """
    held = session.scalar(
        select(Job.id).where(
            Job.id == job_id,
            Job.status == JobStatus.RUNNING,
            Job.lease_token == lease_token,
            Job.lease_expires_at > func.now(),
        )
    )
    return held is not None


def renew_lease(
    session: Session,
    job_id: int,
    lease_token: uuid.UUID,
    lease_seconds: float = LEASE_DURATION_SECONDS,
) -> bool:
    """Extend the lease of a job the caller still owns.

    Ownership is decided by the token alone: a lease that has expired but has
    not been reclaimed can still be renewed by its owner.

    Args:
        session: The session whose transaction renews the lease.
        job_id: The job whose lease to renew.
        lease_token: The token issued when the caller claimed the job.
        lease_seconds: How long the renewed lease lasts.

    Returns:
        ``True`` if the lease was renewed, or ``False`` if the caller no longer
        owns the job.
    """
    renewed = session.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == JobStatus.RUNNING, Job.lease_token == lease_token)
        .values(lease_expires_at=_lease_expiry(lease_seconds))
        .returning(Job.id)
    ).one_or_none()
    return renewed is not None


def _finish_job(session: Session, job_id: int, lease_token: uuid.UUID, status: JobStatus) -> None:
    finished = session.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == JobStatus.RUNNING, Job.lease_token == lease_token)
        .values(status=status, completed_at=func.now(), lease_token=None, lease_expires_at=None)
        .returning(Job.investigation_id)
    ).one_or_none()
    if finished is None:
        raise JobLeaseLostError(f"Job {job_id} is not running under this lease.")
    logger.info(
        "Job %s: job_id=%s investigation_id=%s", status.value, job_id, finished.investigation_id
    )


def complete_job(session: Session, job_id: int, lease_token: uuid.UUID) -> None:
    """Mark a job the caller owns ``completed`` and release its lease.

    Args:
        session: The session whose transaction completes the job.
        job_id: The job to complete.
        lease_token: The token issued when the caller claimed the job.

    Raises:
        JobLeaseLostError: If the job is not ``running`` under ``lease_token``.
    """
    _finish_job(session, job_id, lease_token, JobStatus.COMPLETED)


def fail_job(session: Session, job_id: int, lease_token: uuid.UUID) -> None:
    """Mark a job the caller owns ``failed`` and release its lease.

    Args:
        session: The session whose transaction fails the job.
        job_id: The job to fail.
        lease_token: The token issued when the caller claimed the job.

    Raises:
        JobLeaseLostError: If the job is not ``running`` under ``lease_token``.
    """
    _finish_job(session, job_id, lease_token, JobStatus.FAILED)
