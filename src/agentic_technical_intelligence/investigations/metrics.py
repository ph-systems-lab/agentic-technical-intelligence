"""Prometheus metrics for investigation jobs.

Two kinds of metrics are defined here:

- Worker metrics, in ``WORKER_REGISTRY``: process-lifetime counters and
  histograms of what one worker process did since it started, plus a gauge of
  the job it is executing. They reset when the worker restarts, which
  Prometheus's ``rate()`` and ``increase()`` handle; sum them across workers.
- ``InvestigationStateCollector``: current-state gauges read from PostgreSQL
  when Prometheus scrapes, so they are accurate across restarts and any
  number of workers. The API serves them, so they are collected once.

Labels take only fixed values, such as statuses and outcomes, and never
customer IDs, investigation IDs, job IDs, or content. Recording a metric is
best effort and never changes how jobs execute.
"""

import logging
import time
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, ProcessCollector
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.database import get_session_factory
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)

logger = logging.getLogger(__name__)

# The worker serves only this registry, so the API, which imports this module too, never
# exposes worker metrics. On Linux, it also reports the worker's CPU and memory use.
WORKER_REGISTRY = CollectorRegistry()
ProcessCollector(registry=WORKER_REGISTRY)

# The outcome of a claimed job that was not executed because its initiating engineer is no
# longer authorized; the other outcomes are processing.ATTEMPT_*.
OUTCOME_UNAUTHORIZED = "unauthorized"
# The outcome of an execution attempt that raised an unexpected exception; the job is
# recovered after its lease expires.
OUTCOME_ERROR = "error"

# Investigations take seconds to tens of minutes, including time spent waiting for inference.
_DURATION_BUCKETS = (1, 2.5, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800)
_QUEUE_WAIT_BUCKETS = (0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800)

JOB_CLAIMS = Counter(
    "ati_worker_job_claims",
    "Jobs claimed by this worker. kind=recovered: reclaimed after its lease expired, to resume"
    " from its last checkpoint.",
    ["kind"],
    registry=WORKER_REGISTRY,
)
JOB_ATTEMPTS = Counter(
    "ati_worker_job_attempts",
    "Claimed jobs by the outcome of this worker's attempt.",
    ["outcome"],
    registry=WORKER_REGISTRY,
)
JOB_EXECUTION_SECONDS = Histogram(
    "ati_worker_job_execution_seconds",
    "Duration of executed job attempts, from the end of the claim to the recorded outcome.",
    ["outcome"],
    buckets=_DURATION_BUCKETS,
    registry=WORKER_REGISTRY,
)
JOB_QUEUE_WAIT_SECONDS = Histogram(
    "ati_worker_job_queue_wait_seconds",
    "Time from enqueueing to the first claim, by the database clock. Recovered claims are not"
    " observed.",
    buckets=_QUEUE_WAIT_BUCKETS,
    registry=WORKER_REGISTRY,
)
ACTIVE_JOBS = Gauge(
    "ati_worker_active_jobs",
    "Jobs this worker is executing: 0 or 1, as each worker executes one job at a time.",
    registry=WORKER_REGISTRY,
)
CREDENTIAL_RETRIES = Counter(
    "ati_worker_credential_retries",
    "Workflow executions retried because the MCP server rejected the credential of an active"
    " lease.",
    registry=WORKER_REGISTRY,
)
PROCESSING_ERRORS = Counter(
    "ati_worker_processing_errors",
    "Unexpected errors while claiming or processing a job; the worker retries after its poll"
    " interval.",
    registry=WORKER_REGISTRY,
)

# Every label value a worker can record: processing.ATTEMPT_* (which imports this module) plus
# the outcomes defined here.
CLAIM_KINDS = ("new", "recovered")
EXECUTED_OUTCOMES = ("completed", "failed", "canceled", "lease_lost", OUTCOME_ERROR)


def _initialize_labels() -> None:
    """Export every labeled series at zero from the start.

    A labeled series otherwise appears only with its first event, at ``1``, so
    Prometheus's ``increase()`` and ``rate()`` would miss each worker's first
    claim or attempt of each kind.
    """
    for kind in CLAIM_KINDS:
        JOB_CLAIMS.labels(kind=kind)
    for outcome in (*EXECUTED_OUTCOMES, OUTCOME_UNAUTHORIZED):
        JOB_ATTEMPTS.labels(outcome=outcome)
    for outcome in EXECUTED_OUTCOMES:
        JOB_EXECUTION_SECONDS.labels(outcome=outcome)


_initialize_labels()


def record_claim(recovered: bool, queue_wait_seconds: float | None) -> None:
    """Record a committed job claim.

    Args:
        recovered: Whether the job was reclaimed after its lease expired.
        queue_wait_seconds: For a first claim, the time the job waited in the queue.
    """
    JOB_CLAIMS.labels(kind="recovered" if recovered else "new").inc()
    if queue_wait_seconds is not None:
        JOB_QUEUE_WAIT_SECONDS.observe(max(queue_wait_seconds, 0.0))


def record_unauthorized() -> None:
    """Record a claimed job failed without execution for lack of authorization."""
    JOB_ATTEMPTS.labels(outcome=OUTCOME_UNAUTHORIZED).inc()


def record_credential_retry() -> None:
    """Record a workflow execution retried after an active lease's credential was rejected."""
    CREDENTIAL_RETRIES.inc()


def record_processing_error() -> None:
    """Record an unexpected error in the worker's processing loop."""
    PROCESSING_ERRORS.inc()


@dataclass
class AttemptMetrics:
    """The outcome of an execution attempt, set by the caller of ``execution_attempt``.

    Attributes:
        outcome: The attempt's outcome, or ``None`` if it raised before recording one.
    """

    outcome: str | None = None


@contextmanager
def execution_attempt() -> Generator[AttemptMetrics]:
    """Measure one execution attempt of a claimed job.

    The worker counts as executing a job for the duration of the block. On exit,
    the attempt is counted and timed under the outcome the block set, or under
    ``OUTCOME_ERROR`` if it set none, for example because it raised.

    Yields:
        The attempt's metrics, whose ``outcome`` the block sets.
    """
    attempt = AttemptMetrics()
    started = time.monotonic()
    ACTIVE_JOBS.inc()
    try:
        yield attempt
    finally:
        ACTIVE_JOBS.dec()
        outcome = attempt.outcome or OUTCOME_ERROR
        JOB_ATTEMPTS.labels(outcome=outcome).inc()
        JOB_EXECUTION_SECONDS.labels(outcome=outcome).observe(time.monotonic() - started)


# Bounds a scrape's queries so a slow database cannot hold an API thread for long; Prometheus
# times out the scrape after 10 seconds by default.
SNAPSHOT_STATEMENT_TIMEOUT_MS = 2000


@dataclass(frozen=True)
class InvestigationStateSnapshot:
    """Current counts of jobs and investigations, read in one transaction."""

    jobs: dict[str, int]
    investigations: dict[str, int]
    expired_leases: int
    oldest_queued_age_seconds: float


# One snapshot for all of a scrape's queries, so concurrent state changes cannot make the
# gauges disagree with each other, for example a job counted queued while its investigation is
# counted running. Read-only, so a scrape can never change application state.
SNAPSHOT_EXECUTION_OPTIONS = {"isolation_level": "REPEATABLE READ", "postgresql_readonly": True}


def read_investigation_state(session: Session) -> InvestigationStateSnapshot:
    """Read the current state of the job queue and investigations.

    All queries see the same snapshot only if the session's transaction uses
    ``SNAPSHOT_EXECUTION_OPTIONS``, as ``InvestigationStateCollector`` does.

    Args:
        session: The session whose transaction runs the queries.

    Returns:
        The counts by status, every status included, the running jobs whose
        lease has expired, and the age of the oldest queued job, or ``0`` if
        none is queued.
    """
    session.execute(text(f"SET LOCAL statement_timeout = {SNAPSHOT_STATEMENT_TIMEOUT_MS}"))
    jobs = dict.fromkeys((status.value for status in JobStatus), 0)
    for status, count in session.execute(select(Job.status, func.count()).group_by(Job.status)):
        jobs[status.value] = count
    investigations = dict.fromkeys((status.value for status in InvestigationStatus), 0)
    for status, count in session.execute(
        select(Investigation.status, func.count()).group_by(Investigation.status)
    ):
        investigations[status.value] = count
    expired_leases = session.scalar(
        select(func.count())
        .select_from(Job)
        .where(Job.status == JobStatus.RUNNING, Job.lease_expires_at < func.now())
    )
    oldest_queued_age = session.scalar(
        select(func.extract("epoch", func.now() - func.min(Job.created_at))).where(
            Job.status == JobStatus.QUEUED
        )
    )
    return InvestigationStateSnapshot(
        jobs=jobs,
        investigations=investigations,
        expired_leases=expired_leases or 0,
        oldest_queued_age_seconds=max(float(oldest_queued_age or 0), 0.0),
    )


class InvestigationStateCollector(Collector):
    """Collects current job and investigation counts from PostgreSQL at each scrape.

    If the database cannot be read, only ``ati_investigation_state_up`` is
    reported, as ``0``, so a stale or partial snapshot is never shown as current.
    """

    def __init__(self, session_factory: sessionmaker[Session] | None = None) -> None:
        """Create the collector.

        Args:
            session_factory: Creates the session for each scrape's queries; by
                default, the process-wide ``get_session_factory()``, looked up
                at each scrape.
        """
        self._session_factory = session_factory

    def describe(self) -> Iterable[Metric]:
        """Return the metric families without querying the database, as registration needs."""
        return self._families()

    def collect(self) -> Iterable[Metric]:
        """Read the current state from PostgreSQL and return it as metric families."""
        try:
            session_factory = self._session_factory or get_session_factory()
            with session_factory.begin() as session:
                # Must come first: the isolation level is set when the transaction starts.
                session.connection(execution_options=SNAPSHOT_EXECUTION_OPTIONS)
                snapshot = read_investigation_state(session)
        except Exception as exc:
            # Logged by type only: database errors can include connection details.
            logger.warning("Investigation state metrics unavailable: %s", type(exc).__name__)
            return [self._up(0)]
        jobs, investigations, expired, oldest = self._families()[1:]
        for status, count in snapshot.jobs.items():
            jobs.add_metric([status], count)
        for status, count in snapshot.investigations.items():
            investigations.add_metric([status], count)
        expired.add_metric([], snapshot.expired_leases)
        oldest.add_metric([], snapshot.oldest_queued_age_seconds)
        return [self._up(1), jobs, investigations, expired, oldest]

    @staticmethod
    def _up(value: int) -> GaugeMetricFamily:
        return GaugeMetricFamily(
            "ati_investigation_state_up",
            "1 if the job and investigation state was read from PostgreSQL at this scrape.",
            value=value,
        )

    @staticmethod
    def _families() -> list[GaugeMetricFamily]:
        return [
            InvestigationStateCollector._up(0),
            GaugeMetricFamily(
                "ati_jobs", "Current investigation jobs by status.", labels=["status"]
            ),
            GaugeMetricFamily(
                "ati_investigations", "Current investigations by status.", labels=["status"]
            ),
            GaugeMetricFamily(
                "ati_jobs_lease_expired",
                "Running jobs whose lease has expired: their worker stopped, and they await"
                " recovery by another worker.",
            ),
            GaugeMetricFamily(
                "ati_queue_oldest_job_age_seconds",
                "Age of the oldest queued job, or 0 if none is queued.",
            ),
        ]
