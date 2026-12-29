"""Execution of queued investigation jobs.

Execution is at least once: a job whose worker crashes, stops renewing its
lease, or fails is executed again after its lease expires. Handlers must
therefore be safe to repeat. They may write intermediate workflow checkpoints,
fenced by the job's lease, but they return the final result instead of writing
it: the result and the investigation's completion are persisted only together
with lease-fenced job completion.

By default, investigations execute through the LangGraph workflow in
``workflow``, which resumes from its last checkpoint when a job is recovered.

Before each execution, including a recovered one, the worker checks that the
engineer who started the investigation may still access its customer. If not,
or if the investigation lacks that authorization context, the job and
investigation fail without executing. The first successful check is recorded
in the claim transaction as ``customer_access_verified_at``. If a tool call is rejected during
execution, for example because the engineer's access was revoked, the job and
investigation fail as well, provided the worker still owns the job.

If the MCP server rejects the job's credential, the worker checks its lease in
PostgreSQL:

- Lease lost or expired: the worker stops and leaves the job to recovery or to
  the worker that reclaimed it.
- Lease active: the lease was probably expired only briefly, when the server
  checked it, and the heartbeat has renewed it since. The worker runs the
  workflow once more, resuming from its last checkpoint.
- Lease active, but the credential is rejected again: something else is wrong,
  such as a misconfigured MCP server. The job and investigation fail rather
  than retrying indefinitely.

If the workflow stops because model inference failed or the model's decisions
were repeatedly rejected, the job and investigation fail, again only if the
worker still owns the job. They also fail if the investigation's checkpoint was
written by an incompatible workflow version, because every recovery would stop
the same way.

A completed investigation's diagnosis is stored in the completion transaction,
after its evidence references are checked against the stored evidence of the
investigation and its customer; see ``diagnosis``. If that check rejects the
diagnosis, nothing is completed, and the job and investigation fail instead,
again only if the worker still owns the job, without a validation outcome.

An investigation's validation outcome, if any, is stored in the same
transaction as its final status: with the outcome that completes it, or with
``InvestigationFailedError``'s when it fails.

Execution is canceled cooperatively when the worker is shutting down or the
heartbeat finds the lease lost; see ``cancellation``. The workflow then stops
before its next step, and active inference requests and tool calls are
interrupted. A canceled job is neither completed nor failed: it keeps its lease
without renewal and is recovered from its last checkpoint after the lease
expires, or is left to the worker that already reclaimed it.

An interruption watch, which Demo Mode provides to demonstrate worker recovery,
can also cancel an attempt the same way; see ``InterruptionWatch``. Whether an
interruption took effect is decided in the transaction that would complete or
fail the job, so an interrupted attempt never finishes the job.

Each execution attempt of a claimed job is traced as its own trace, whose
root span carries the investigation ID as its OpenInference session ID. So the
attempts of an investigation, including recoveries, are grouped in one Phoenix
session. The root span's output is the attempt's outcome; its input, the
problem description, is recorded by the workflow. The trace and span IDs of
the root span of the attempt that completes an investigation are stored with
its diagnosis, so feedback on the diagnosis can be attached to that span.
"""

import logging
import threading
import uuid
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace

from openinference.instrumentation import using_session
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry.context import Context
from opentelemetry.trace import Span, Status, StatusCode, format_span_id, format_trace_id
from sqlalchemy import func, text, update
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.identity.authorization import (
    CustomerAccessDeniedError,
    require_customer_access,
)
from agentic_technical_intelligence.investigations import metrics
from agentic_technical_intelligence.investigations.cancellation import (
    Cancellation,
    InvestigationCanceledError,
)
from agentic_technical_intelligence.investigations.diagnosis import (
    DiagnosisRejectedError,
    InvestigationOutcome,
    store_diagnosis,
)
from agentic_technical_intelligence.investigations.job_queue import (
    LEASE_DURATION_SECONDS,
    JobLeaseLostError,
    claim_next_job,
    complete_job,
    fail_job,
    holds_active_lease,
    lease_timings,
    renew_lease,
)
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
    ValidationOutcome,
)
from agentic_technical_intelligence.investigations.tool_execution import (
    ToolCallRejectedError,
    ToolCredentialRejectedError,
)
from agentic_technical_intelligence.investigations.workflow import (
    IncompatibleCheckpointError,
    InvestigationFailedError,
    run_investigation_workflow,
)
from agentic_technical_intelligence.telemetry import get_tracer

logger = logging.getLogger(__name__)

# Executions of a job's workflow while the MCP server rejects its credential
# but PostgreSQL shows its lease is active.
CREDENTIAL_REJECTION_ATTEMPTS = 2

# Executes a claimed job and returns the investigation's outcome. It may write lease-fenced
# workflow checkpoints, but never the outcome or the investigation's status. Long-running
# handlers must check the cancellation regularly and raise InvestigationCanceledError
# when it is requested.
JobHandler = Callable[[int, uuid.UUID, Cancellation], InvestigationOutcome]

# Reports whether the worker is shutting down.
ShutdownRequested = Callable[[], bool]


@dataclass(frozen=True)
class InterruptionWatch:
    """Lets a request interrupt the current execution attempt of a job.

    Demo Mode provides one to demonstrate worker recovery. An interrupted
    attempt is canceled like a worker shutdown and recovered after its lease
    expires; it never completes or fails the job.

    Attributes:
        watch: Called with the session factory, the job's ID, and its lease
            token when execution starts. Returns a context manager that
            watches while execution runs and yields a check of whether an
            interruption was recorded for the attempt; the check must be
            cheap, thread-safe, and must not block, like every cancellation
            check. It only stops execution early; ``recorded`` decides. The
            context manager must not block for long on exit.
        recorded: Called with a session, the job's ID, and the attempt, in the
            transaction that completes or fails the job, after the job row has
            been locked by the lease-fenced update. Returns whether an
            interruption was recorded for the attempt. Recording must
            share-lock the job row and check the lease token, so it cannot
            interleave with this check: an interruption recorded first is
            seen here, and none can be recorded once the job has finished.
    """

    watch: Callable[
        [sessionmaker[Session], int, uuid.UUID], AbstractContextManager[Callable[[], bool]]
    ]
    recorded: Callable[[Session, int, int], bool]


# Reports, in the transaction finishing a job, whether an interruption was recorded for the
# attempt being finished.
InterruptionRecorded = Callable[[Session], bool]


class _AttemptInterruptedError(Exception):
    """Rolls back the finishing transaction of an attempt that was interrupted."""


def _raise_if_interrupted(session: Session, interruption_recorded: InterruptionRecorded) -> None:
    if interruption_recorded(session):
        raise _AttemptInterruptedError


# The cancellation reason of an attempt stopped by an interruption watch.
INTERRUPTION_REASON = "interruption requested"

# Outcomes of an execution attempt, recorded on its trace.
ATTEMPT_COMPLETED = "completed"
ATTEMPT_FAILED = "failed"
ATTEMPT_CANCELED = "canceled"
ATTEMPT_LEASE_LOST = "lease_lost"


def _workflow_handler(
    session_factory: sessionmaker[Session], lease_token: uuid.UUID, lease_seconds: float
) -> JobHandler:
    """Return a handler that runs the investigation workflow under the job's lease."""

    def handler(
        job_id: int, investigation_id: uuid.UUID, cancellation: Cancellation
    ) -> InvestigationOutcome:
        return run_investigation_workflow(
            session_factory,
            job_id,
            investigation_id,
            lease_token,
            lease_seconds,
            cancellation=cancellation,
        )

    return handler


def _heartbeat_interval(lease_seconds: float) -> float:
    return lease_seconds / 3


def _renew_lease_with_timeouts(
    session_factory: sessionmaker[Session],
    job_id: int,
    lease_token: uuid.UUID,
    lease_seconds: float,
) -> bool:
    timeout_ms = str(lease_timings(lease_seconds).heartbeat_timeout_ms)
    with session_factory.begin() as session:
        # PostgreSQL ends a renewal that waits on a lock or stalls mid-transaction, so it
        # cannot hold the heartbeat or the job row. Both settings last for this transaction only.
        session.execute(
            text(
                "SELECT set_config('statement_timeout', :timeout, true), "
                "set_config('idle_in_transaction_session_timeout', :timeout, true)"
            ),
            {"timeout": timeout_ms},
        )
        return renew_lease(session, job_id, lease_token, lease_seconds)


def _renew_until_stopped(
    session_factory: sessionmaker[Session],
    job_id: int,
    lease_token: uuid.UUID,
    lease_seconds: float,
    stopped: threading.Event,
    lease_lost: threading.Event,
) -> None:
    while not stopped.wait(_heartbeat_interval(lease_seconds)):
        try:
            renewed = _renew_lease_with_timeouts(
                session_factory, job_id, lease_token, lease_seconds
            )
        except Exception:
            # A transient database error; keep trying while the lease may still be valid.
            logger.exception("Lease renewal failed: job_id=%s", job_id)
            continue
        if not renewed:
            logger.warning("Lease lost; another worker may now own the job: job_id=%s", job_id)
            lease_lost.set()
            return


@contextmanager
def _lease_heartbeat(
    session_factory: sessionmaker[Session],
    job_id: int,
    lease_token: uuid.UUID,
    lease_seconds: float,
) -> Generator[threading.Event]:
    """Renew the job's lease in the background every third of its duration.

    On exit, waits at most one heartbeat interval for the heartbeat to stop. If
    it is still blocked, for example on stalled database communication, the
    lease is treated as lost so the caller does not complete the job. The
    abandoned heartbeat stays fenced by its lease token, so a late renewal can
    never affect a newer owner, and the job is recovered once its lease expires.

    Yields:
        An event that is set if the lease is lost or its state is unresolved.
    """
    stopped = threading.Event()
    lease_lost = threading.Event()
    heartbeat = threading.Thread(
        target=_renew_until_stopped,
        args=(session_factory, job_id, lease_token, lease_seconds, stopped, lease_lost),
        name=f"lease-heartbeat-{job_id}",
        daemon=True,
    )
    heartbeat.start()
    try:
        yield lease_lost
    finally:
        stopped.set()
        heartbeat.join(timeout=_heartbeat_interval(lease_seconds))
        if heartbeat.is_alive():
            logger.warning(
                "Lease heartbeat did not stop; treating lease as lost: job_id=%s", job_id
            )
            lease_lost.set()


def _initiator_is_authorized(session: Session, investigation_id: uuid.UUID) -> bool:
    """Return whether the investigation's initiating engineer may still access its customer."""
    investigation = session.get(Investigation, investigation_id)
    if investigation is None:
        raise RuntimeError(f"Investigation {investigation_id} does not exist.")
    engineer_id = investigation.created_by_engineer_id
    if engineer_id is None:
        logger.warning(
            "Investigation has no initiating engineer: investigation_id=%s", investigation_id
        )
        return False
    try:
        require_customer_access(session, engineer_id, investigation.customer_id)
    except CustomerAccessDeniedError:
        return False
    return True


def _record_access_verified(session: Session, investigation_id: uuid.UUID) -> None:
    """Record when the initiating engineer's customer access was first verified, once.

    ``updated_at`` is kept: while an investigation runs, it is when it started.
    """
    session.execute(
        update(Investigation)
        .where(
            Investigation.id == investigation_id,
            Investigation.customer_access_verified_at.is_(None),
        )
        .values(customer_access_verified_at=func.now(), updated_at=Investigation.updated_at)
    )


def _fail_investigation(
    session: Session,
    job_id: int,
    investigation_id: uuid.UUID,
    lease_token: uuid.UUID,
    validation_outcome: ValidationOutcome | None = None,
) -> None:
    # Both updates run in the caller's transaction, so a lost lease, raised by the
    # lease-fenced job failure, rolls back the whole transaction. Failing the job first
    # means the investigation is not updated at all in that case.
    fail_job(session, job_id, lease_token)
    session.execute(
        update(Investigation)
        .where(Investigation.id == investigation_id)
        .values(
            status=InvestigationStatus.FAILED,
            validation_outcome=validation_outcome,
            updated_at=func.now(),
        )
    )


def _fail_unauthorized(
    session: Session, job_id: int, investigation_id: uuid.UUID, lease_token: uuid.UUID
) -> None:
    _fail_investigation(session, job_id, investigation_id, lease_token)
    logger.warning(
        "Investigation failed: initiating engineer is not authorized; job not executed:"
        " investigation_id=%s job_id=%s",
        investigation_id,
        job_id,
    )


def _complete_investigation(
    session: Session, investigation_id: uuid.UUID, outcome: InvestigationOutcome
) -> None:
    completed = session.execute(
        update(Investigation)
        .where(
            Investigation.id == investigation_id,
            Investigation.status == InvestigationStatus.RUNNING,
        )
        .values(
            status=InvestigationStatus.COMPLETED,
            result=outcome.result,
            validation_outcome=outcome.validation_outcome,
            updated_at=func.now(),
        )
        .returning(Investigation.id)
    ).one_or_none()
    if completed is None:
        # The job's owner always has a running investigation; roll back if not.
        raise RuntimeError(f"Investigation {investigation_id} is not running.")
    if outcome.diagnosis is not None:
        store_diagnosis(session, investigation_id, outcome.diagnosis, outcome.run)


def _complete_if_owned(
    session_factory: sessionmaker[Session],
    job_id: int,
    investigation_id: uuid.UUID,
    lease_token: uuid.UUID,
    lease_lost: threading.Event,
    outcome: InvestigationOutcome,
    interruption_recorded: InterruptionRecorded,
) -> str:
    """Complete the job and investigation if this worker still owns the job.

    Nothing is completed if an interruption was recorded for the attempt.

    Returns:
        The attempt's outcome.
    """
    if not lease_lost.is_set():
        try:
            # One transaction: the lease-fenced job completion runs first, so a lost lease
            # rolls back before the investigation, its result, or its diagnosis changes. It
            # also locks the job row, so no interruption can be recorded after the check.
            with session_factory.begin() as session:
                complete_job(session, job_id, lease_token)
                _raise_if_interrupted(session, interruption_recorded)
                _complete_investigation(session, investigation_id, outcome)
            logger.info(
                "Investigation completed: investigation_id=%s job_id=%s diagnosed=%s"
                " validation_outcome=%s",
                investigation_id,
                job_id,
                outcome.diagnosis is not None,
                outcome.validation_outcome,
            )
            return ATTEMPT_COMPLETED
        except JobLeaseLostError:
            pass
        except _AttemptInterruptedError:
            return _canceled(job_id, investigation_id, INTERRUPTION_REASON)
        except DiagnosisRejectedError as exc:
            # Rolled back: an unsupported diagnosis is never stored or presented.
            logger.error(
                "Diagnosis rejected at completion: investigation_id=%s job_id=%s reason=%s",
                investigation_id,
                job_id,
                exc.reason,
            )
            return _fail_rejected_if_owned(
                session_factory,
                job_id,
                investigation_id,
                lease_token,
                lease_lost,
                interruption_recorded,
            )
    logger.warning(
        "Job result discarded; another worker owns the job: job_id=%s investigation_id=%s",
        job_id,
        investigation_id,
    )
    return ATTEMPT_LEASE_LOST


@dataclass(frozen=True)
class _Failed:
    """An execution whose investigation must fail, with the validation outcome to store."""

    validation_outcome: ValidationOutcome | None = None


_FAILED = _Failed()


def _run_handler(
    session_factory: sessionmaker[Session],
    run: JobHandler,
    job_id: int,
    investigation_id: uuid.UUID,
    lease_token: uuid.UUID,
    cancellation: Cancellation,
) -> InvestigationOutcome | _Failed:
    """Execute the handler, retrying a bounded number of times after credential rejections.

    Returns:
        The investigation's outcome, or ``_Failed`` if the investigation must
        fail because a tool call or the job's credential was rejected, or the
        workflow stopped without a usable outcome.

    Raises:
        InvestigationCanceledError: If execution is canceled.
        JobLeaseLostError: If the job loses its lease, including when its
            credential is rejected while it no longer runs under an active lease.
    """
    for attempt in range(1, CREDENTIAL_REJECTION_ATTEMPTS + 1):
        try:
            return run(job_id, investigation_id, cancellation)
        except ToolCallRejectedError:
            logger.warning(
                "A tool call was rejected: investigation_id=%s job_id=%s", investigation_id, job_id
            )
            return _FAILED
        except IncompatibleCheckpointError:
            logger.error(
                "Investigation checkpoint is incompatible with this workflow version; drain or"
                " reset running investigations before upgrading: investigation_id=%s job_id=%s",
                investigation_id,
                job_id,
            )
            return _FAILED
        except InvestigationFailedError as exc:
            logger.warning(
                "Investigation stopped without a usable outcome: investigation_id=%s job_id=%s"
                " stop_reason=%s validation_outcome=%s",
                investigation_id,
                job_id,
                exc.stop_reason,
                exc.validation_outcome,
            )
            return _Failed(exc.validation_outcome)
        except ToolCredentialRejectedError:
            with session_factory() as session:
                if not holds_active_lease(session, job_id, lease_token):
                    logger.warning(
                        "MCP server rejected the credential of a lost lease: job_id=%s"
                        " investigation_id=%s",
                        job_id,
                        investigation_id,
                    )
                    raise JobLeaseLostError(
                        f"Job {job_id}'s credential was rejected after its lease was lost."
                    ) from None
            # A canceled job must not start another attempt.
            cancellation.raise_if_canceled()
            if attempt < CREDENTIAL_REJECTION_ATTEMPTS:
                metrics.record_credential_retry()
                logger.warning(
                    "MCP server rejected the credential of an active lease; retrying:"
                    " investigation_id=%s job_id=%s attempt=%s",
                    investigation_id,
                    job_id,
                    attempt,
                )
    logger.error(
        "MCP server repeatedly rejected the credential of a job this worker owns; check the"
        " MCP server configuration: investigation_id=%s job_id=%s",
        investigation_id,
        job_id,
    )
    return _FAILED


def _fail_rejected_if_owned(
    session_factory: sessionmaker[Session],
    job_id: int,
    investigation_id: uuid.UUID,
    lease_token: uuid.UUID,
    lease_lost: threading.Event,
    interruption_recorded: InterruptionRecorded,
    validation_outcome: ValidationOutcome | None = None,
) -> str:
    """Fail the job and investigation if this worker still owns the job.

    The validation outcome, if any, is stored in the same transaction.
    Nothing is failed if an interruption was recorded for the attempt.

    Returns:
        The attempt's outcome.
    """
    if not lease_lost.is_set():
        try:
            with session_factory.begin() as session:
                _fail_investigation(
                    session, job_id, investigation_id, lease_token, validation_outcome
                )
                _raise_if_interrupted(session, interruption_recorded)
            logger.warning(
                "Investigation failed: investigation_id=%s job_id=%s validation_outcome=%s",
                investigation_id,
                job_id,
                validation_outcome,
            )
            return ATTEMPT_FAILED
        except JobLeaseLostError:
            pass
        except _AttemptInterruptedError:
            return _canceled(job_id, investigation_id, INTERRUPTION_REASON)
    logger.warning(
        "Investigation failure discarded; another worker owns the job: job_id=%s"
        " investigation_id=%s",
        job_id,
        investigation_id,
    )
    return ATTEMPT_LEASE_LOST


@contextmanager
def _attempt_span(job_id: int, investigation_id: uuid.UUID, attempt: int) -> Generator[Span]:
    """Trace one execution attempt of a claimed, authorized job as a new root span.

    The span and every span created within it carry the investigation ID as
    their session ID. Exceptions are recorded by type only: their messages may
    contain SQL parameters, such as the job's lease token, or customer data.

    Yields:
        The attempt's span.
    """
    session_id = str(investigation_id)
    attributes = {
        "investigation.id": session_id,
        "job.id": job_id,
        "job.attempt": attempt,
        # Only attempts whose claim passed the authorization check are executed and traced.
        "customer_access.verified": True,
    }
    tracer = get_tracer(__name__)
    with (
        using_session(session_id),
        tracer.start_as_current_span(
            "investigation_attempt",
            # A new trace for every attempt, even if the caller is traced.
            context=Context(),
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
            openinference_span_kind=OpenInferenceSpanKindValues.CHAIN,
        ) as span,
    ):
        try:
            yield span
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise


def _recording_attempt_trace(run: JobHandler, span: Span) -> JobHandler:
    """Return a handler whose outcome names the attempt's root span, if it is exported.

    An attempt that is not traced, or whose trace is not sampled, has no span
    that could be found later, so its outcome names none.
    """
    context = span.get_span_context()
    if not (context.is_valid and context.trace_flags.sampled):
        return run
    trace_id, span_id = format_trace_id(context.trace_id), format_span_id(context.span_id)

    def handler(
        job_id: int, investigation_id: uuid.UUID, cancellation: Cancellation
    ) -> InvestigationOutcome:
        outcome = run(job_id, investigation_id, cancellation)
        if outcome is None:
            return outcome
        return replace(outcome, run=replace(outcome.run, trace_id=trace_id, span_id=span_id))

    return handler


def _execute_claimed_job(
    session_factory: sessionmaker[Session],
    run: JobHandler,
    job_id: int,
    investigation_id: uuid.UUID,
    lease_token: uuid.UUID,
    lease_seconds: float,
    attempt: int,
    shutdown_requested: ShutdownRequested,
    interruption_watch: InterruptionWatch,
) -> str:
    """Execute a claimed, authorized job under its lease and record the outcome.

    Returns:
        The attempt's outcome.
    """
    with (
        _lease_heartbeat(session_factory, job_id, lease_token, lease_seconds) as lease_lost,
        interruption_watch.watch(session_factory, job_id, lease_token) as interrupted,
    ):
        cancellation = Cancellation(
            {
                "lease lost": lease_lost.is_set,
                "worker shutdown": shutdown_requested,
                INTERRUPTION_REASON: interrupted,
            }
        )
        try:
            outcome = _run_handler(
                session_factory, run, job_id, investigation_id, lease_token, cancellation
            )
        except InvestigationCanceledError as exc:
            return _canceled(job_id, investigation_id, exc.reason)
        except JobLeaseLostError:
            logger.warning(
                "Job execution stopped; another worker owns the job: job_id=%s investigation_id=%s",
                job_id,
                investigation_id,
            )
            return ATTEMPT_LEASE_LOST

    # Decided in the finishing transaction, not by the watch: an interruption recorded as the
    # handler finished still stops the attempt, even if the watch has not seen it.
    def interruption_recorded(session: Session) -> bool:
        return interruption_watch.recorded(session, job_id, attempt)

    if isinstance(outcome, _Failed):
        return _fail_rejected_if_owned(
            session_factory,
            job_id,
            investigation_id,
            lease_token,
            lease_lost,
            interruption_recorded,
            outcome.validation_outcome,
        )
    return _complete_if_owned(
        session_factory,
        job_id,
        investigation_id,
        lease_token,
        lease_lost,
        outcome,
        interruption_recorded,
    )


def _canceled(job_id: int, investigation_id: uuid.UUID, reason: str) -> str:
    logger.warning(
        "Job execution canceled; leaving the job to recovery: job_id=%s investigation_id=%s"
        " reason=%s",
        job_id,
        investigation_id,
        reason,
    )
    return ATTEMPT_CANCELED


def _never() -> bool:
    return False


@contextmanager
def _watch_nothing(
    _session_factory: sessionmaker[Session], _job_id: int, _lease_token: uuid.UUID
) -> Generator[Callable[[], bool]]:
    yield _never


_NO_INTERRUPTION = InterruptionWatch(
    watch=_watch_nothing, recorded=lambda _session, _job_id, _attempt: False
)


def _queue_wait_seconds(job: Job) -> float | None:
    if job.started_at is None:
        return None
    return (job.started_at - job.created_at).total_seconds()


def process_next_job(
    session_factory: sessionmaker[Session],
    handler: JobHandler | None = None,
    lease_seconds: float = LEASE_DURATION_SECONDS,
    shutdown_requested: ShutdownRequested | None = None,
    interruption_watch: InterruptionWatch | None = None,
) -> bool:
    """Claim, execute, and complete the next eligible job, if there is one.

    A claimed job whose investigation's initiating engineer is not currently
    authorized to access its customer is failed in the claim transaction and
    not executed. Otherwise, the claim is committed before execution, so the
    job and investigation are visibly ``running`` while the handler works, and
    the lease is renewed in the background until it finishes. Completion uses a
    separate transaction that marks the job and investigation ``completed`` and
    stores the handler's result and diagnosis. It commits only if this worker
    still owns the job and the diagnosis's evidence references name stored
    evidence of the investigation; a rejected diagnosis fails the job and
    investigation instead.

    If the handler raises ``ToolCredentialRejectedError`` while the job still
    runs under this worker's unexpired lease, it is executed again, up to
    ``CREDENTIAL_REJECTION_ATTEMPTS`` times in all. If it raises
    ``ToolCallRejectedError``, or the credential is still rejected after those
    attempts, the job and investigation are marked ``failed`` in a separate
    transaction, again only if this worker still owns the job. A credential
    rejected after the lease was lost or expired leaves the job to recovery.
    If the handler raises ``InvestigationFailedError`` or
    ``IncompatibleCheckpointError``, the job and investigation fail the same way.
    If the handler raises anything else, the job keeps its lease without
    renewal and is recovered by a worker after the lease expires.
    If the lease is lost during execution, including when a fenced checkpoint
    write finds another owner or the MCP server rejects the job's credential,
    the job is left to the worker that reclaimed it.

    The handler is canceled cooperatively when ``shutdown_requested`` returns
    ``True`` or the heartbeat finds the lease lost. A canceled job is left to
    recovery after its lease expires, or to the worker that reclaimed it.
    ``interruption_watch``, if given, cancels it the same way, and an attempt
    for which it recorded an interruption is never completed or failed.

    Each executed attempt is traced as its own trace in the investigation's
    session, with its outcome. Jobs failed for lack of authorization are not
    executed and not traced. Claims and attempt outcomes are also recorded in
    the worker's Prometheus metrics (see ``metrics``).

    Args:
        session_factory: Creates the sessions used for each transaction.
        handler: Executes the claimed job; by default, the investigation workflow.
        lease_seconds: How long the job's lease lasts between renewals.
        shutdown_requested: Reports whether the worker is shutting down.
        interruption_watch: Watches for a request to interrupt the attempt; by
            default, none is watched for.

    Returns:
        ``True`` if a job was claimed, or ``False`` if none was eligible.

    Raises:
        LeaseConfigurationError: If ``lease_seconds`` is unsupported; no job is claimed.
    """
    # Rejects an unsupported lease before any job is claimed.
    lease_timings(lease_seconds)
    with session_factory.begin() as session:
        job = claim_next_job(session, lease_seconds)
        if job is None:
            return False
        job_id, investigation_id, lease_token = job.id, job.investigation_id, job.lease_token
        attempt = job.attempts
        # Jobs are never queued again, so only a first claim leaves a job at one attempt, and
        # only a first claim measures time spent in the queue. Both timestamps were loaded by
        # the claim itself: no telemetry query may delay execution or the lease heartbeat.
        recovered = attempt > 1
        queue_wait = _queue_wait_seconds(job) if not recovered else None
        if lease_token is None:
            raise RuntimeError(f"Claimed job {job_id} has no lease token.")
        # Checked in the claim transaction, so a denied job fails atomically with its claim.
        authorized = _initiator_is_authorized(session, investigation_id)
        if authorized:
            _record_access_verified(session, investigation_id)
        else:
            _fail_unauthorized(session, job_id, investigation_id, lease_token)
    metrics.record_claim(recovered, queue_wait)
    if not authorized:
        metrics.record_unauthorized()
        return True

    run = handler or _workflow_handler(session_factory, lease_token, lease_seconds)
    with (
        _attempt_span(job_id, investigation_id, attempt) as span,
        metrics.execution_attempt() as attempt_metrics,
    ):
        result = _execute_claimed_job(
            session_factory,
            _recording_attempt_trace(run, span),
            job_id,
            investigation_id,
            lease_token,
            lease_seconds,
            attempt,
            shutdown_requested or _never,
            interruption_watch or _NO_INTERRUPTION,
        )
        attempt_metrics.outcome = result
        # Also the span's output: Phoenix lists traces and sessions by their root span's
        # input, the problem description, and output.
        span.set_attributes(
            {
                "attempt.outcome": result,
                SpanAttributes.OUTPUT_VALUE: result,
                SpanAttributes.OUTPUT_MIME_TYPE: OpenInferenceMimeTypeValues.TEXT.value,
            }
        )
        if result == ATTEMPT_FAILED:
            span.set_status(Status(StatusCode.ERROR, "Investigation failed."))
    return True
