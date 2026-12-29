"""Run the synthetic scenarios through the existing investigation workflow as a Phoenix Experiment.

Development only. This module lives outside the application package and is
never part of a deployment; ``evaluate_investigations.py`` is its command line.
Every database connection it opens must reach this machine: every candidate
destination is checked before connecting, and every new connection's actual
target is checked before it is used.

Each experiment runs one split's Phoenix dataset, pinned to the version whose
examples match the scenario files. Only one experiment runs at a time: a
PostgreSQL advisory lock is held for the whole run, and an experiment does not
start while an earlier evaluation investigation is unfinished. The synthetic
data is reseeded once, at the start: the supporting records of every scenario
lie at least four days inside the tools' seven-day lookbacks, and the records
that must stay hidden only grow older, so an experiment of a few hours sees the
same evidence for every case.

Each case is queued as an ordinary investigation, started by a dedicated local
evaluation engineer through the same authorization check and job queue as the
API, and executed by the running worker and MCP server with real inference.
By default, the cases run one after another, and no case is queued while an
evaluation investigation is unfinished in the database. With a higher
``concurrency``, up to that many cases run at once. Either way, after a case
that did not finish, or that failed in any way once it may have been queued, no
further case is queued; the remaining cases are recorded as task errors and the
experiment is incomplete.

The runner only waits and reads what the investigation recorded:

- the investigation, its job, its accepted diagnosis, and its evidence from
  PostgreSQL;
- the workflow's counters, stop reason, rejected decisions, executed tool
  calls, with their arguments, and semantic validations, from the transitions
  between its LangGraph checkpoints;
- its LLM calls, token counts, served models, tool call spans, and execution
  time from its Phoenix traces, per execution attempt, with the LLM calls,
  tokens, inference time, and served models also split by inference role.

Each trace measurement is labeled ``complete``, ``partial``, or
``unavailable``; unavailable values are ``None``, never zero. Once the cases
ran, the deterministic evaluators of ``evaluation_scores`` evaluate every run,
and Phoenix stores their results as the runs' annotations.

A failed investigation is a valid result. Phoenix's task retries are disabled,
since a retry would queue another investigation.
"""

import hashlib
import logging
import math
import subprocess
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from evaluation_datasets import (
    DatasetMismatchError,
    GroundTruth,
    PhoenixDatasetStore,
    dataset_examples,
    dataset_name,
    examples_sha256,
    upload_datasets,
)
from evaluation_judgments import (
    Judge,
    build_judgments,
    endpoint_origin,
    evaluator_metadata,
)
from evaluation_scores import (
    EVALUATOR_NAMES,
    EXACT_TOLERANCE,
    build_evaluators,
    experiment_anchor,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres import PostgresSaver
from local_database import (
    enforce_local_database,
    require_local_checkpoint_destinations,
    require_local_target,
)
from phoenix.client import Client
from phoenix.client.experiments import create_evaluator
from phoenix.client.resources.experiments.types import DRY_RUN
from seed_synthetic import DATASET, seed_synthetic_data, synthetic_record_id
from sqlalchemy import Engine, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.models import ApiKey
from agentic_technical_intelligence.customers.accounts import find_customer_id
from agentic_technical_intelligence.identity.authorization import require_customer_access
from agentic_technical_intelligence.identity.models import (
    CustomerAccessAssignment,
    Engineer,
    EngineerRole,
    Role,
)
from agentic_technical_intelligence.inference.config import InferenceSettings, ValidatorSettings
from agentic_technical_intelligence.inference.tracing import ROLE, InferenceRole
from agentic_technical_intelligence.investigations import decisions, diagnosis, semantic_validation
from agentic_technical_intelligence.investigations.checkpoints import connect_checkpoint_database
from agentic_technical_intelligence.investigations.job_queue import enqueue_job
from agentic_technical_intelligence.investigations.limits import InvestigationLimits
from agentic_technical_intelligence.investigations.models import (
    DiagnosisRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)
from agentic_technical_intelligence.investigations.workflow import WORKFLOW_VERSION, build_workflow
from agentic_technical_intelligence.telemetry import PHOENIX_PROJECT_NAME

logger = logging.getLogger("agentic_technical_intelligence.evaluation_runs")

REPOSITORY = Path(__file__).resolve().parents[1]
# Not an HTTPS URL, so the API's OIDC configuration can never produce this issuer.
EVALUATION_ISSUER = "urn:ati:local-evaluation"
EVALUATION_SUBJECT = "local-evaluation"
EVALUATION_ENGINEER_ID = uuid.UUID("00000000-0000-0000-0000-0000000e7a10")
# The PostgreSQL advisory lock that one running experiment holds.
EVALUATION_LOCK_KEY = 0x6174_6965_7661_6C31
POLL_INTERVAL_SECONDS = 2.0
DEFAULT_CLAIM_TIMEOUT_SECONDS = 120.0
# Time a case may need beyond its claim wait and its investigation's time limits, for a lease's
# recovery after a lost worker, the final transaction, and polling.
CASE_TIMEOUT_MARGIN_SECONDS = 180.0
TRACE_WAIT_SECONDS = 30.0
MAX_TRACE_SPANS = 2000
TERMINAL_INVESTIGATION = frozenset({InvestigationStatus.COMPLETED, InvestigationStatus.FAILED})
TERMINAL_JOB = frozenset({JobStatus.COMPLETED, JobStatus.FAILED})
ATTEMPT_SPAN = "investigation_attempt"
TOOL_CALL_SPAN_PREFIX = "tool_call "
# Set on an LLM span only once the server answered; see inference.tracing.record_result.
SUCCESS_ATTRIBUTE = "inference.reasoning_exposed"

# Traced LLM calls without an inference role: requests outside any role, and traces recorded
# before roles were.
UNATTRIBUTED_ROLE = "unattributed"

Clock = Callable[[], float]
Sleep = Callable[[float], None]


def default_case_timeout(
    limits: InvestigationLimits, claim_timeout_seconds: float = DEFAULT_CLAIM_TIMEOUT_SECONDS
) -> float:
    """Return how long to wait for a case by default, so the investigation's own limits end it.

    A case's wait starts when it is queued. A worker can claim the job up to
    the claim timeout later; the investigation then collects evidence until
    its duration limit, and its assessment has its own deadline after that.
    Neither limit is reset by recovery, so the case can take their sum, plus
    ``CASE_TIMEOUT_MARGIN_SECONDS``.

    Args:
        limits: The investigation limits the workers use.
        claim_timeout_seconds: How long a case's job may stay unclaimed.

    Returns:
        The case timeout in seconds: 1,500 with the default limits.
    """
    return (
        claim_timeout_seconds
        + limits.max_duration_seconds
        + limits.max_assessment_seconds
        + CASE_TIMEOUT_MARGIN_SECONDS
    )


DEFAULT_CASE_TIMEOUT_SECONDS = default_case_timeout(InvestigationLimits())


class EvaluationRefusedError(Exception):
    """Raised, before any case is queued, when an experiment must not start."""


class ExperimentHaltedError(Exception):
    """Raised for a case that is not queued because an earlier case did not finish."""


@dataclass(frozen=True)
class RunSettings:
    """How an experiment runs its cases.

    Attributes:
        case_timeout_seconds: How long to wait for a case's investigation to finish.
        claim_timeout_seconds: How long a case's job may stay unclaimed, which
            usually means that no worker is running.
        trace_wait_seconds: How long to wait for a finished case's traces.
        concurrency: How many cases may run at once. More than the running
            workers leaves cases waiting, which can reach the claim timeout.
        num_workers: The configured worker processes, recorded with the results;
            ``None`` if unknown.

    Raises:
        ValueError: If a duration is not a positive, finite number of seconds,
            or the concurrency is below one.
    """

    case_timeout_seconds: float = DEFAULT_CASE_TIMEOUT_SECONDS
    claim_timeout_seconds: float = DEFAULT_CLAIM_TIMEOUT_SECONDS
    trace_wait_seconds: float = TRACE_WAIT_SECONDS
    concurrency: int = 1
    num_workers: int | None = None

    def __post_init__(self) -> None:
        for name in ("case_timeout_seconds", "claim_timeout_seconds", "trace_wait_seconds"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive, finite number, got {value}.")
        if self.concurrency < 1:
            raise ValueError(f"concurrency must be at least 1, got {self.concurrency}.")


# Safety


@contextmanager
def evaluation_lock(engine: Engine) -> Generator[None]:
    """Hold the evaluation advisory lock, so only one experiment runs at a time.

    Raises:
        EvaluationRefusedError: If another experiment holds the lock.
    """
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        acquired = connection.execute(
            select(func.pg_try_advisory_lock(EVALUATION_LOCK_KEY))
        ).scalar_one()
        if not acquired:
            raise EvaluationRefusedError("Another evaluation experiment is running.")
        try:
            yield
        finally:
            connection.execute(select(func.pg_advisory_unlock(EVALUATION_LOCK_KEY)))


def require_no_unfinished_cases(session_factory: sessionmaker[Session]) -> None:
    """Refuse to start while an earlier evaluation investigation is unfinished.

    Raises:
        EvaluationRefusedError: If the evaluation engineer started an
            investigation that is still pending or running.
    """
    with session_factory() as session:
        unfinished = session.scalars(
            select(Investigation.id).where(
                Investigation.created_by_engineer_id == EVALUATION_ENGINEER_ID,
                Investigation.status.not_in(TERMINAL_INVESTIGATION),
            )
        ).all()
    if unfinished:
        raise EvaluationRefusedError(
            f"Evaluation investigations are unfinished: {', '.join(map(str, unfinished))}. Let "
            "a worker finish them before starting another experiment."
        )


def ensure_evaluation_engineer(
    session_factory: sessionmaker[Session], customer_references: Iterable[str]
) -> None:
    """Create the local evaluation engineer if needed and assign it the customers.

    Assignments are only added. The engineer has the ``support_engineer``
    role, and its OIDC issuer is not an HTTPS URL, so no sign-in can ever
    authenticate as it. Nothing is granted unless the engineer with the
    reserved ID has exactly that identity.

    Raises:
        EvaluationRefusedError: If the reserved ID belongs to another identity.
        RuntimeError: If a customer does not exist; seed the synthetic data first.
    """
    with session_factory.begin() as session:
        session.execute(
            insert(Engineer)
            .values(
                id=EVALUATION_ENGINEER_ID,
                oidc_issuer=EVALUATION_ISSUER,
                oidc_subject=EVALUATION_SUBJECT,
                display_name="Local Evaluation Engineer",
            )
            .on_conflict_do_nothing()
        )
        engineer = session.get(Engineer, EVALUATION_ENGINEER_ID)
        if engineer is None or (engineer.oidc_issuer, engineer.oidc_subject) != (
            EVALUATION_ISSUER,
            EVALUATION_SUBJECT,
        ):
            raise EvaluationRefusedError(
                f"Engineer {EVALUATION_ENGINEER_ID} is not the local evaluation engineer; "
                "nothing was granted."
            )
        session.execute(
            insert(EngineerRole)
            .values(engineer_id=EVALUATION_ENGINEER_ID, role=Role.SUPPORT_ENGINEER)
            .on_conflict_do_nothing()
        )
        for reference in customer_references:
            customer_id = find_customer_id(session, reference)
            if customer_id is None:
                raise RuntimeError(f"Customer {reference} does not exist.")
            session.execute(
                insert(CustomerAccessAssignment)
                .values(engineer_id=EVALUATION_ENGINEER_ID, customer_id=customer_id)
                .on_conflict_do_nothing()
            )


# Queueing and waiting


def queue_case(
    session_factory: sessionmaker[Session], customer_reference: str, problem_description: str
) -> uuid.UUID:
    """Create a pending investigation started by the evaluation engineer, and queue its job.

    Returns:
        The investigation's ID.

    Raises:
        CustomerAccessDeniedError: If the evaluation engineer may not access the
            customer, which the API would also reject.
    """
    with session_factory.begin() as session:
        customer_id = find_customer_id(session, customer_reference)
        require_customer_access(session, EVALUATION_ENGINEER_ID, customer_id)
        investigation = Investigation(
            customer_id=customer_id,
            customer_reference=customer_reference,
            created_by_engineer_id=EVALUATION_ENGINEER_ID,
            problem_description=problem_description,
        )
        session.add(investigation)
        session.flush()
        enqueue_job(session, investigation.id)
        return investigation.id


def _job(session: Session, investigation_id: uuid.UUID) -> Job:
    """Return the investigation's latest job."""
    job = session.scalars(
        select(Job).where(Job.investigation_id == investigation_id).order_by(Job.id.desc())
    ).first()
    if job is None:
        raise RuntimeError(f"Investigation {investigation_id} has no job.")
    return job


def _run_state(session: Session, investigation_id: uuid.UUID) -> tuple[bool, bool]:
    """Return whether the investigation finished, and whether its job was ever claimed."""
    investigation = session.get(Investigation, investigation_id)
    job = _job(session, investigation_id)
    finished = (
        investigation is not None
        and investigation.status in TERMINAL_INVESTIGATION
        and job.status in TERMINAL_JOB
    )
    return finished, job.attempts > 0


def wait_for_case(
    session_factory: sessionmaker[Session],
    investigation_id: uuid.UUID,
    settings: RunSettings,
    clock: Clock = time.monotonic,
    sleep: Sleep = time.sleep,
) -> str:
    """Wait until a case's investigation finishes, its job stays unclaimed, or time runs out.

    Returns:
        ``finished``; ``not_claimed`` if no worker claimed the job within the
        claim timeout; or ``timed_out`` if it did not finish within the case
        timeout. An unfinished investigation stays queued or keeps running.
    """
    started = clock()
    while True:
        with session_factory() as session:
            finished, claimed = _run_state(session, investigation_id)
        if finished:
            return "finished"
        waited = clock() - started
        if not claimed and waited >= settings.claim_timeout_seconds:
            return "not_claimed"
        if waited >= settings.case_timeout_seconds:
            return "timed_out"
        sleep(POLL_INTERVAL_SECONDS)


# Investigation records


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _evidence(session: Session, investigation_id: uuid.UUID) -> list[dict[str, Any]]:
    records = session.scalars(
        select(EvidenceRecord)
        .where(EvidenceRecord.investigation_id == investigation_id)
        .order_by(EvidenceRecord.created_at, EvidenceRecord.id)
    )
    return [
        {
            "id": str(record.id),
            "customer_id": str(record.customer_id),
            "source": record.source,
            "outcome": record.outcome,
            "summary": record.summary,
            "observed_at": _iso(record.observed_at),
            "data": record.data,
        }
        for record in records
    ]


def _database_record(session: Session, investigation_id: uuid.UUID) -> dict[str, Any]:
    investigation = session.get(Investigation, investigation_id)
    if investigation is None:
        raise RuntimeError(f"Investigation {investigation_id} does not exist.")
    job = _job(session, investigation_id)
    accepted = session.get(DiagnosisRecord, investigation_id)
    return {
        "investigation_id": str(investigation_id),
        "customer_id": str(investigation.customer_id),
        "investigation": {
            "status": str(investigation.status),
            "result": investigation.result,
            "validation_outcome": investigation.validation_outcome,
            "created_at": _iso(investigation.created_at),
            "updated_at": _iso(investigation.updated_at),
        },
        "job": {
            "id": job.id,
            "status": str(job.status),
            "attempts": job.attempts,
            "started_at": _iso(job.started_at),
            "completed_at": _iso(job.completed_at),
        },
        "diagnosis": accepted.content if accepted is not None else None,
        "evidence": _evidence(session, investigation_id),
    }


def _counter(values: Mapping[str, Any], name: str) -> int:
    return int(values.get(name) or 0)


def _executed_call(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Return the tool call executed between two checkpoints, with the evidence it recorded.

    A call that the investigation's deadline ended records no evidence.
    """
    pending = before.get("pending_call") or {}
    added = list(after.get("evidence", []))[len(before.get("evidence", [])) :]
    result = added[0] if added else None
    return {
        "name": pending.get("name"),
        "arguments": pending.get("arguments"),
        "evidence_id": result["id"] if result else None,
        "outcome": result.get("outcome") if result else None,
    }


# Recorded when the validator's deterministic checks rejected the candidate before any request.
CANDIDATE_REJECTED = "candidate_rejected"


def _validation_step(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    """Return the semantic validation a ``validate`` step checkpointed, without its feedback.

    The feedback is untrusted model output; it stays in the checkpoints. A
    candidate that failed the validator's deterministic checks records no
    validation, only the ``diagnosis_failed`` stop reason.
    """
    record = new.get("validation") or {}
    if new.get("stop_reason") == "diagnosis_failed" and record == (old.get("validation") or {}):
        return {"failure": CANDIDATE_REJECTED, "reason": None}
    if "verdict" in record:
        return {"verdict": record["verdict"], "evidence_ids": list(record.get("evidence_ids", []))}
    return {"failure": record.get("failure"), "reason": record.get("reason")}


def _validation_record(
    final: Mapping[str, Any], validations: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Return the semantic validation of the final checkpoint, or ``None`` before workflow 3."""
    if "semantic_revisions" not in final:
        return None
    return {
        "outcome": final.get("validation_outcome"),
        "rejected": bool(final.get("rejected")),
        "semantic_revisions": _counter(final, "semantic_revisions"),
        "validations": validations,
    }


def workflow_record(snapshots: Sequence[Any]) -> dict[str, Any] | None:
    """Return the workflow's counters, durable tool calls, and validations from its checkpoints.

    A tool call counts as executed where the workflow's ``tool_calls`` counter
    increased between two checkpoints, and a decision as rejected where the
    consecutive-rejection counter increased; the counter resets after an
    accepted decision. A selected call that was never executed, for example
    because the deadline passed first, is therefore not counted. A call
    executed by an attempt that was interrupted before its checkpoint is
    executed again on recovery and counted once; such repeats appear only in
    the traces, as tool call spans.

    A semantic validation counts where a checkpoint whose next step is
    ``validate`` is followed by another: its verdict and the evidence it
    referenced, or its technical failure. The validator's feedback is left
    out. A validation interrupted before its checkpoint is repeated on
    recovery and counted once; its requests appear only in the traces.

    Args:
        snapshots: The investigation's checkpoints, oldest first.

    Returns:
        The final stop reason and counters, the rejected decisions, the
        executed tool calls, oldest first, and the semantic validation:
        ``None`` for workflows that predate it. ``None`` without checkpoints.
    """
    if not snapshots:
        return None
    calls, rejected, validations = [], 0, []
    for before, after in zip(snapshots, snapshots[1:], strict=False):
        old, new = before.values, after.values
        if _counter(new, "tool_calls") > _counter(old, "tool_calls"):
            calls.append(_executed_call(old, new))
        rejected += max(
            0, _counter(new, "rejected_decisions") - _counter(old, "rejected_decisions")
        )
        if "validate" in (getattr(before, "next", None) or ()):
            validations.append(_validation_step(old, new))
    final = snapshots[-1].values
    return {
        "workflow_version": final.get("workflow_version"),
        "status": final.get("status"),
        "stop_reason": final.get("stop_reason"),
        "steps": final.get("steps"),
        "tool_calls": final.get("tool_calls"),
        "rejected_decisions": rejected,
        "tool_call_history": calls,
        "validation": _validation_record(final, validations),
    }


def _checkpoint_snapshots(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> list[Any]:
    engine = session_factory.kw["bind"]
    with connect_checkpoint_database(engine) as connection:
        # Not pooled by the engine, so not checked by enforce_local_database's hook.
        require_local_target(connection.info)
        workflow = build_workflow(PostgresSaver(connection))
        config: RunnableConfig = {"configurable": {"thread_id": str(investigation_id)}}
        return list(reversed(list(workflow.get_state_history(config))))


def collect_run_record(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> dict[str, Any]:
    """Return what an investigation recorded in PostgreSQL and its checkpoints.

    Args:
        session_factory: Creates the session; its engine's database also
            stores the checkpoints.
        investigation_id: The investigation.

    Returns:
        The investigation, its job, accepted diagnosis, and evidence, and its
        workflow record, which is ``None`` if it has no checkpoints, such as an
        investigation that was never executed.
    """
    with session_factory() as session:
        record = _database_record(session, investigation_id)
    record["workflow"] = workflow_record(_checkpoint_snapshots(session_factory, investigation_id))
    return record


# Traces


def _seconds(span: Mapping[str, Any]) -> float:
    start = datetime.fromisoformat(span["start_time"])
    return (datetime.fromisoformat(span["end_time"]) - start).total_seconds()


def _attributes(span: Mapping[str, Any]) -> Mapping[str, Any]:
    return span.get("attributes") or {}


def _has_usage(span: Mapping[str, Any]) -> bool:
    return "llm.token_count.total" in _attributes(span)


def _tokens(llm_spans: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counted = [s for s in llm_spans if _has_usage(s)]
    return {
        key: sum(int(_attributes(s).get(f"llm.token_count.{key}", 0)) for s in counted)
        for key in ("prompt", "completion", "total")
    }


def _served_models(llm_spans: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the models named by successful responses, not by failed requests."""
    return sorted(
        {
            _attributes(s)["llm.model_name"]
            for s in llm_spans
            if SUCCESS_ATTRIBUTE in _attributes(s) and "llm.model_name" in _attributes(s)
        }
    )


def _role(span: Mapping[str, Any]) -> str:
    return str(_attributes(span).get(ROLE) or UNATTRIBUTED_ROLE)


def _role_measurement(llm_spans: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure one inference role's LLM calls: their count, usage, total duration, and models."""
    return {
        "llm_calls": len(llm_spans),
        "llm_calls_with_usage": sum(1 for s in llm_spans if _has_usage(s)),
        "tokens": _tokens(llm_spans),
        "inference_seconds": round(sum(_seconds(s) for s in llm_spans), 3),
        "served_models": _served_models(llm_spans),
    }


def _attempt_measurement(root: Mapping[str, Any], spans: Sequence[Any]) -> dict[str, Any]:
    """Measure one execution attempt from the spans of its trace."""
    llm = [s for s in spans if s.get("span_kind") == "LLM"]
    by_role: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for span in llm:
        by_role[_role(span)].append(span)
    return {
        "trace_id": root["context"]["trace_id"],
        "attempt": _attributes(root).get("job.attempt"),
        "outcome": _attributes(root).get("attempt.outcome"),
        "execution_seconds": round(_seconds(root), 3),
        "llm_calls": len(llm),
        "llm_calls_with_usage": sum(1 for s in llm if _has_usage(s)),
        "successful_llm_calls": sum(1 for s in llm if SUCCESS_ATTRIBUTE in _attributes(s)),
        "tokens": _tokens(llm),
        "tool_call_spans": sum(1 for s in spans if s["name"].startswith(TOOL_CALL_SPAN_PREFIX)),
        "served_models": _served_models(llm),
        "roles": {role: _role_measurement(by_role[role]) for role in sorted(by_role)},
    }


def _measured(status: str, value: Any) -> dict[str, Any]:
    return {"status": status, "value": value if status != "unavailable" else None}


def _token_status(trace_status: str, measured: Sequence[Mapping[str, Any]]) -> str:
    """Return the status of token totals over attempts, or over one role's part of each."""
    with_usage = sum(m["llm_calls_with_usage"] for m in measured)
    if trace_status == "unavailable" or with_usage == 0:
        return "unavailable"
    if trace_status == "partial" or with_usage < sum(m["llm_calls"] for m in measured):
        return "partial"
    return "complete"


def _token_totals(measured: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    calls = sum(m["llm_calls"] for m in measured)
    return {
        **{key: sum(m["tokens"][key] for m in measured) for key in ("prompt", "completion")},
        "total": sum(m["tokens"]["total"] for m in measured),
        "llm_calls_without_usage": calls - sum(m["llm_calls_with_usage"] for m in measured),
    }


def _role_totals(status: str, attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Total each inference role's measurements over the attempts, each with its status.

    The roles' calls, tokens, and inference time add up to the totals of all
    LLM calls. Inference time is the sum of the role's request durations.
    """
    roles = sorted({role for a in attempts for role in a["roles"]})
    totals = {}
    for role in roles:
        parts = [a["roles"][role] for a in attempts if role in a["roles"]]
        totals[role] = {
            "llm_calls": _measured(status, sum(p["llm_calls"] for p in parts)),
            "tokens": _measured(_token_status(status, parts), _token_totals(parts)),
            "inference_seconds": _measured(
                status, round(sum(p["inference_seconds"] for p in parts), 3)
            ),
            "served_models": sorted({m for p in parts for m in p["served_models"]}),
        }
    return totals


def _attempt_reasons(traced: Sequence[Any], expected: int, finished: bool) -> list[str]:
    """Reconcile the traced attempt numbers with the job's attempts, explaining any mismatch."""
    expected_numbers = set(range(1, expected + 1))
    reasons = [f"Attempt {n} was not traced." for n in sorted(expected_numbers - set(traced))]
    reasons += [
        f"Attempt {n!r} was traced, but the job recorded {expected} attempts."
        for n in traced
        if n not in expected_numbers
    ]
    reasons += [
        f"Attempt {n} has {traced.count(n)} traces."
        for n in sorted(expected_numbers)
        if traced.count(n) > 1
    ]
    if not finished:
        reasons.append("The investigation had not finished when its traces were read.")
    return reasons


def trace_measurements(
    spans: Sequence[Mapping[str, Any]], expected_attempts: int, finished: bool = True
) -> dict[str, Any]:
    """Measure an investigation from its session's spans, attributed to each attempt.

    Spans are grouped by trace; each execution attempt is one trace, rooted
    at an ``investigation_attempt`` span. The trace is ``complete`` only if
    the investigation finished, the traced attempt numbers are exactly the
    job's attempts, each traced once, and no span lacks a root. It is
    ``unavailable`` if no attempt was traced, and ``partial`` otherwise: then
    every rooted attempt is still measured, and ``reasons`` lists each
    mismatch. Spans of a trace whose root is missing are counted, but not
    measured. Even a complete trace cannot show that every child span was
    exported.

    Token totals are ``partial`` if some LLM calls, such as failed ones,
    recorded no usage, and ``unavailable`` if none did.

    ``roles`` splits the LLM calls, tokens, inference time, and served models
    by the calls' ``inference.role``: ``decision``, ``assessment``, or
    ``validation``, and ``unattributed`` for calls without one. Each role's
    token totals have their own status.

    Args:
        spans: The spans whose session ID is the investigation ID.
        expected_attempts: The job's execution attempts.
        finished: Whether the investigation had finished, so that no further
            attempt or span can follow.

    Returns:
        The trace status and the reasons for any shortfall, each attempt's
        measurements, and the totals, each with its own status, also by role.
    """
    by_trace: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for span in spans:
        by_trace[span["context"]["trace_id"]].append(span)
    attempts, unrooted = [], 0
    for trace_spans in by_trace.values():
        roots = [s for s in trace_spans if s["name"] == ATTEMPT_SPAN]
        if roots:
            attempts.append(_attempt_measurement(roots[0], trace_spans))
        else:
            unrooted += len(trace_spans)
    attempts.sort(key=lambda a: (not isinstance(a["attempt"], int), str(a["attempt"])))
    reasons = _attempt_reasons([a["attempt"] for a in attempts], expected_attempts, finished)
    if unrooted:
        reasons.append(f"{unrooted} spans belong to traces whose attempt span is missing.")
    if len(spans) >= MAX_TRACE_SPANS:
        reasons.append(f"The span limit of {MAX_TRACE_SPANS} was reached.")
    status = "unavailable" if not attempts else "partial" if reasons else "complete"

    def total(key: str) -> Any:
        return sum(a[key] for a in attempts)

    return {
        "status": status,
        "reasons": reasons or ([] if attempts else ["No attempt was traced."]),
        "expected_attempts": expected_attempts,
        "unrooted_spans": unrooted,
        "attempts": attempts,
        "execution_seconds": _measured(status, round(total("execution_seconds"), 3)),
        "llm_calls": _measured(status, total("llm_calls")),
        "tool_call_spans": _measured(status, total("tool_call_spans")),
        "tokens": _measured(_token_status(status, attempts), _token_totals(attempts)),
        "served_models": sorted({m for a in attempts for m in a["served_models"]}),
        "roles": _role_totals(status, attempts),
    }


def _session_spans(client: Client, investigation_id: uuid.UUID) -> list[Any]:
    return list(
        client.spans.get_spans(
            project_identifier=PHOENIX_PROJECT_NAME,
            attributes={"session.id": str(investigation_id)},
            limit=MAX_TRACE_SPANS,
            timeout=30,
        )
    )


def _attempts_traced(spans: Sequence[Any], attempts: int) -> bool:
    return sum(1 for s in spans if s.get("name") == ATTEMPT_SPAN) >= attempts


def collect_trace_record(
    client: Client,
    investigation_id: uuid.UUID,
    attempts: int,
    finished: bool,
    wait_seconds: float,
    clock: Clock = time.monotonic,
    sleep: Sleep = time.sleep,
) -> dict[str, Any]:
    """Read and measure an investigation's traces, waiting for their export to settle.

    Spans are read until every attempt's root has arrived and two reads in a
    row return the same number of spans, or until ``wait_seconds`` pass. Any
    failure to read, decode, or measure the spans is reported as an
    unavailable trace with its reason, so the investigation's database and
    checkpoint records are kept.

    Args:
        client: The Phoenix client.
        investigation_id: The investigation, which is its traces' session ID.
        attempts: Its job's execution attempts, each of which is one trace.
        finished: Whether the investigation had finished.
        wait_seconds: How long to wait for the traces to arrive.
        clock: Measures the wait.
        sleep: Pauses between reads.

    Returns:
        The measurements of ``trace_measurements``.
    """
    started, previous = clock(), -1
    try:
        while True:
            spans = _session_spans(client, investigation_id)
            settled = _attempts_traced(spans, attempts) and len(spans) == previous
            if settled or clock() - started >= wait_seconds:
                break
            previous = len(spans)
            sleep(POLL_INTERVAL_SECONDS)
        return trace_measurements(spans, attempts, finished)
    except Exception as exc:  # Any failure leaves the case's other records intact.
        logger.warning(
            "Trace collection failed: investigation_id=%s error=%s",
            investigation_id,
            type(exc).__name__,
        )
        measured = trace_measurements([], attempts)
        return {**measured, "reasons": [f"Reading traces failed: {type(exc).__name__}."]}


def _model_match(requested: str, served: Sequence[str]) -> dict[str, Any]:
    return {
        "requested": requested,
        "served": list(served),
        "matches": list(served) == [requested] if served else None,
    }


def model_check(primary: str, validator: str, trace: Mapping[str, Any]) -> dict[str, Any]:
    """Compare each requested model with the models that its role's successful responses named.

    The primary model serves the decision and assessment requests, and any
    request without a role; the validator model serves the validation
    requests. Failed requests record only the requested model, so they never
    count as observed. A model's ``matches`` is ``None`` when none of its
    responses was traced, and the overall ``matches`` is ``False`` if either
    differs, ``True`` if each traced model matches, and ``None`` if neither was
    traced.

    Args:
        primary: The configured primary model.
        validator: The configured validator model, which may be the primary one.
        trace: The measurements of ``trace_measurements``.
    """
    roles = trace.get("roles") or {}
    served: dict[str, set[str]] = {"primary": set(), "validator": set()}
    for role, measured in roles.items():
        kind = "validator" if role == InferenceRole.VALIDATION.value else "primary"
        served[kind].update(measured.get("served_models", []))
    checks = {
        "primary": _model_match(primary, sorted(served["primary"])),
        "validator": _model_match(validator, sorted(served["validator"])),
    }
    results = [c["matches"] for c in checks.values() if c["matches"] is not None]
    return {**checks, "matches": all(results) if results else None}


# Experiments


def _git(*arguments: str) -> str | None:
    result = subprocess.run(
        ["git", *arguments], cwd=REPOSITORY, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _inference_metadata(inference: InferenceSettings) -> dict[str, Any]:
    return {
        "provider": inference.provider,
        "endpoint": endpoint_origin(inference.base_url),
        "model": inference.model,
        "timeout_seconds": inference.timeout_seconds,
        **asdict(inference.generation),
    }


def experiment_metadata(
    dataset: Mapping[str, Any],
    inference: InferenceSettings,
    validator: ValidatorSettings,
    limits: InvestigationLimits,
    settings: RunSettings,
    seeded_at: datetime,
    anchor: datetime,
) -> dict[str, Any]:
    """Return what reproducing an experiment requires, without credentials.

    The inference, validator, and limit settings are the runner's, read from
    the same environment the worker is expected to use; each case's traces
    record the models the worker's responses actually came from.

    Args:
        dataset: The dataset's name, Phoenix IDs, version, split, and content hash.
        inference: The configured inference settings; the API key is never
            recorded, and the endpoint is the base URL's origin only.
        validator: The configured semantic validator settings, recorded the
            same way, with its input budget and context window.
        limits: The configured investigation limits.
        settings: How the cases run.
        seeded_at: When the synthetic data was reseeded for the experiment.
        anchor: The database time every seeded time was computed from.

    Returns:
        The experiment's metadata.
    """
    status = _git("status", "--porcelain")
    return {
        "dataset": dict(dataset),
        "code": {
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(status) if status is not None else None,
            "workflow_version": WORKFLOW_VERSION,
        },
        "prompts": {
            "decision_system_prompt_sha256": _sha256(decisions.system_prompt()),
            "diagnosis_system_prompt_sha256": _sha256(diagnosis.system_prompt()),
            "validation_system_prompt_sha256": _sha256(semantic_validation.SYSTEM_PROMPT),
        },
        "inference": _inference_metadata(inference),
        "validator": {
            **_inference_metadata(validator.inference),
            "max_input_tokens": validator.max_input_tokens,
            "context_window_tokens": validator.context_window_tokens,
        },
        "limits": asdict(limits),
        "run": {
            **asdict(settings),
            "synthetic_data_seeded_at": seeded_at.isoformat(),
            "synthetic_data_anchor": anchor.isoformat(),
            "evaluation_engineer_issuer": EVALUATION_ISSUER,
            "task_retries": 0,
        },
    }


def run_case(
    session_factory: sessionmaker[Session],
    client: Client,
    example_input: Mapping[str, Any],
    models: tuple[str, str],
    settings: RunSettings,
    halt: "ExperimentHalt",
) -> dict[str, Any]:
    """Run one case through the worker and return everything it recorded.

    An investigation that did not finish halts the experiment at once, before
    its records and traces are collected. ``models`` are the configured
    primary and validator models, which the model check compares with the
    traced ones.

    Returns:
        The case's scenario ID, ``run_status`` (see ``wait_for_case``), the
        wall time from queueing to the end of the wait, the investigation's
        records, its trace measurements, and the model check.

    Raises:
        ExperimentHaltedError: If the experiment was halted before the case was queued.
    """
    scenario_id = example_input["scenario_id"]
    with halt.admission(scenario_id):
        started = time.monotonic()
        investigation_id = queue_case(
            session_factory,
            example_input["customer_reference"],
            example_input["problem_description"],
        )
    logger.info(
        "Evaluation case queued: scenario_id=%s investigation_id=%s",
        example_input["scenario_id"],
        investigation_id,
    )
    run_status = wait_for_case(session_factory, investigation_id, settings)
    if run_status != "finished":
        halt.halt(unfinished_reason(scenario_id, investigation_id))
    elapsed = round(time.monotonic() - started, 3)
    record = collect_run_record(session_factory, investigation_id)
    trace = collect_trace_record(
        client,
        investigation_id,
        record["job"]["attempts"],
        run_status == "finished",
        settings.trace_wait_seconds,
    )
    check = model_check(*models, trace)
    logger.info(
        "Evaluation case finished: scenario_id=%s investigation_id=%s run_status=%s status=%s "
        "stop_reason=%s validation_outcome=%s attempts=%d elapsed_seconds=%.1f trace=%s "
        "model_matches=%s",
        example_input["scenario_id"],
        investigation_id,
        run_status,
        record["investigation"]["status"],
        (record["workflow"] or {}).get("stop_reason"),
        record["investigation"]["validation_outcome"],
        record["job"]["attempts"],
        elapsed,
        trace["status"],
        check["matches"],
    )
    for kind in ("primary", "validator"):
        if check[kind]["matches"] is False:
            logger.warning(
                "Served model differs from the requested %s model: investigation_id=%s "
                "requested=%s served=%s",
                kind,
                investigation_id,
                check[kind]["requested"],
                check[kind]["served"],
            )
    return {
        "scenario_id": example_input["scenario_id"],
        "run_status": run_status,
        "elapsed_seconds": elapsed,
        **record,
        "trace": trace,
        "model_check": check,
    }


def verified_content_hash(
    label: str, pinned: Sequence[Mapping[str, Any]], expected: Sequence[Mapping[str, Any]]
) -> str:
    """Return the content hash of the examples an experiment runs on, if they are the expected ones.

    Args:
        label: Names the dataset version in the error.
        pinned: The examples of the version-pinned dataset passed to the experiment.
        expected: The examples built from the scenario files.

    Returns:
        The examples' content hash.

    Raises:
        DatasetMismatchError: If the hashes differ.
    """
    content_hash = examples_sha256(pinned)
    if content_hash != examples_sha256(expected):
        raise DatasetMismatchError(
            f"Phoenix dataset {label} holds other examples than the scenario files."
        )
    return content_hash


class ExperimentHalt:
    """Stops an experiment from queueing cases, synchronized with their admission.

    The admission lock covers a case's halt check together with the database
    write that queues its investigation. A halt is published before it waits
    for that lock, so a case already waiting for admission is refused even if
    it gets the lock first. Only an admission that passed its check before
    then can still finish; its case is queued and runs as an active one. Once
    ``halt`` returns, that write has ended too.
    """

    def __init__(self) -> None:
        self._admission_lock = threading.Lock()
        # Held only to set the reason, never while waiting for the admission lock.
        self._reason_lock = threading.Lock()
        self.reason: str | None = None

    def halt(self, reason: str) -> None:
        """Halt the experiment, then wait for an admission in progress; the first reason is kept."""
        self._publish(reason)
        with self._admission_lock:
            pass

    @contextmanager
    def admission(self, scenario_id: str) -> Generator[None]:
        """Hold the lock while a case's investigation is queued.

        A failure inside halts the experiment before another case is admitted,
        since the investigation may have been queued anyway.

        Raises:
            ExperimentHaltedError: If the experiment is halted.
        """
        with self._admission_lock:
            self.check()
            try:
                yield
            except BaseException as exc:
                self._publish(failure_reason(scenario_id, exc))
                raise

    def check(self) -> None:
        """Raise ``ExperimentHaltedError`` if the experiment is halted."""
        if self.reason is not None:
            raise ExperimentHaltedError(f"Not queued: {self.reason}.")

    def _publish(self, reason: str) -> None:
        with self._reason_lock:
            if self.reason is not None:
                return
            self.reason = reason
        logger.error("Evaluation halted: %s", reason)


def failure_reason(scenario_id: str, exc: BaseException) -> str:
    """Return why a case that raised halts the experiment."""
    return (
        f"case {scenario_id} failed with {type(exc).__name__}, and its investigation may "
        "still be active"
    )


def unfinished_reason(scenario_id: str, investigation_id: object) -> str:
    """Return why a case whose investigation did not finish halts the experiment."""
    return f"the investigation of {scenario_id} ({investigation_id}) did not finish"


class CaseQueue:
    """Runs cases until one halts the experiment.

    Before each case, ``gate`` checks whether it may be queued. After a case
    that did not finish, or any failure from the gate onwards, including one
    after its investigation was queued, every later case raises
    ``ExperimentHaltedError`` without being queued. Several threads may run
    cases at once; a halt does not affect the cases already running.

    Args:
        run: Queues a case's investigation, waits for it, and returns its results.
        gate: Raises if a case may not be queued. For cases run one at a time,
            it checks that no evaluation investigation is unfinished.
        halt: The experiment's halt, which ``run`` shares to admit its case and
            to halt as soon as it detects an unfinished investigation.
    """

    def __init__(
        self,
        run: Callable[[Mapping[str, Any]], dict[str, Any]],
        gate: Callable[[], None],
        halt: ExperimentHalt | None = None,
    ) -> None:
        self._run = run
        self._gate = gate
        self._halt = halt or ExperimentHalt()

    @property
    def halted_by(self) -> str | None:
        """Why the experiment is halted, or ``None``."""
        return self._halt.reason

    # Phoenix binds the example's input to the parameter named "input".
    def __call__(self, input: Mapping[str, Any]) -> dict[str, Any]:
        """Run one case, unless an earlier one halted the experiment.

        Raises:
            ExperimentHaltedError: If an earlier case halted the experiment.
        """
        self._halt.check()
        scenario = input["scenario_id"]
        try:
            self._gate()
            output = self._run(input)
        except BaseException as exc:
            self._halt.halt(failure_reason(scenario, exc))
            raise
        if output["run_status"] != "finished":
            self._halt.halt(unfinished_reason(scenario, output["investigation_id"]))
        return output


class ConcurrentCases:
    """Runs up to ``concurrency`` cases at once and hands Phoenix each case's result.

    Phoenix's synchronous client calls its task for one example at a time.
    Each call submits further cases only as slots become free, until its own
    example's case ran. Once the experiment is halted, no case is submitted.
    Nothing is submitted before the first call, so not before Phoenix created
    the experiment.

    Use it as a context manager: leaving it waits for the active cases.

    Args:
        queue: Runs one case.
        inputs: The input of every example; their scenario IDs are unique.
        concurrency: How many cases may run at once.
    """

    def __init__(
        self, queue: CaseQueue, inputs: Sequence[Mapping[str, Any]], concurrency: int
    ) -> None:
        self._queue = queue
        self._waiting = deque(inputs)
        self._concurrency = concurrency
        self._pool = ThreadPoolExecutor(concurrency, thread_name_prefix="evaluation-case")
        self._cases: dict[str, Future[dict[str, Any]]] = {}

    def __enter__(self) -> "ConcurrentCases":
        return self

    def __exit__(self, *_exc: object) -> None:
        self._pool.shutdown(wait=True)

    # Phoenix binds the example's input to the parameter named "input".
    def __call__(self, input: Mapping[str, Any]) -> dict[str, Any]:
        """Return one case's result once it ran, filling free slots meanwhile.

        Raises:
            ExperimentHaltedError: If another case halted the experiment first.
        """
        scenario = input["scenario_id"]
        while True:
            active = self._fill_slots()
            case = self._cases.get(scenario)
            if case is not None and case.done():
                return case.result()
            if case is None and self._queue.halted_by is not None:
                raise ExperimentHaltedError(f"Not queued: {self._queue.halted_by}.")
            wait(active, return_when=FIRST_COMPLETED)

    def _fill_slots(self) -> list[Future[dict[str, Any]]]:
        """Submit waiting cases to the free slots, unless halted, and return the active cases."""
        active = [case for case in self._cases.values() if not case.done()]
        while self._waiting and len(active) < self._concurrency and self._queue.halted_by is None:
            example = self._waiting.popleft()
            case = self._pool.submit(self._queue, example)
            self._cases[example["scenario_id"]] = case
            active.append(case)
        return active


def _peak_overlap(intervals: Sequence[tuple[datetime, datetime | None]]) -> int:
    """Return the most intervals open at one moment; one without an end is still open."""
    # At the same moment, ends (-1) sort before starts (1).
    events = [(start, 1) for start, _ in intervals]
    events += [(end, -1) for _, end in intervals if end is not None]
    running = peak = 0
    for _, change in sorted(events):
        running += change
        peak = max(peak, running)
    return peak


def peak_running_investigations(session_factory: sessionmaker[Session], since: datetime) -> int:
    """Return the most evaluation investigations that workers were running at one moment.

    Measured from the claim and completion times of the jobs in PostgreSQL, so
    queued jobs do not count. A recovered job keeps only its latest claim time,
    so its earlier attempts are not counted: with recovered jobs, this is an
    estimate that can be too low.

    Args:
        session_factory: Creates the session.
        since: A database time before the experiment's first case, such as its
            seeding anchor. Call this while holding the evaluation lock, so that
            no other experiment's investigations are counted.
    """
    with session_factory() as session:
        rows = session.execute(
            select(Job.started_at, Job.completed_at)
            .join(Investigation, Job.investigation_id == Investigation.id)
            .where(
                Investigation.created_by_engineer_id == EVALUATION_ENGINEER_ID,
                Investigation.created_at >= since,
                Job.started_at.is_not(None),
            )
        ).all()
    return _peak_overlap([(row.started_at, row.completed_at) for row in rows])


def execution_metrics(seconds: float, complete: bool, cases: int, peak: int) -> dict[str, Any]:
    """Return the execution metrics of an experiment's task phase.

    Args:
        seconds: The task phase's duration on a monotonic clock: from creating
            the Phoenix experiment until Phoenix stored every case's result,
            including result and trace collection, before any evaluation.
        complete: Whether every case's investigation finished; see ``_summary``.
        cases: The experiment's cases.
        peak: See ``peak_running_investigations``.

    Returns:
        The metrics. An incomplete experiment keeps the time it took, but has
        no throughput: that time includes timeouts, and not every case ran.
    """
    return {
        "complete": complete,
        "execution_seconds": round(seconds, 3),
        "investigations_per_minute": round(cases * 60 / seconds, 3) if complete else None,
        "peak_running_investigations": peak,
    }


def _record_execution(
    http: httpx.Client, experiment_id: str, metadata: Mapping[str, Any], execution: Mapping
) -> None:
    """Add the execution metrics, known only after the cases ran, to the experiment's metadata.

    Raises:
        httpx.HTTPError: If Phoenix does not store them.
    """
    # Phoenix replaces the metadata as a whole.
    response = http.patch(
        f"v1/experiments/{experiment_id}",
        json={"metadata": {**metadata, "execution": dict(execution)}},
    )
    response.raise_for_status()


def _pinned_dataset(
    client: Client, http: httpx.Client, ground_truth: GroundTruth, split: str
) -> tuple[Any, dict[str, Any]]:
    """Return the split's version-pinned Phoenix dataset, verified against the scenario files.

    Raises:
        DatasetMismatchError: If the pinned version's examples differ from the files.
    """
    name = dataset_name(split, ground_truth.version)
    results = upload_datasets(PhoenixDatasetStore(http), ground_truth)
    stored = next(r for r in results if r.name == name)
    dataset = client.datasets.get_dataset(
        dataset=stored.dataset_id, version_id=stored.version_id, timeout=30
    )
    pinned = verified_content_hash(
        f"{name} version {stored.version_id}",
        dataset.examples,
        dataset_examples(ground_truth, split),
    )
    return dataset, {
        "name": name,
        "id": stored.dataset_id,
        "version_id": stored.version_id,
        "dataset_version": ground_truth.version,
        "split": split,
        "examples": len(dataset.examples),
        "content_sha256": pinned,
    }


def seeding_anchor(session_factory: sessionmaker[Session]) -> datetime:
    """Return the database time the synthetic data was last seeded from.

    The seeder computes every time as this anchor minus a fixture's relative
    duration, so a seeded record's time plus its duration recovers it exactly.

    Raises:
        RuntimeError: If the synthetic data is not seeded.
    """
    reference, key = DATASET.api_keys[0]
    with session_factory() as session:
        seeded = session.get(ApiKey, synthetic_record_id(reference, "key", key.slug))
    if seeded is None:
        raise RuntimeError("The synthetic data is not seeded.")
    return seeded.created_at + key.created_ago


SELECTIONS = ("all", "deterministic", "semantic")


def experiment_evaluators(
    anchor: datetime,
    tolerance: timedelta,
    evaluator: InferenceSettings | None,
    selection: str = "all",
    *,
    new_experiment: bool = False,
) -> dict[str, Any]:
    """Return the evaluators to publish, by name: deterministic, semantic, or all.

    The semantic judgments are marked as LLM evaluations in Phoenix. Phoenix
    replaces an experiment's evaluations of the same names, so without an
    evaluator model the judgments are left out, keeping any earlier ones: for
    ``all``, only the deterministic evaluations are published, and
    ``semantic`` is refused. A new experiment has no earlier judgments, so it
    records them as ``unavailable`` instead.

    Args:
        anchor: The seeding anchor of the experiment's synthetic data.
        tolerance: How far a seeded time may differ from the anchor's.
        evaluator: The evaluator model for the semantic judgments, if any.
        selection: One of ``SELECTIONS``.
        new_experiment: Whether the experiment has no evaluations yet.

    Raises:
        ValueError: If ``selection`` is not one of ``SELECTIONS``.
        EvaluationRefusedError: If ``semantic`` is selected for an existing
            experiment without an evaluator model.
    """
    if selection not in SELECTIONS:
        raise ValueError(f"The evaluations must be one of {', '.join(SELECTIONS)}.")
    if evaluator is None and selection == "semantic" and not new_experiment:
        raise EvaluationRefusedError(
            "The semantic judgments need an evaluator model; set EVALUATOR_MODEL and "
            "EVALUATOR_BASE_URL. No evaluation was published."
        )
    evaluators: dict[str, Any] = {}
    if selection in ("all", "deterministic"):
        evaluators |= build_evaluators(anchor, tolerance)
    if selection in ("all", "semantic") and (evaluator is not None or new_experiment):
        judge = Judge(evaluator) if evaluator is not None else None
        evaluators |= {
            name: create_evaluator(kind="LLM", name=name)(function)
            for name, function in build_judgments(judge).items()
        }
    elif selection == "all":
        logger.warning(
            "No evaluator model is configured: the semantic judgments are not published, "
            "and any earlier ones are kept."
        )
    return evaluators


def evaluate_experiment(
    client: Client,
    experiment_id: str,
    evaluator: InferenceSettings | None = None,
    selection: str = "all",
) -> dict[str, Any]:
    """Run the selected evaluators on an experiment's runs, publishing them in Phoenix.

    Existing evaluations of the same names are replaced, except that the
    semantic judgments are left out without an evaluator model; see
    ``experiment_evaluators``. The publication is then verified against what
    Phoenix stored; see ``publication_problems``.

    Args:
        client: The Phoenix client.
        experiment_id: The experiment.
        evaluator: The evaluator model for the semantic judgments, if any.
        selection: Which evaluations to publish; see ``experiment_evaluators``.

    Returns:
        The number of evaluations computed, every publication problem, and
        where the seeding anchor came from.

    Raises:
        ValueError: If the experiment recorded no seeding time, or the
            selection is unknown.
        EvaluationRefusedError: If ``semantic`` is selected without an
            evaluator model; nothing is published.
    """
    experiment = client.experiments.get_experiment(experiment_id=experiment_id)
    anchor, tolerance, source = experiment_anchor(experiment["experiment_metadata"])
    earlier = len(experiment["evaluation_runs"])
    evaluators = experiment_evaluators(anchor, tolerance, evaluator, selection)
    started = datetime.now(UTC)
    evaluated = client.experiments.evaluate_experiment(
        experiment=experiment,
        evaluators=evaluators,
        print_summary=False,
        retries=0,
    )
    # The result lists the earlier evaluations first, then this publication's.
    computed = list(evaluated["evaluation_runs"][earlier:])
    summary = _publication_summary(client, experiment_id, started, computed, tuple(evaluators))
    logger.info(
        "Evaluations published: experiment_id=%s evaluations=%d problems=%d anchor_source=%s",
        experiment_id,
        summary["evaluations"],
        len(summary["evaluation_errors"]),
        source,
    )
    return {**summary, "anchor_source": source}


def _result_key(result: Mapping[str, Any] | None) -> tuple[Any, Any, Any]:
    result = result or {}
    score = result.get("score")
    return (result.get("label"), None if score is None else float(score), result.get("explanation"))


def publication_problems(
    stored: Mapping[str, Any],
    started: datetime,
    computed: Sequence[Any],
    names: Sequence[str] = EVALUATOR_NAMES,
) -> list[str]:
    """Check that Phoenix stored this publication's evaluation of every run under every name.

    The Phoenix client logs a rejected write without failing, an older
    evaluation of the same name can remain after a rejected replacement, and
    another invocation can store the same result meanwhile. So each stored
    run needs, for each of the published ``names``, an evaluation computed by
    this publication without error whose write Phoenix acknowledged, and a
    stored evaluation without error that was written after ``started`` and
    holds the same label, score, and explanation.

    Args:
        stored: The experiment as Phoenix returns it after the publication.
        started: When the publication started.
        computed: The evaluations the publication computed.
        names: The evaluations the publication published.

    Returns:
        A description of every missing, failed, stale, or differing evaluation.
    """
    if not stored["task_runs"]:
        return ["The experiment has no stored runs to evaluate."]
    mine = {(e.experiment_run_id, e.name): e for e in computed}
    kept = {(e.experiment_run_id, e.name): e for e in stored["evaluation_runs"]}
    problems = []
    for run in stored["task_runs"]:
        for name in names:
            key = (run["id"], name)
            problem = _problem(f"{name} of run {run['id']}", mine.get(key), kept.get(key), started)
            if problem is not None:
                problems.append(problem)
    return problems


def _acknowledged(evaluation: Any) -> bool:
    """Return whether Phoenix acknowledged this invocation's write of an evaluation.

    The Phoenix client gives an evaluation the ID Phoenix returns for its
    write; a rejected write is only logged, and keeps the client's
    ``DRY_RUN`` placeholder ID.
    """
    return not str(evaluation.id).startswith(DRY_RUN)


def _problem(where: str, new: Any, old: Any, started: datetime) -> str | None:
    """Return what is wrong with one evaluation's publication, or ``None``."""
    if new is None or new.error:
        return f"{where} was not computed: {new.error if new else 'missing'}."
    if not _acknowledged(new):
        return f"{where} was not acknowledged: Phoenix rejected this publication's write."
    if old is None or old.error:
        return f"{where} was not stored{f': {old.error}' if old else ''}."
    if old.start_time < started:
        return f"{where} was not replaced: Phoenix kept an earlier evaluation."
    if _result_key(old.result) != _result_key(new.result):
        return f"{where} was stored with another result."
    return None


def _publication_summary(
    client: Client,
    experiment_id: str,
    started: datetime,
    computed: Sequence[Any],
    names: Sequence[str],
) -> dict[str, Any]:
    stored = client.experiments.get_experiment(experiment_id=experiment_id)
    return {
        "evaluations": len(computed),
        "evaluation_errors": publication_problems(stored, started, computed, names),
    }


def _summary(ran: Mapping[str, Any], expected: int) -> dict[str, Any]:
    """Summarize the task runs Phoenix stored, and whether the experiment is complete.

    It is complete if Phoenix stored a run for every example, no run is a
    task error, and every case's investigation finished, whatever its outcome.
    """
    runs = list(ran["task_runs"])
    errors = [run.get("error") for run in runs if run.get("error")]
    statuses = [(run.get("output") or {}).get("run_status") for run in runs if not run.get("error")]
    return {
        "experiment_id": ran["experiment_id"],
        "expected_runs": expected,
        "stored_runs": len(runs),
        "task_errors": errors,
        "run_statuses": dict(sorted((s, statuses.count(s)) for s in set(map(str, statuses)))),
        "complete": len(runs) == expected and not errors and set(statuses) <= {"finished"},
    }


def run_experiment(
    session_factory: sessionmaker[Session],
    http: httpx.Client,
    ground_truth: GroundTruth,
    split: str,
    inference: InferenceSettings,
    validator: ValidatorSettings,
    limits: InvestigationLimits,
    settings: RunSettings,
    evaluator: InferenceSettings | None = None,
    clock: Clock = time.monotonic,
) -> dict[str, Any]:
    """Run a split's Phoenix dataset as a Phoenix Experiment of the investigation workflow.

    Args:
        session_factory: Creates the sessions for the local database.
        http: Sends requests to Phoenix.
        ground_truth: The scenarios and split assignments.
        split: The split to run.
        inference: The configured inference settings.
        validator: The configured semantic validator settings.
        limits: The configured investigation limits.
        settings: How the cases run.
        evaluator: The evaluator model for the semantic judgments, if any.
        clock: Measures the task phase.

    Returns:
        The summary of ``_summary``: the experiment's ID, its stored runs,
        task errors, and run statuses, and whether it is complete.

    Raises:
        LocalDatabaseRefusedError: If the database is not local.
        EvaluationRefusedError: If another experiment is running, or an
            evaluation investigation is unfinished.
        DatasetValidationError, DatasetMismatchError, DatasetUploadError: If
            the datasets are invalid or differ from Phoenix's.
        httpx.HTTPError: If Phoenix does not store the execution metrics; the
            experiment's runs and evaluations are kept.
    """
    engine = session_factory.kw["bind"]
    enforce_local_database(engine)
    # Cases are recorded from the checkpoints, over a connection the engine does not pool.
    require_local_checkpoint_destinations(engine)
    with evaluation_lock(engine):
        require_no_unfinished_cases(session_factory)
        client = Client(http_client=http)
        dataset, dataset_info = _pinned_dataset(client, http, ground_truth, split)
        seed_synthetic_data(session_factory)
        seeded_at = datetime.now(UTC)
        anchor = seeding_anchor(session_factory)
        customers = {e["input"]["customer_reference"] for e in dataset.examples}
        ensure_evaluation_engineer(session_factory, customers)
        metadata = experiment_metadata(
            dataset_info, inference, validator, limits, settings, seeded_at, anchor
        )
        metadata["evaluator"] = evaluator_metadata(evaluator) if evaluator is not None else None
        evaluators = experiment_evaluators(anchor, EXACT_TOLERANCE, evaluator, new_experiment=True)
        concurrent = settings.concurrency > 1
        halt = ExperimentHalt()
        queue = CaseQueue(
            lambda example: run_case(
                session_factory,
                client,
                example,
                (inference.model, validator.inference.model),
                settings,
                halt,
            ),
            # Concurrent cases are expected to find each other's investigations unfinished.
            (lambda: None) if concurrent else lambda: require_no_unfinished_cases(session_factory),
            halt,
        )
        inputs = [example["input"] for example in dataset.examples]

        experiment_name = f"{split} {inference.model} {seeded_at:%Y-%m-%dT%H:%MZ}"
        logger.info(
            "Evaluation experiment started: name=%r dataset=%s version_id=%s examples=%d "
            "content_sha256=%s concurrency=%d",
            experiment_name,
            dataset_info["name"],
            dataset_info["version_id"],
            dataset_info["examples"],
            dataset_info["content_sha256"],
            settings.concurrency,
        )
        started = datetime.now(UTC)
        task_phase_started = clock()
        with ConcurrentCases(queue, inputs, settings.concurrency) as cases:
            ran = client.experiments.run_experiment(
                dataset=dataset,
                task=cases if concurrent else queue,
                experiment_name=experiment_name,
                experiment_description=(
                    f"Synthetic {split} scenarios, dataset {ground_truth.version}, run through the "
                    "investigation workflow with real inference, with deterministic evaluations."
                ),
                experiment_metadata=metadata,
                retries=0,
                print_summary=False,
                timeout=60,
            )
        # The task phase ends here, before any evaluation: judgments can take minutes, during
        # which an investigation that timed out can still finish.
        task_phase_seconds = clock() - task_phase_started
        results = _summary(ran, len(dataset.examples))
        execution = execution_metrics(
            task_phase_seconds,
            results["complete"],
            len(dataset.examples),
            peak_running_investigations(session_factory, anchor),
        )
        logger.info(
            "Evaluation cases ran: experiment_id=%s concurrency=%d num_workers=%s complete=%s "
            "execution_seconds=%s investigations_per_minute=%s peak_running_investigations=%d",
            ran["experiment_id"],
            settings.concurrency,
            settings.num_workers,
            *execution.values(),
        )
        # Stored before the evaluations, whose failure must not lose it. Its own failure is raised
        # only after them, so that they are published anyway.
        record_error: httpx.HTTPError | None = None
        try:
            _record_execution(http, ran["experiment_id"], metadata, execution)
        except httpx.HTTPError as exc:
            record_error = exc
            logger.error(
                "Execution metrics not stored: experiment_id=%s error=%s",
                ran["experiment_id"],
                type(exc).__name__,
            )
        evaluated = client.experiments.evaluate_experiment(
            experiment=ran, evaluators=evaluators, print_summary=False, timeout=60, retries=0
        )
    summary = {
        **results,
        **_publication_summary(
            client, ran["experiment_id"], started, evaluated["evaluation_runs"], tuple(evaluators)
        ),
    }
    log = logger.info if summary["complete"] else logger.error
    log(
        "Evaluation experiment %s: experiment_id=%s stored_runs=%d/%d task_errors=%d "
        "run_statuses=%s evaluations=%d evaluation_errors=%d",
        "complete" if summary["complete"] else "incomplete",
        summary["experiment_id"],
        summary["stored_runs"],
        summary["expected_runs"],
        len(summary["task_errors"]),
        summary["run_statuses"],
        summary["evaluations"],
        len(summary["evaluation_errors"]),
    )
    if record_error is not None:
        raise record_error
    return summary
