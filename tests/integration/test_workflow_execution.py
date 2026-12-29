"""PostgreSQL tests of the LangGraph workflow, its official checkpoint saver, and lease fencing."""

import contextlib
import inspect
import logging
import operator
import threading
import time
import uuid
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta
from functools import partial
from typing import Annotated, Any, TypedDict

import psycopg
import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, empty_checkpoint
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from model_fakes import (
    ACCEPT_ANSWER,
    GROUNDED_RESULT,
    INSUFFICIENT_RESULT,
    HangingModel,
    InvestigatingModel,
    ScriptedValidator,
    is_validation_request,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from psycopg.rows import DictRow
from sqlalchemy import Engine, select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.inference.config import (
    GenerationParameters,
    InferenceSettings,
    ValidatorSettings,
)
from agentic_technical_intelligence.inference.provider import ChatMessage, InferenceResult
from agentic_technical_intelligence.investigations import processing, workflow
from agentic_technical_intelligence.investigations import validator as validator_module
from agentic_technical_intelligence.investigations.checkpoints import (
    LeaseFencedCheckpointSaver,
    connect_checkpoint_database,
)
from agentic_technical_intelligence.investigations.diagnosis import (
    NOT_VALIDATED_NOTICE,
    Diagnosis,
    result_text,
)
from agentic_technical_intelligence.investigations.job_queue import (
    MAX_LEASE_DURATION_SECONDS,
    POSTGRESQL_MAX_TIMEOUT_MS,
    JobLeaseLostError,
    LeaseConfigurationError,
    claim_next_job,
    complete_job,
    lease_timings,
    renew_lease,
)
from agentic_technical_intelligence.investigations.models import (
    DiagnosisRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)
from agentic_technical_intelligence.investigations.processing import process_next_job
from agentic_technical_intelligence.investigations.semantic_validation import (
    ValidationVerdict,
    Verdict,
)
from agentic_technical_intelligence.investigations.validator import (
    FailureKind,
    ValidationFailure,
    run_validator,
)
from agentic_technical_intelligence.investigations.workflow import (
    InvestigationFailedError,
    InvestigationState,
    WorkflowContext,
    WorkflowStateError,
    run_investigation_workflow,
)

from .access_helpers import add_customer
from .conftest import FakeMcpTransport
from .job_helpers import enqueue_investigations, get_job, reclaim

pytestmark = pytest.mark.integration

Step = Callable[..., dict[str, object]]
CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


# --- Helpers -------------------------------------------------------------------------------


def _investigation(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> Investigation:
    with session_factory() as session:
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None
        return investigation


def _expire_lease(session_factory: sessionmaker[Session], job_id: int) -> None:
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )


def _rows(engine: Engine, investigation_id: uuid.UUID) -> dict[str, int]:
    """Count the investigation's rows in each table of the official saver."""
    with engine.connect() as connection:
        return {
            table: connection.execute(
                text(f"SELECT count(*) FROM investigations.{table} WHERE thread_id = :thread"),
                {"thread": str(investigation_id)},
            ).scalar_one()
            for table in CHECKPOINT_TABLES
        }


@contextmanager
def _saver(engine: Engine, job: Job) -> Generator[LeaseFencedCheckpointSaver]:
    """Yield a saver writing under a job's lease as it was when the job was claimed."""
    assert job.lease_token is not None
    with connect_checkpoint_database(engine) as connection:
        yield LeaseFencedCheckpointSaver(
            connection,
            investigation_id=job.investigation_id,
            job_id=job.id,
            lease_token=job.lease_token,
        )


def _state(engine: Engine, investigation_id: uuid.UUID) -> dict[str, Any]:
    """Return the investigation's latest workflow state; reading needs no lease."""
    reader = Job(id=0, investigation_id=investigation_id, lease_token=uuid.uuid4())
    with _saver(engine, reader) as saver:
        return workflow.build_workflow(saver).get_state(_config(investigation_id)).values


def _config(investigation_id: uuid.UUID) -> RunnableConfig:
    return {"configurable": {"thread_id": str(investigation_id), "checkpoint_ns": ""}}


def _checkpoint(checkpoint_id: str) -> Checkpoint:
    checkpoint = empty_checkpoint()
    checkpoint["id"] = checkpoint_id
    checkpoint["channel_values"] = {"evidence": [{"source": "test", "summary": "x"}]}
    checkpoint["channel_versions"] = {"evidence": "1"}
    return checkpoint


def _counting(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    """Record each workflow step that runs."""
    for name in workflow.STEPS:
        step: Step = getattr(workflow, name)

        def counted(
            state: InvestigationState,
            runtime: Runtime[WorkflowContext],
            name: str = name,
            step: Step = step,
        ) -> dict:
            calls.append(name)
            if "runtime" in inspect.signature(step).parameters:
                return step(state, runtime)
            return step(state)

        monkeypatch.setattr(workflow, name, counted)


class _Rollback(Exception):
    pass


# --- Transaction atomicity of fenced checkpoint writes --------------------------------------


@pytest.mark.parametrize("method", ["put", "put_writes"])
def test_failure_after_official_write_rolls_back_checkpoint_with_lease_check(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    enqueue_investigations(session_factory, 1)
    job = reclaim(session_factory)
    with _saver(engine, job) as saver:
        config = saver.put(_config(job.investigation_id), _checkpoint("1"), {"step": 0}, {})
        before = _rows(engine, job.investigation_id)
        official = getattr(PostgresSaver, method)

        def write_then_fail(self: PostgresSaver, *args: Any, **kwargs: Any) -> Any:
            official(self, *args, **kwargs)  # The official write succeeds...
            raise _Rollback  # ...and then the transaction fails before it commits.

        monkeypatch.setattr(PostgresSaver, method, write_then_fail)
        with pytest.raises(_Rollback):
            if method == "put":
                saver.put(config, _checkpoint("2"), {"step": 1}, {"evidence": "2"})
            else:
                saver.put_writes(config, [("status", "x"), ("evidence", [])], "task-1")

        assert _rows(engine, job.investigation_id) == before
        assert saver.conn.info.transaction_status.name == "IDLE"  # pyrefly: ignore[missing-attribute]


@pytest.mark.parametrize("method", ["put", "put_writes"])
def test_job_cannot_be_reclaimed_while_a_checkpoint_write_is_in_progress(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    enqueue_investigations(session_factory, 1)
    job = reclaim(session_factory)
    assert job.lease_token is not None
    # The lease has expired, but the job has not been reclaimed yet, so its owner may still write.
    _expire_lease(session_factory, job.id)
    in_write, finish_write = threading.Event(), threading.Event()
    official = getattr(PostgresSaver, method)

    def slow_official_write(self: PostgresSaver, *args: Any, **kwargs: Any) -> Any:
        result = official(self, *args, **kwargs)
        in_write.set()
        assert finish_write.wait(10)
        return result

    monkeypatch.setattr(PostgresSaver, method, slow_official_write)
    errors: list[BaseException] = []

    def write() -> None:
        try:
            with _saver(engine, job) as saver:
                config = _config(job.investigation_id)
                if method == "put":
                    saver.put(config, _checkpoint("1"), {"step": 0}, {"evidence": "1"})
                else:
                    saver.put_writes(
                        {
                            **config,
                            "configurable": {**config["configurable"], "checkpoint_id": "1"},
                        },
                        [("status", "x")],
                        "task-1",
                    )
        except BaseException as exc:
            errors.append(exc)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        assert in_write.wait(10)
        started = time.monotonic()
        with session_factory.begin() as session:
            during = claim_next_job(session)
        claim_seconds = time.monotonic() - started
    finally:
        finish_write.set()
        writer.join(10)

    assert errors == []
    # Claiming skipped the locked job immediately rather than reclaiming or waiting for it.
    assert during is None
    assert claim_seconds < 1
    assert sum(_rows(engine, job.investigation_id).values()) > 0
    # Once the write committed, the job can be reclaimed, and the old lease can no longer write.
    owner = reclaim(session_factory)
    assert owner.lease_token != job.lease_token
    with _saver(engine, job) as stale, pytest.raises(JobLeaseLostError):
        stale.put(_config(job.investigation_id), _checkpoint("9"), {"step": 9}, {})


def test_heartbeat_renewal_waits_for_a_checkpoint_write_without_deadlock(
    engine: Engine, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    enqueue_investigations(session_factory, 1)
    job = reclaim(session_factory)
    assert job.lease_token is not None
    in_write, finish_write = threading.Event(), threading.Event()
    official = PostgresSaver.put

    def slow_put(self: PostgresSaver, *args: Any, **kwargs: Any) -> Any:
        result = official(self, *args, **kwargs)
        in_write.set()
        assert finish_write.wait(10)
        return result

    monkeypatch.setattr(PostgresSaver, "put", slow_put)
    renewed: list[bool] = []

    def write() -> None:
        with _saver(engine, job) as saver:
            saver.put(_config(job.investigation_id), _checkpoint("1"), {"step": 0}, {})

    def renew() -> None:
        assert job.lease_token is not None
        with session_factory.begin() as session:
            renewed.append(renew_lease(session, job.id, job.lease_token))

    writer = threading.Thread(target=write)
    writer.start()
    assert in_write.wait(10)
    renewer = threading.Thread(target=renew)
    renewer.start()
    time.sleep(0.2)
    finish_write.set()
    writer.join(10)
    renewer.join(10)

    assert not writer.is_alive() and not renewer.is_alive()
    assert renewed == [True]


# --- Stale workers -----------------------------------------------------------------------------


def test_stale_saver_cannot_write_after_ownership_transfer(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    enqueue_investigations(session_factory, 1)
    stale_job = reclaim(session_factory)
    with _saver(engine, stale_job) as stale:
        written = stale.put(
            _config(stale_job.investigation_id), _checkpoint("1"), {"step": 0}, {"evidence": "1"}
        )
        _expire_lease(session_factory, stale_job.id)
        owner_job = reclaim(session_factory)
        before = _rows(engine, stale_job.investigation_id)

        with pytest.raises(JobLeaseLostError):
            stale.put(written, _checkpoint("2"), {"step": 1}, {"evidence": "2"})
        with pytest.raises(JobLeaseLostError):
            stale.put(_config(stale_job.investigation_id), _checkpoint("1"), {"step": 99}, {})
        with pytest.raises(JobLeaseLostError):
            stale.put_writes(written, [("status", "stale")], "task-1")

    assert _rows(engine, stale_job.investigation_id) == before
    with _saver(engine, owner_job) as owner:
        latest = owner.get_tuple(_config(owner_job.investigation_id))
    assert latest is not None
    assert (latest.checkpoint["id"], latest.metadata["step"]) == ("1", 0)
    assert latest.pending_writes == []


def test_worker_losing_its_lease_mid_step_cannot_advance_the_workflow(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    reclaimed: list[Job] = []
    collect_evidence = workflow.collect_evidence

    def collect_evidence_while_lease_is_lost(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        # The worker stalls here; its lease expires and another worker reclaims the job.
        _expire_lease(session_factory, job_id)
        reclaimed.append(reclaim(session_factory))
        return collect_evidence(state, runtime)

    monkeypatch.setattr(workflow, "collect_evidence", collect_evidence_while_lease_is_lost)

    with caplog.at_level(logging.WARNING, logger="agentic_technical_intelligence"):
        assert process_next_job(session_factory) is True

    [owner] = reclaimed
    assert owner.lease_token is not None
    assert "Job execution stopped; another worker owns the job" in caplog.text
    # The stale worker's step was not checkpointed, and it published no result.
    assert _state(engine, investigation_id)["status"] == "tool_selected"
    job = get_job(session_factory, job_id)
    assert (job.status, job.lease_token) == (JobStatus.RUNNING, owner.lease_token)
    stale_view = _investigation(session_factory, investigation_id)
    assert (stale_view.status, stale_view.result) == (InvestigationStatus.RUNNING, None)

    # The current owner resumes where the workflow was and completes it.
    monkeypatch.setattr(workflow, "collect_evidence", collect_evidence)
    result = run_investigation_workflow(
        session_factory, job_id, investigation_id, owner.lease_token
    )
    with session_factory.begin() as session:
        complete_job(session, job_id, owner.lease_token)
    assert result.result == GROUNDED_RESULT
    assert len(_state(engine, investigation_id)["evidence"]) == 1


# --- Recovery ----------------------------------------------------------------------------------


def test_worker_executes_investigation_through_checkpointed_workflow(
    engine: Engine, session_factory: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        assert process_next_job(session_factory) is True

    investigation = _investigation(session_factory, investigation_id)
    assert investigation.status == InvestigationStatus.COMPLETED
    assert investigation.result == GROUNDED_RESULT
    assert get_job(session_factory, job_id).status == JobStatus.COMPLETED
    state = _state(engine, investigation_id)
    assert state["status"] == "completed"
    assert state["investigation_id"] == str(investigation_id)
    assert state["customer_id"] == str(investigation.customer_id)
    assert len(state["evidence"]) == 1
    assert f"Workflow started: investigation_id={investigation_id} job_id={job_id}" in caplog.text
    assert f"Workflow completed: investigation_id={investigation_id} job_id={job_id}" in (
        caplog.text
    )


def test_workflow_resumes_from_input_checkpoint_with_pending_writes(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    fenced_put = LeaseFencedCheckpointSaver.put

    def die_after_input_checkpoint(
        self: LeaseFencedCheckpointSaver,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: Any,
        versions: Any,
    ) -> Any:
        if metadata.get("source") != "input":
            raise RuntimeError("worker died")
        return fenced_put(self, config, checkpoint, metadata, versions)

    monkeypatch.setattr(LeaseFencedCheckpointSaver, "put", die_after_input_checkpoint)
    with pytest.raises(RuntimeError, match="worker died"):
        process_next_job(session_factory)
    monkeypatch.setattr(LeaseFencedCheckpointSaver, "put", fenced_put)
    with _saver(
        engine, Job(id=0, investigation_id=investigation_id, lease_token=uuid.uuid4())
    ) as s:
        [stored] = s.list(_config(investigation_id))
        assert stored.metadata["source"] == "input"
        assert stored.pending_writes, "The input's writes were stored before the crash."
        # LangGraph reports no next step for an input-only checkpoint; it is not finished.
        assert workflow.build_workflow(s).get_state(_config(investigation_id)).next == ()
    calls: list[str] = []
    _counting(monkeypatch, calls)

    _expire_lease(session_factory, job_id)
    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        assert process_next_job(session_factory) is True

    assert calls == ["decide", "collect_evidence", "decide", "diagnose", "validate"]
    assert f"Workflow resumed: investigation_id={investigation_id}" in caplog.text
    completed = _investigation(session_factory, investigation_id)
    assert (completed.status, completed.result) == (
        InvestigationStatus.COMPLETED,
        GROUNDED_RESULT,
    )


class _Died(BaseException):
    """A worker process dying; nothing in the worker handles it."""


def _die_after_bootstrap_checkpoint(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run a job whose worker dies right after its input checkpoint commits.

    The writes that apply the input to the state are never stored, so the
    checkpoint holds only the original input.
    """
    fenced_put = LeaseFencedCheckpointSaver.put

    def die_after_input_checkpoint(
        self: LeaseFencedCheckpointSaver,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: Any,
        versions: Any,
    ) -> Any:
        if metadata.get("source") != "input":
            raise _Died
        return fenced_put(self, config, checkpoint, metadata, versions)

    with monkeypatch.context() as patch:
        patch.setattr(LeaseFencedCheckpointSaver, "put", die_after_input_checkpoint)
        patch.setattr(LeaseFencedCheckpointSaver, "put_writes", lambda *args, **kwargs: None)
        with pytest.raises(_Died):
            process_next_job(session_factory)


def test_workflow_resumes_from_bootstrap_checkpoint_without_pending_writes(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    _die_after_bootstrap_checkpoint(session_factory, monkeypatch)
    with _saver(
        engine, Job(id=0, investigation_id=investigation_id, lease_token=uuid.uuid4())
    ) as s:
        [stored] = s.list(_config(investigation_id))
        assert (stored.metadata["source"], stored.pending_writes) == ("input", [])
        # The state holds no investigation context yet; only the stored input does.
        snapshot = workflow.build_workflow(s).get_state(_config(investigation_id))
        assert "customer_id" not in snapshot.values
    calls: list[str] = []
    _counting(monkeypatch, calls)

    _expire_lease(session_factory, job_id)
    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        assert process_next_job(session_factory) is True

    assert calls == ["decide", "collect_evidence", "decide", "diagnose", "validate"]
    assert f"Workflow resumed: investigation_id={investigation_id}" in caplog.text
    completed = _investigation(session_factory, investigation_id)
    assert (completed.status, completed.result) == (
        InvestigationStatus.COMPLETED,
        GROUNDED_RESULT,
    )
    state = _state(engine, investigation_id)
    assert state["customer_id"] == str(completed.customer_id)
    assert len(state["evidence"]) == 1


def test_bootstrap_checkpoint_for_another_customer_is_not_resumed(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    _die_after_bootstrap_checkpoint(session_factory, monkeypatch)
    _expire_lease(session_factory, job_id)
    owner = reclaim(session_factory)
    assert owner.lease_token is not None
    # The stored input now names a customer other than the investigation's.
    with session_factory.begin() as session:
        session.execute(
            update(Investigation)
            .where(Investigation.id == investigation_id)
            .values(customer_id=add_customer(session_factory, "CUST-2002"))
        )
    calls: list[str] = []
    _counting(monkeypatch, calls)

    with pytest.raises(WorkflowStateError, match="another customer"):
        run_investigation_workflow(session_factory, job_id, investigation_id, owner.lease_token)

    assert calls == []
    assert _investigation(session_factory, investigation_id).result is None


def test_workflow_resumes_after_a_crash_between_steps_without_repeating_them(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    calls: list[str] = []
    _counting(monkeypatch, calls)
    collect_evidence = workflow.collect_evidence

    def crashing_collect_evidence(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        result = collect_evidence(state, runtime)
        if calls.count("collect_evidence") == 1:
            raise RuntimeError("worker crashed")
        return result

    monkeypatch.setattr(workflow, "collect_evidence", crashing_collect_evidence)
    with (
        caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"),
        pytest.raises(RuntimeError, match="worker crashed"),
    ):
        process_next_job(session_factory)
    interrupted = _investigation(session_factory, investigation_id)
    assert (interrupted.status, interrupted.result) == (InvestigationStatus.RUNNING, None)
    assert "error=RuntimeError" in caplog.text

    _expire_lease(session_factory, job_id)
    assert process_next_job(session_factory) is True

    # Only the interrupted step runs again; completed decisions are not requested again.
    assert calls == [
        "decide",
        "collect_evidence",
        "collect_evidence",
        "decide",
        "diagnose",
        "validate",
    ]
    assert _investigation(session_factory, investigation_id).result == GROUNDED_RESULT
    assert len(_state(engine, investigation_id)["evidence"]) == 1
    # Both attempts are traced; the crash by error type only, the recovery as resumed.
    crashed, recovered = sorted(
        (s for s in span_exporter.get_finished_spans() if s.name == "investigation_attempt"),
        key=lambda s: s.start_time or 0,
    )
    assert crashed.status.status_code is StatusCode.ERROR
    assert crashed.status.description == "RuntimeError"
    assert not crashed.events
    assert (crashed.attributes or {})["workflow.resumed"] is False
    assert (recovered.attributes or {})["workflow.resumed"] is True
    assert (recovered.attributes or {})["attempt.outcome"] == "completed"
    assert (recovered.attributes or {})["investigation.stop_reason"] == "model_finished"
    assert (recovered.attributes or {})["investigation.tool_calls"] == 1


def test_shutdown_during_inference_cancels_it_and_recovery_resumes_from_the_checkpoint(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    calls: list[str] = []
    _counting(monkeypatch, calls)
    hanging = HangingModel()
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: hanging)

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        # Shutdown is requested while the model is generating.
        assert process_next_job(session_factory, shutdown_requested=hanging.started.is_set)

    assert hanging.canceled.is_set()
    assert "Inference canceled" not in caplog.text  # The fake model is not the HTTP adapter.
    assert "Workflow canceled" in caplog.text
    assert "reason=worker shutdown" in caplog.text
    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.RUNNING
    assert _investigation(session_factory, investigation_id).result is None
    assert _state(engine, investigation_id)["status"] == "started"

    _expire_lease(session_factory, job_id)
    monkeypatch.setattr(workflow, "_default_inference_provider", InvestigatingModel)
    assert process_next_job(session_factory) is True

    # The canceled decision runs again.
    assert calls == [
        "decide",
        "decide",
        "collect_evidence",
        "decide",
        "diagnose",
        "validate",
    ]
    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.COMPLETED


def test_recovered_job_past_its_deadline_does_not_execute_its_pending_tool_call(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INVESTIGATION_MAX_DURATION_SECONDS", "1")
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    calls: list[str] = []
    tool_calls: list[str] = []

    class RecordingTransport(FakeMcpTransport):
        def call_tool(
            self, name: str, arguments: dict[str, Any], timeout_seconds: float | None = None
        ) -> dict[str, Any]:
            tool_calls.append(name)
            return super().call_tool(name, arguments, timeout_seconds)

    monkeypatch.setattr(workflow, "McpToolTransport", RecordingTransport)
    collect_evidence = workflow.collect_evidence
    attempts: list[int] = []

    def crashing_before_the_call(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("worker crashed")
        return collect_evidence(state, runtime)

    monkeypatch.setattr(workflow, "collect_evidence", crashing_before_the_call)
    _counting(monkeypatch, calls)
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)

    # The job is recovered only after the investigation's deadline has passed.
    time.sleep(1.1)
    _expire_lease(session_factory, job_id)
    assert process_next_job(session_factory) is True

    assert calls == [
        "decide",
        "collect_evidence",
        "collect_evidence",
        "diagnose",
    ]
    assert tool_calls == []
    investigation = _investigation(session_factory, investigation_id)
    assert investigation.status == InvestigationStatus.COMPLETED
    assert investigation.result == INSUFFICIENT_RESULT


class _ParallelState(TypedDict):
    log: Annotated[list[str], operator.add]


def _parallel_node(name: str, run: Callable[[str], None]) -> Callable[[_ParallelState], dict]:
    def node(state: _ParallelState) -> dict:
        run(name)
        return {"log": [name]}

    return node


def _parallel_graph(saver: LeaseFencedCheckpointSaver, run: Callable[[str], None]) -> Any:
    """``a`` then ``b1`` and ``b2`` in one parallel superstep, then ``c``."""
    builder = StateGraph(_ParallelState)  # pyrefly: ignore[bad-specialization]
    for name in ("a", "b1", "b2", "c"):
        # Pyrefly cannot match TypedDict state to LangGraph's bound; see workflow.build_workflow.
        builder.add_node(name, _parallel_node(name, run))  # pyrefly: ignore[bad-argument-type]
    builder.add_edge(START, "a")
    builder.add_edge("a", "b1")
    builder.add_edge("a", "b2")
    builder.add_edge(["b1", "b2"], "c")
    builder.add_edge("c", END)
    return builder.compile(checkpointer=saver)


def test_partially_completed_parallel_superstep_resumes_with_stored_writes(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    first = reclaim(session_factory)
    calls: list[str] = []
    b2_stored = threading.Event()

    def crash_b1_after_b2(name: str) -> None:
        calls.append(name)
        if name == "b1":
            # Wait until b2's writes are stored, then crash before the superstep finishes.
            assert b2_stored.wait(10)
            raise RuntimeError("worker crashed")

    class SignallingSaver(LeaseFencedCheckpointSaver):
        def put_writes(
            self, config: RunnableConfig, writes: Any, task_id: str, task_path: str = ""
        ) -> None:
            super().put_writes(config, writes, task_id, task_path)
            if any(channel == "log" and value == ["b2"] for channel, value in writes):
                b2_stored.set()

    assert first.lease_token is not None
    config = _config(first.investigation_id)
    with connect_checkpoint_database(engine) as connection:
        saver = SignallingSaver(
            connection,
            investigation_id=first.investigation_id,
            job_id=job_id,
            lease_token=first.lease_token,
        )
        with pytest.raises(RuntimeError, match="worker crashed"):
            _parallel_graph(saver, crash_b1_after_b2).invoke({"log": []}, config, durability="sync")

    _expire_lease(session_factory, job_id)
    second = reclaim(session_factory)
    with _saver(engine, second) as saver:
        resumed = _parallel_graph(saver, calls.append)
        assert resumed.get_state(config).next == ("b1",)
        final = resumed.invoke(None, config, durability="sync")

    # b2's stored output was reused; only the unfinished task and the next step ran again.
    assert calls == ["a", "b1", "b2", "b1", "c"] or calls == ["a", "b2", "b1", "b1", "c"]
    assert sorted(final["log"]) == ["a", "b1", "b2", "c"]


def test_finished_workflow_is_not_rerun_when_job_completion_was_interrupted(
    engine: Engine, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    crashed = reclaim(session_factory)
    assert crashed.lease_token is not None
    # The workflow finishes, but the worker crashes before completing the job.
    run_investigation_workflow(
        session_factory, job_id, crashed.investigation_id, crashed.lease_token
    )
    rows = _rows(engine, crashed.investigation_id)
    _expire_lease(session_factory, job_id)
    calls: list[str] = []
    _counting(monkeypatch, calls)

    assert process_next_job(session_factory) is True

    assert calls == []
    assert _rows(engine, crashed.investigation_id) == rows
    completed = _investigation(session_factory, crashed.investigation_id)
    assert (completed.status, completed.result) == (
        InvestigationStatus.COMPLETED,
        GROUNDED_RESULT,
    )


def test_failing_workflow_leaves_investigation_running_for_recovery(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id

    def failing_diagnose(state: InvestigationState) -> dict[str, object]:
        raise RuntimeError("diagnosis failed")

    monkeypatch.setattr(workflow, "diagnose", failing_diagnose)

    with pytest.raises(RuntimeError, match="diagnosis failed"):
        process_next_job(session_factory)

    investigation = _investigation(session_factory, investigation_id)
    assert (investigation.status, investigation.result) == (InvestigationStatus.RUNNING, None)
    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.RUNNING
    assert job.lease_token is not None


class _LegacyState(TypedDict):
    """The parts of a workflow state written before checkpoints recorded a version."""

    investigation_id: str
    customer_id: str
    problem_description: str
    status: str
    stop_reason: str | None
    result: str | None


class _LegacyCrash(Exception):
    pass


def _write_legacy_checkpoints(
    engine: Engine,
    session_factory: sessionmaker[Session],
    investigation_id: uuid.UUID,
    *,
    finished: bool,
) -> None:
    """Checkpoint a pre-diagnosis workflow that stopped before or after its ``summarize`` step."""

    def verify_context(state: _LegacyState) -> dict[str, object]:
        return {"status": "stopping", "stop_reason": "model_finished"}

    def summarize(state: _LegacyState) -> dict[str, object]:
        if not finished:
            raise _LegacyCrash
        return {"status": "completed", "result": "Placeholder result."}

    builder = StateGraph(_LegacyState)  # pyrefly: ignore[bad-specialization]
    builder.add_node("verify_context", verify_context)
    builder.add_node("summarize", summarize)
    builder.add_edge(START, "verify_context")
    builder.add_edge("verify_context", "summarize")
    builder.add_edge("summarize", END)
    with session_factory.begin() as session:
        job = claim_next_job(session)
        assert job is not None
    investigation = _investigation(session_factory, investigation_id)
    legacy_input = _LegacyState(
        investigation_id=str(investigation_id),
        customer_id=str(investigation.customer_id),
        problem_description=investigation.problem_description,
        status="started",
        stop_reason=None,
        result=None,
    )
    with _saver(engine, job) as saver, contextlib.suppress(_LegacyCrash):
        builder.compile(checkpointer=saver).invoke(
            legacy_input, _config(investigation_id), durability="sync"
        )
    _expire_lease(session_factory, job.id)


@pytest.mark.parametrize("finished", [False, True], ids=["before-summarize", "after-summarize"])
def test_checkpoint_from_before_workflow_versions_fails_the_investigation_once(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    finished: bool,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    _write_legacy_checkpoints(engine, session_factory, investigation_id, finished=finished)
    rows = _rows(engine, investigation_id)
    calls: list[str] = []
    _counting(monkeypatch, calls)

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        assert process_next_job(session_factory) is True

    # Neither resumed nor completed without a diagnosis: the investigation fails.
    assert calls == []
    assert _rows(engine, investigation_id) == rows
    failed = _investigation(session_factory, investigation_id)
    assert (failed.status, failed.result) == (InvestigationStatus.FAILED, None)
    assert get_job(session_factory, job_id).status == JobStatus.FAILED
    with session_factory() as session:
        assert session.get(DiagnosisRecord, investigation_id) is None
    assert "checkpoint is incompatible with this workflow version" in caplog.text
    # The failed job is not recovered again.
    assert process_next_job(session_factory) is False


def _verify_context(state: InvestigationState) -> dict[str, object]:
    """The first step of workflow version 1, which recorded the verification as evidence."""
    return {
        "status": "context_verified",
        "evidence": [
            {
                "id": str(uuid.uuid4()),
                "source": "investigation",
                "summary": "Investigation context verified against the assigned customer.",
            }
        ],
    }


def _version_1_workflow(crash_in: str | None) -> Callable[[LeaseFencedCheckpointSaver], Any]:
    """Return a builder of workflow version 1 whose worker crashes in a step, if given."""

    def crash(state: InvestigationState) -> dict[str, object]:
        raise RuntimeError("worker crashed")

    def build(saver: LeaseFencedCheckpointSaver) -> Any:
        builder = StateGraph(  # pyrefly: ignore[bad-specialization]
            InvestigationState, context_schema=WorkflowContext
        )
        steps = {"verify_context": _verify_context}
        steps |= {name: getattr(workflow, name) for name in workflow.STEPS}
        for name, step in steps.items():
            builder.add_node(name, crash if name == crash_in else step)
        builder.add_edge(START, "verify_context")
        builder.add_edge("verify_context", "decide")
        builder.add_conditional_edges("decide", workflow._next_step)
        builder.add_conditional_edges("collect_evidence", workflow._next_step)
        # Today's diagnosis and validation, so a finished workflow has a result to commit.
        builder.add_conditional_edges("diagnose", workflow._after_diagnosis, ["validate", END])
        builder.add_edge("validate", END)
        return builder.compile(checkpointer=saver)

    return build


def _evidence_rows(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> list[tuple[uuid.UUID, str]]:
    with session_factory() as session:
        rows = session.scalars(
            select(EvidenceRecord)
            .where(EvidenceRecord.investigation_id == investigation_id)
            .order_by(EvidenceRecord.created_at)
        )
        return [(row.id, row.source) for row in rows]


@pytest.mark.parametrize(
    ("crash_in", "sources"),
    [
        ("verify_context", []),
        ("decide", ["investigation"]),
        ("diagnose", ["investigation", "mcp:get_customer"]),
        # The workflow finished, but the worker crashed before completing the job.
        (None, ["investigation", "mcp:get_customer"]),
    ],
    ids=["before-verification", "after-verification", "before-diagnosis", "finished"],
)
def test_version_1_checkpoint_fails_the_investigation_and_is_preserved(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    crash_in: str | None,
    sources: list[str],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    owner = reclaim(session_factory)
    investigation_id = owner.investigation_id
    assert owner.lease_token is not None
    crashes = pytest.raises(RuntimeError, match="worker crashed")
    with monkeypatch.context() as patch:
        patch.setattr(workflow, "WORKFLOW_VERSION", 1)
        patch.setattr(workflow, "build_workflow", _version_1_workflow(crash_in))
        with crashes if crash_in else contextlib.nullcontext():
            run_investigation_workflow(session_factory, job_id, investigation_id, owner.lease_token)
    rows, state = _rows(engine, investigation_id), _state(engine, investigation_id)
    evidence = _evidence_rows(session_factory, investigation_id)
    assert state["workflow_version"] == 1
    assert [source for _, source in evidence] == sources
    _expire_lease(session_factory, job_id)
    calls: list[str] = []
    _counting(monkeypatch, calls)

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        assert process_next_job(session_factory) is True

    assert calls == []
    failed = _investigation(session_factory, investigation_id)
    assert (failed.status, failed.result) == (InvestigationStatus.FAILED, None)
    assert get_job(session_factory, job_id).status == JobStatus.FAILED
    with session_factory() as session:
        assert session.get(DiagnosisRecord, investigation_id) is None
    assert "checkpoint is incompatible with this workflow version" in caplog.text
    # Its checkpoints and evidence are kept, and the failed job is not recovered again.
    assert _rows(engine, investigation_id) == rows
    assert _state(engine, investigation_id) == state
    assert _evidence_rows(session_factory, investigation_id) == evidence
    assert process_next_job(session_factory) is False


def test_checkpoint_of_another_workflow_version_is_not_resumed(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    _die_after_bootstrap_checkpoint(session_factory, monkeypatch)
    _expire_lease(session_factory, job_id)
    owner = reclaim(session_factory)
    assert owner.lease_token is not None
    monkeypatch.setattr(workflow, "WORKFLOW_VERSION", workflow.WORKFLOW_VERSION + 1)

    with pytest.raises(workflow.IncompatibleCheckpointError):
        run_investigation_workflow(session_factory, job_id, investigation_id, owner.lease_token)

    assert _investigation(session_factory, investigation_id).result is None


@pytest.mark.parametrize("version", [3, 4, 5, 6])
def test_checkpoint_of_an_earlier_workflow_version_is_not_resumed_by_version_7(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    """Version 7 restores version 3's workflow but resumes no checkpoint of versions 3 to 6."""
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    with monkeypatch.context() as patch:
        patch.setattr(workflow, "WORKFLOW_VERSION", version)
        _die_after_bootstrap_checkpoint(session_factory, patch)
    _expire_lease(session_factory, job_id)
    owner = reclaim(session_factory)
    assert owner.lease_token is not None

    with pytest.raises(
        workflow.IncompatibleCheckpointError, match=f"has version {version}; version 7 is required"
    ):
        run_investigation_workflow(session_factory, job_id, investigation_id, owner.lease_token)

    assert _investigation(session_factory, investigation_id).result is None


# --- Semantic validation recovery --------------------------------------------------------------

# State fields that version 3 added; checkpoints of version 2 have none of them.
_VERSION_3_FIELDS = frozenset({"candidate", "validation", "rejected", "validation_outcome"})


def _version_2_workflow(saver: LeaseFencedCheckpointSaver) -> Any:
    """Return workflow version 2, as far as the test needs it.

    It published every diagnosis that passed the deterministic checks, without
    semantic validation, from its last step.
    """

    def diagnose(state: InvestigationState, runtime: Runtime[WorkflowContext]) -> dict[str, object]:
        update = workflow.diagnose(state, runtime)
        candidate = update.pop("candidate", None)
        if candidate is None:
            return update
        diagnosis = Diagnosis.model_validate(candidate)
        return {"status": "completed", "diagnosis": candidate, "result": result_text(diagnosis)}

    builder = StateGraph(  # pyrefly: ignore[bad-specialization]
        InvestigationState, context_schema=WorkflowContext
    )
    builder.add_node("decide", workflow.decide)
    builder.add_node("collect_evidence", workflow.collect_evidence)
    builder.add_node("diagnose", diagnose)
    builder.add_edge(START, "decide")
    builder.add_conditional_edges("decide", workflow._next_step)
    builder.add_conditional_edges("collect_evidence", workflow._next_step)
    builder.add_edge("diagnose", END)
    return builder.compile(checkpointer=saver)


def test_finished_version_2_checkpoint_awaiting_publication_is_refused(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    inference_model: InvestigatingModel,
    validator: ScriptedValidator,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    owner = reclaim(session_factory)
    investigation_id = owner.investigation_id
    assert owner.lease_token is not None
    current_initial_state = workflow.initial_state

    def version_2_initial_state(*arguments: str) -> dict[str, Any]:
        state = current_initial_state(*arguments)
        return {key: value for key, value in state.items() if key not in _VERSION_3_FIELDS}

    with monkeypatch.context() as patch:
        patch.setattr(workflow, "WORKFLOW_VERSION", 2)
        patch.setattr(workflow, "build_workflow", _version_2_workflow)
        patch.setattr(workflow, "initial_state", version_2_initial_state)
        # The workflow finishes, but the worker crashes before completing the job.
        finished = run_investigation_workflow(
            session_factory, job_id, investigation_id, owner.lease_token
        )
    assert finished.result == GROUNDED_RESULT
    state = _state(engine, investigation_id)
    assert (state["workflow_version"], state["status"]) == (2, "completed")
    assert state["diagnosis"] is not None
    assert _VERSION_3_FIELDS.isdisjoint(state)
    rows = _rows(engine, investigation_id)
    decisions, diagnoses = len(inference_model.requests), len(inference_model.diagnosis_requests)
    _expire_lease(session_factory, job_id)
    calls: list[str] = []
    _counting(monkeypatch, calls)

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        assert process_next_job(session_factory) is True

    # Its unvalidated diagnosis is never published, and nothing runs again.
    assert calls == []
    assert validator.cases == []
    assert (len(inference_model.requests), len(inference_model.diagnosis_requests)) == (
        decisions,
        diagnoses,
    )
    failed = _investigation(session_factory, investigation_id)
    assert (failed.status, failed.result, failed.validation_outcome) == (
        InvestigationStatus.FAILED,
        None,
        None,
    )
    with session_factory() as session:
        assert session.get(DiagnosisRecord, investigation_id) is None
    assert "checkpoint is incompatible with this workflow version" in caplog.text
    assert _rows(engine, investigation_id) == rows
    assert _state(engine, investigation_id) == state


def test_recovery_validates_the_checkpointed_candidate_without_rediagnosing(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
    validator: ScriptedValidator,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    calls: list[str] = []
    _counting(monkeypatch, calls)
    counted_validate = workflow.validate
    crashed: list[bool] = []

    def crashing_validate(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        if not crashed:
            crashed.append(True)
            raise RuntimeError("worker crashed")
        return counted_validate(state, runtime)

    monkeypatch.setattr(workflow, "validate", crashing_validate)
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    interrupted = _state(engine, investigation_id)
    assert (interrupted["status"], interrupted["diagnosis"]) == ("assessed", None)
    candidate = interrupted["candidate"]
    assert candidate is not None
    assert (len(inference_model.diagnosis_requests), validator.cases) == (1, [])
    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.RUNNING

    _expire_lease(session_factory, job_id)
    assert process_next_job(session_factory) is True

    # Recovery resumes at validation: the diagnosis is not requested again.
    assert calls == ["decide", "collect_evidence", "decide", "diagnose", "validate"]
    assert len(inference_model.diagnosis_requests) == 1
    [case] = validator.cases
    assert case.diagnosis == Diagnosis.model_validate(candidate)
    completed = _investigation(session_factory, investigation_id)
    assert (completed.status, completed.validation_outcome) == (
        InvestigationStatus.COMPLETED,
        "accepted",
    )
    with session_factory() as session:
        stored = session.get(DiagnosisRecord, investigation_id)
        assert stored is not None
        assert stored.content == candidate
    assert get_job(session_factory, job_id).attempts == 2


def _crash_after_validating(monkeypatch: pytest.MonkeyPatch) -> Callable[[], bool]:
    """Make the first validation crash the worker after its verdict, before it is checkpointed.

    Returns:
        Whether it has crashed.
    """
    step = workflow.validate
    crashed: list[bool] = []

    def crashing(state: InvestigationState, runtime: Runtime[WorkflowContext]) -> dict[str, object]:
        update = step(state, runtime)
        if not crashed:
            crashed.append(True)
            raise RuntimeError("worker crashed")
        return update

    monkeypatch.setattr(workflow, "validate", crashing)
    return lambda: bool(crashed)


UNAVAILABLE = ValidationFailure(FailureKind.UNAVAILABLE, "connection failed", retryable=True)


@pytest.mark.parametrize("lost", [Verdict.INVESTIGATE_FURTHER, Verdict.REVISE_ASSESSMENT])
def test_recovery_cannot_publish_a_candidate_whose_rejection_was_lost(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
    lost: Verdict,
) -> None:
    scripted = ScriptedValidator(ValidationVerdict(lost, "Unsupported cause.", []), UNAVAILABLE)
    monkeypatch.setattr(workflow, "_default_validator", lambda: scripted)
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    crashed = _crash_after_validating(monkeypatch)
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    assert crashed()
    interrupted = _state(engine, investigation_id)
    # The validator rejected the candidate, but the worker died before the checkpoint.
    assert (interrupted["status"], interrupted["validation"]) == ("assessed", None)
    assert (interrupted["rejected"], interrupted["semantic_revisions"]) == (False, 0)
    _expire_lease(session_factory, job_id)

    assert process_next_job(session_factory) is True

    # The resumed validation cannot judge the same candidate, which is therefore not published.
    assert len(scripted.cases) == 2
    assert scripted.cases[1].diagnosis == Diagnosis.model_validate(interrupted["candidate"])
    assert len(inference_model.diagnosis_requests) == 1
    final = _state(engine, investigation_id)
    assert final["stop_reason"] == "validation_unsuccessful"
    assert final["validation"] == {"failure": "unavailable", "reason": "connection failed"}
    investigation = _investigation(session_factory, investigation_id)
    assert (investigation.status, investigation.result, investigation.validation_outcome) == (
        InvestigationStatus.FAILED,
        None,
        "unsuccessful",
    )
    with session_factory() as session:
        assert session.get(DiagnosisRecord, investigation_id) is None
    assert get_job(session_factory, job_id).attempts == 2


def test_recovery_before_validation_publishes_a_candidate_the_validator_cannot_judge(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
) -> None:
    scripted = ScriptedValidator(UNAVAILABLE)
    monkeypatch.setattr(workflow, "_default_validator", lambda: scripted)
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    crashed = _crash_once_in(monkeypatch, "diagnose", "stopping")
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    assert crashed()
    assert scripted.cases == []
    _expire_lease(session_factory, job_id)

    assert process_next_job(session_factory) is True

    # No validation was interrupted, so this one is the first: the candidate is published as
    # not validated.
    assert len(scripted.cases) == 1
    investigation = _investigation(session_factory, investigation_id)
    assert (investigation.status, investigation.validation_outcome) == (
        InvestigationStatus.COMPLETED,
        "unavailable",
    )
    assert investigation.result is not None
    assert investigation.result.startswith(NOT_VALIDATED_NOTICE)
    with session_factory() as session:
        assert session.get(DiagnosisRecord, investigation_id) is not None


@pytest.mark.parametrize(
    ("verdict", "status", "outcome"),
    [
        (Verdict.ACCEPT, InvestigationStatus.COMPLETED, "accepted"),
        (Verdict.INVESTIGATE_FURTHER, InvestigationStatus.FAILED, "unsuccessful"),
    ],
)
def test_resumed_validation_that_judges_the_candidate_decides_it(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
    verdict: Verdict,
    status: InvestigationStatus,
    outcome: str,
) -> None:
    lost = ValidationVerdict(Verdict.INVESTIGATE_FURTHER, "Unsupported cause.", [])
    scripted = ScriptedValidator(lost, ValidationVerdict(verdict, "", []))
    monkeypatch.setattr(workflow, "_default_validator", lambda: scripted)
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    crashed = _crash_after_validating(monkeypatch)
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    assert crashed()
    _expire_lease(session_factory, job_id)

    assert process_next_job(session_factory) is True

    # A verdict of the resumed validation decides the candidate, as on the first attempt.
    assert len(scripted.cases) == 2
    investigation = _investigation(session_factory, investigation_id)
    assert (investigation.status, investigation.validation_outcome) == (status, outcome)
    with session_factory() as session:
        stored = session.get(DiagnosisRecord, investigation_id)
    assert (stored is not None) == (verdict is Verdict.ACCEPT)


@pytest.mark.parametrize("verdict", list(Verdict))
def test_recovery_uses_the_checkpointed_verdict_without_validating_again(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
    verdict: Verdict,
) -> None:
    scripted = ScriptedValidator(ValidationVerdict(verdict, "Unsupported cause.", []))
    monkeypatch.setattr(workflow, "_default_validator", lambda: scripted)
    [job_id] = enqueue_investigations(session_factory, 1)
    owner = reclaim(session_factory)
    investigation_id = owner.investigation_id
    assert owner.lease_token is not None
    # The workflow finishes with the verdict, but the worker crashes before finishing the job.
    with (
        pytest.raises(InvestigationFailedError)
        if verdict is not Verdict.ACCEPT
        else contextlib.nullcontext()
    ):
        run_investigation_workflow(session_factory, job_id, investigation_id, owner.lease_token)
    finished = _state(engine, investigation_id)
    assert finished["validation"]["verdict"] == verdict.value
    # A requested revision was made once, and its candidate rejected again.
    revised = verdict is Verdict.REVISE_ASSESSMENT
    assert finished["semantic_revisions"] == int(revised)
    validations = len(scripted.cases)
    diagnoses = len(inference_model.diagnosis_requests)
    assert (validations, diagnoses) == ((2, 2) if revised else (1, 1))
    _expire_lease(session_factory, job_id)
    calls: list[str] = []
    _counting(monkeypatch, calls)
    # Even after the assessment deadline, the saved outcome is used.
    _pin_clock(monkeypatch, _deadline(finished) + timedelta(seconds=1))

    assert process_next_job(session_factory) is True

    # The finished workflow is not run again: no step, diagnosis, or validation is repeated.
    assert calls == []
    assert len(scripted.cases) == validations
    assert len(inference_model.diagnosis_requests) == diagnoses
    investigation = _investigation(session_factory, investigation_id)
    with session_factory() as session:
        stored = session.get(DiagnosisRecord, investigation_id)
    if verdict is Verdict.ACCEPT:
        assert (investigation.status, investigation.validation_outcome) == (
            InvestigationStatus.COMPLETED,
            "accepted",
        )
        assert stored is not None
        assert stored.content == finished["candidate"]
    else:
        assert (investigation.status, investigation.result, investigation.validation_outcome) == (
            InvestigationStatus.FAILED,
            None,
            "unsuccessful",
        )
        assert stored is None
    assert get_job(session_factory, job_id).attempts == 2


@pytest.mark.parametrize("second", [Verdict.ACCEPT, Verdict.REVISE_ASSESSMENT])
def test_recovery_during_a_revision_keeps_the_revision_allowance_used(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
    second: Verdict,
) -> None:
    revise = ValidationVerdict(Verdict.REVISE_ASSESSMENT, "Unsupported cause.", [])
    scripted = ScriptedValidator(revise, ValidationVerdict(second, "Still unsupported.", []))
    monkeypatch.setattr(workflow, "_default_validator", lambda: scripted)
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    calls: list[str] = []
    _counting(monkeypatch, calls)
    counted_diagnose = workflow.diagnose
    crashed: list[bool] = []

    def crashing_diagnose(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        if state["status"] == "revising" and not crashed:
            crashed.append(True)
            raise RuntimeError("worker crashed")
        return counted_diagnose(state, runtime)

    monkeypatch.setattr(workflow, "diagnose", crashing_diagnose)
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    interrupted = _state(engine, investigation_id)
    assert (interrupted["status"], interrupted["semantic_revisions"]) == ("revising", 1)
    assert (interrupted["rejected"], interrupted["diagnosis"]) == (True, None)
    assert (len(inference_model.diagnosis_requests), len(scripted.cases)) == (1, 1)
    calls.clear()
    # Recovery comes 100 seconds before the original deadline.
    deadline = _deadline(interrupted)
    _pin_clock(monkeypatch, deadline - timedelta(seconds=100))

    _expire_lease(session_factory, job_id)
    assert process_next_job(session_factory) is True

    # Recovery revises once and validates the revision; the allowance is not reset.
    assert calls == ["diagnose", "validate"]
    assert (len(inference_model.diagnosis_requests), len(scripted.cases)) == (2, 2)
    assert "Unsupported cause." in inference_model.diagnosis_requests[1][-1].content
    # The revalidation is held to the original deadline, 100 seconds after recovery.
    assert scripted.deadlines == [deadline, deadline]
    final = _state(engine, investigation_id)
    assert final["assessment_deadline"] == interrupted["assessment_deadline"]
    assert final["semantic_revisions"] == 1
    assert scripted.cases[1].diagnosis == Diagnosis.model_validate(final["candidate"])
    investigation = _investigation(session_factory, investigation_id)
    with session_factory() as session:
        stored = session.get(DiagnosisRecord, investigation_id)
    if second is Verdict.ACCEPT:
        assert (investigation.status, investigation.validation_outcome) == (
            InvestigationStatus.COMPLETED,
            "accepted",
        )
        assert stored is not None
        assert stored.content == final["candidate"]
    else:
        assert (investigation.status, investigation.result, investigation.validation_outcome) == (
            InvestigationStatus.FAILED,
            None,
            "unsuccessful",
        )
        assert stored is None
    assert get_job(session_factory, job_id).attempts == 2


# --- Assessment deadline -------------------------------------------------------------------


def _deadline(state: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(state["assessment_deadline"])


def _pin_clock(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    """Make the workflow's and validator's clocks read ``now``, as if recovery happened then."""
    monkeypatch.setattr(workflow, "_now", lambda: now)
    monkeypatch.setattr(validator_module, "_now", lambda: now)


def _crash_once_in(
    monkeypatch: pytest.MonkeyPatch, step_name: str, status: str
) -> Callable[[], bool]:
    """Make ``step_name`` crash the worker the first time it starts with ``status``.

    Returns:
        Whether it has crashed.
    """
    step: Step = getattr(workflow, step_name)
    crashed: list[bool] = []

    def crashing(state: InvestigationState, runtime: Runtime[WorkflowContext]) -> dict[str, object]:
        if state["status"] == status and not crashed:
            crashed.append(True)
            raise RuntimeError("worker crashed")
        return step(state, runtime)

    monkeypatch.setattr(workflow, step_name, crashing)
    return lambda: bool(crashed)


@pytest.mark.parametrize("expired", [False, True], ids=["time_left", "expired"])
def test_assessment_deadline_is_checkpointed_before_any_assessment_request(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
    validator: ScriptedValidator,
    expired: bool,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    crashed = _crash_once_in(monkeypatch, "diagnose", "stopping")
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    assert crashed()
    interrupted = _state(engine, investigation_id)
    # The deadline is durable before the first assessment request is made.
    assert (interrupted["status"], interrupted["candidate"]) == ("stopping", None)
    assert interrupted["assessment_deadline"] is not None
    assert inference_model.diagnosis_requests == []
    deadline = _deadline(interrupted)
    _pin_clock(monkeypatch, deadline + timedelta(seconds=1 if expired else -100))

    _expire_lease(session_factory, job_id)
    assert process_next_job(session_factory) is True

    final = _state(engine, investigation_id)
    assert final["assessment_deadline"] == interrupted["assessment_deadline"]
    investigation = _investigation(session_factory, investigation_id)
    with session_factory() as session:
        stored = session.get(DiagnosisRecord, investigation_id)
    if expired:
        # No assessment request after the deadline: no candidate, so no validation either.
        assert inference_model.diagnosis_requests == []
        assert validator.cases == []
        assert (investigation.status, investigation.validation_outcome) == (
            InvestigationStatus.FAILED,
            None,
        )
        assert final["stop_reason"] == "diagnosis_failed"
        assert stored is None
    else:
        assert len(inference_model.diagnosis_requests) == 1
        # Recovery waited: the validation is held to the original deadline, 100 seconds away.
        assert validator.deadlines == [deadline]
        assert (investigation.status, investigation.validation_outcome) == (
            InvestigationStatus.COMPLETED,
            "accepted",
        )
        assert stored is not None


class _ValidatorServer:
    """Answers the real validator with an acceptance, recording each request."""

    def __init__(self) -> None:
        self.requests: list[Sequence[ChatMessage]] = []

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        assert is_validation_request(messages)
        self.requests.append(messages)
        return InferenceResult(content=ACCEPT_ANSWER, model="validator-model", finish_reason="stop")


VALIDATOR_SETTINGS = ValidatorSettings(
    inference=InferenceSettings(
        provider="vllm",
        base_url="http://127.0.0.1:8000/v1",
        model="validator-model",
        generation=GenerationParameters(max_tokens=8192),
    )
)


def test_recovery_of_an_interrupted_validation_after_the_deadline_does_not_publish(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
) -> None:
    server = _ValidatorServer()
    real_validator = partial(run_validator, settings=VALIDATOR_SETTINGS, provider=server)
    monkeypatch.setattr(workflow, "_default_validator", lambda: real_validator)
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    crashed = _crash_once_in(monkeypatch, "validate", "assessed")
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    assert crashed()
    interrupted = _state(engine, investigation_id)
    _pin_clock(monkeypatch, _deadline(interrupted) + timedelta(seconds=1))

    _expire_lease(session_factory, job_id)
    assert process_next_job(session_factory) is True

    # The validator sends nothing after the deadline. The interrupted validation may have
    # rejected the candidate before its checkpoint, so it is not published as not validated.
    assert server.requests == []
    assert len(inference_model.diagnosis_requests) == 1
    final = _state(engine, investigation_id)
    assert final["candidate"] == interrupted["candidate"]
    assert final["validation"]["failure"] == "timeout"
    investigation = _investigation(session_factory, investigation_id)
    assert (investigation.status, investigation.result, investigation.validation_outcome) == (
        InvestigationStatus.FAILED,
        None,
        "unsuccessful",
    )
    with session_factory() as session:
        assert session.get(DiagnosisRecord, investigation_id) is None


def test_recovery_of_a_revision_after_the_deadline_sends_no_revision(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
) -> None:
    scripted = ScriptedValidator(ValidationVerdict(Verdict.REVISE_ASSESSMENT, "Unsupported.", []))
    monkeypatch.setattr(workflow, "_default_validator", lambda: scripted)
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    crashed = _crash_once_in(monkeypatch, "diagnose", "revising")
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    assert crashed()
    interrupted = _state(engine, investigation_id)
    assert (interrupted["semantic_revisions"], interrupted["rejected"]) == (1, True)
    _pin_clock(monkeypatch, _deadline(interrupted) + timedelta(seconds=1))

    _expire_lease(session_factory, job_id)
    assert process_next_job(session_factory) is True

    # The rejection stands and no revision request is sent: the investigation fails.
    assert len(inference_model.diagnosis_requests) == 1
    assert len(scripted.cases) == 1
    final = _state(engine, investigation_id)
    assert final["assessment_deadline"] == interrupted["assessment_deadline"]
    assert final["semantic_revisions"] == 1
    investigation = _investigation(session_factory, investigation_id)
    assert (investigation.status, investigation.result, investigation.validation_outcome) == (
        InvestigationStatus.FAILED,
        None,
        "unsuccessful",
    )
    with session_factory() as session:
        assert session.get(DiagnosisRecord, investigation_id) is None


# --- Concurrency and isolation -------------------------------------------------------------


def test_concurrent_investigations_keep_isolated_workflow_state(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    job_ids = enqueue_investigations(session_factory, 2)
    barrier = threading.Barrier(2, timeout=10)
    collect_evidence = workflow.collect_evidence
    errors: list[BaseException] = []

    def collect_evidence_together(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        barrier.wait()  # Both workflows are mid-run at the same time.
        return collect_evidence(state, runtime)

    def work() -> None:
        try:
            assert process_next_job(session_factory) is True
        except BaseException as exc:  # Reported to the test thread below.
            errors.append(exc)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(workflow, "collect_evidence", collect_evidence_together)
        workers = [threading.Thread(target=work) for _ in job_ids]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=30)

    assert errors == []
    for job_id in job_ids:
        investigation_id = get_job(session_factory, job_id).investigation_id
        state = _state(engine, investigation_id)
        assert _investigation(session_factory, investigation_id).result == GROUNDED_RESULT
        assert state["investigation_id"] == str(investigation_id)
        assert len(state["evidence"]) == 1


def test_saver_cannot_access_another_investigations_checkpoints(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    enqueue_investigations(session_factory, 2)
    first, second = reclaim(session_factory), reclaim(session_factory)
    with _saver(engine, second) as other:
        other.put(_config(second.investigation_id), _checkpoint("1"), {"step": 0}, {})
    before = _rows(engine, second.investigation_id)

    with _saver(engine, first) as saver:
        foreign = _config(second.investigation_id)
        with pytest.raises(ValueError, match="outside the job's investigation"):
            saver.get_tuple(foreign)
        with pytest.raises(ValueError, match="outside the job's investigation"):
            saver.put(foreign, _checkpoint("2"), {"step": 1}, {})

    assert _rows(engine, second.investigation_id) == before


def test_checkpoint_for_another_customer_is_not_resumed(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id

    def failing_collect_evidence(state: InvestigationState) -> dict[str, object]:
        raise RuntimeError("interrupted")

    monkeypatch.setattr(workflow, "collect_evidence", failing_collect_evidence)
    with pytest.raises(RuntimeError, match="interrupted"):
        process_next_job(session_factory)
    _expire_lease(session_factory, job_id)
    owner = reclaim(session_factory)
    assert owner.lease_token is not None
    # The checkpointed state now names a customer other than the investigation's.
    with session_factory.begin() as session:
        session.execute(
            update(Investigation)
            .where(Investigation.id == investigation_id)
            .values(customer_id=add_customer(session_factory, "CUST-2002"))
        )

    with pytest.raises(WorkflowStateError, match="another customer"):
        run_investigation_workflow(session_factory, job_id, investigation_id, owner.lease_token)
    assert _investigation(session_factory, investigation_id).result is None


def test_checkpoint_connection_uses_the_official_saver_settings(engine: Engine) -> None:
    with connect_checkpoint_database(engine) as connection:
        assert isinstance(connection, psycopg.Connection)
        assert connection.autocommit is True
        assert connection.execute("SHOW search_path").fetchone() == {
            "search_path": "investigations"
        }
        assert connection.prepare_threshold is None or connection.prepare_threshold == 0
        _: psycopg.Connection[DictRow] = connection


# --- Bounded checkpoint transactions -----------------------------------------------------------

STALL_TIMEOUT_SECONDS = 1.0
# A lease whose checkpoint transaction timeout is STALL_TIMEOUT_SECONDS.
STALL_LEASE_SECONDS = 6 * STALL_TIMEOUT_SECONDS


def _stall_in_checkpoint_transaction(
    monkeypatch: pytest.MonkeyPatch, kind: str, stalled: threading.Event, seconds: float
) -> None:
    """Make the next checkpoint write stall inside its transaction after the official write.

    ``idle`` stalls the worker between statements; ``active`` stalls it in a statement.
    """
    official = PostgresSaver.put

    def stalling_put(self: PostgresSaver, *args: Any, **kwargs: Any) -> Any:
        result = official(self, *args, **kwargs)
        stalled.set()
        if kind == "idle":
            time.sleep(seconds)
        else:
            self.conn.execute("SELECT pg_sleep(%s)", (seconds,))  # pyrefly: ignore[missing-attribute]
        return result

    monkeypatch.setattr(PostgresSaver, "put", stalling_put)


@pytest.mark.parametrize("kind", ["idle", "active"])
def test_stalled_checkpoint_transaction_is_ended_and_job_becomes_reclaimable(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    enqueue_investigations(session_factory, 1)
    job = reclaim(session_factory)
    assert job.lease_token is not None
    _expire_lease(session_factory, job.id)
    stalled = threading.Event()
    _stall_in_checkpoint_transaction(monkeypatch, kind, stalled, seconds=10)
    outcome: list[BaseException] = []
    connections: list[psycopg.Connection[DictRow]] = []

    def stalled_worker() -> None:
        assert job.lease_token is not None
        with connect_checkpoint_database(
            engine, transaction_timeout_ms=int(STALL_TIMEOUT_SECONDS * 1000)
        ) as connection:
            connections.append(connection)
            saver = LeaseFencedCheckpointSaver(
                connection,
                investigation_id=job.investigation_id,
                job_id=job.id,
                lease_token=job.lease_token,
            )
            try:
                saver.put(_config(job.investigation_id), _checkpoint("1"), {"step": 0}, {})
            except BaseException as exc:
                outcome.append(exc)

    worker = threading.Thread(target=stalled_worker, daemon=True)
    worker.start()
    assert stalled.wait(10)
    started = time.monotonic()

    # Without the worker's cooperation, PostgreSQL ends the transaction and releases the
    # job row, so the expired job is reclaimed while the worker is still stalled.
    owner = reclaim(session_factory, timeout_seconds=5)
    reclaimed_after = time.monotonic() - started

    assert owner.lease_token != job.lease_token
    assert reclaimed_after < STALL_TIMEOUT_SECONDS + 1
    assert _rows(engine, job.investigation_id) == dict.fromkeys(CHECKPOINT_TABLES, 0)
    if kind == "active":
        worker.join(10)
        [error] = outcome
        assert isinstance(error, psycopg.errors.TransactionTimeout)
        assert connections[0].closed


def test_heartbeat_renewal_succeeds_while_a_checkpoint_transaction_is_stalled(
    engine: Engine, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    lease_seconds = STALL_LEASE_SECONDS
    enqueue_investigations(session_factory, 1)
    job = reclaim(session_factory)
    assert job.lease_token is not None
    stalled = threading.Event()
    _stall_in_checkpoint_transaction(monkeypatch, "idle", stalled, seconds=10)

    def stalled_worker() -> None:
        assert job.lease_token is not None
        with connect_checkpoint_database(
            engine,
            transaction_timeout_ms=lease_timings(lease_seconds).checkpoint_transaction_timeout_ms,
        ) as connection:
            saver = LeaseFencedCheckpointSaver(
                connection,
                investigation_id=job.investigation_id,
                job_id=job.id,
                lease_token=job.lease_token,
            )
            with contextlib.suppress(psycopg.errors.TransactionTimeout):
                saver.put(_config(job.investigation_id), _checkpoint("1"), {"step": 0}, {})

    threading.Thread(target=stalled_worker, daemon=True).start()
    assert stalled.wait(10)

    # The heartbeat renews with its own limits; the stalled transaction ends first.
    assert processing._renew_lease_with_timeouts(
        session_factory, job.id, job.lease_token, lease_seconds
    )


def test_stalled_checkpoint_fails_the_run_without_a_result_and_the_job_recovers(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    lease_seconds = STALL_LEASE_SECONDS
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    stalled = threading.Event()
    with monkeypatch.context() as patch:
        _stall_in_checkpoint_transaction(patch, "idle", stalled, seconds=3)
        with (
            caplog.at_level(logging.ERROR, logger="agentic_technical_intelligence"),
            pytest.raises(psycopg.errors.TransactionTimeout),
        ):
            process_next_job(session_factory, lease_seconds=lease_seconds)

    assert "error=TransactionTimeout" in caplog.text
    assert _rows(engine, investigation_id) == dict.fromkeys(CHECKPOINT_TABLES, 0)
    failed = _investigation(session_factory, investigation_id)
    assert (failed.status, failed.result) == (InvestigationStatus.RUNNING, None)

    _expire_lease(session_factory, job_id)
    assert process_next_job(session_factory, lease_seconds=lease_seconds) is True
    completed = _investigation(session_factory, investigation_id)
    assert (completed.status, completed.result) == (
        InvestigationStatus.COMPLETED,
        GROUNDED_RESULT,
    )


# --- Lease configuration -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lease_seconds", "checkpoint_ms", "heartbeat_ms"),
    [
        (1.0, 166, 333),
        (30.0, 5000, 10000),
        (MAX_LEASE_DURATION_SECONDS, 1_073_741_823, 2_147_483_647),
    ],
    ids=["minimum-lease", "default-lease", "maximum-lease"],
)
def test_postgresql_enforces_the_lease_derived_timeouts(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    lease_seconds: float,
    checkpoint_ms: int,
    heartbeat_ms: int,
) -> None:
    timings = lease_timings(lease_seconds)
    with connect_checkpoint_database(
        engine, transaction_timeout_ms=timings.checkpoint_transaction_timeout_ms
    ) as connection:
        row = connection.execute("SHOW transaction_timeout").fetchone()
    assert row is not None
    checkpoint_setting = row["transaction_timeout"]

    enqueue_investigations(session_factory, 1)
    job = reclaim(session_factory)
    assert job.lease_token is not None
    renewal_settings: list[tuple[str, str]] = []

    def renew_and_read_settings(session: Session, *args: Any) -> bool:
        renewal_settings.append(
            (
                session.execute(text("SHOW statement_timeout")).scalar_one(),
                session.execute(text("SHOW idle_in_transaction_session_timeout")).scalar_one(),
            )
        )
        return renew_lease(session, *args)

    monkeypatch.setattr(processing, "renew_lease", renew_and_read_settings)
    assert processing._renew_lease_with_timeouts(
        session_factory, job.id, job.lease_token, lease_seconds
    )

    assert _milliseconds(checkpoint_setting) == checkpoint_ms
    assert [tuple(map(_milliseconds, pair)) for pair in renewal_settings] == [
        (heartbeat_ms, heartbeat_ms)
    ]


def _milliseconds(setting: str) -> int:
    """Convert a PostgreSQL duration setting, such as ``166ms`` or ``5s``, to milliseconds."""
    for unit, factor in (("ms", 1), ("s", 1000), ("min", 60_000)):
        if setting.endswith(unit) and setting[: -len(unit)].isdigit():
            return int(setting[: -len(unit)]) * factor
    raise AssertionError(f"Unexpected duration setting: {setting!r}")


def test_unsupported_lease_claims_no_job(session_factory: sessionmaker[Session]) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)

    with pytest.raises(LeaseConfigurationError):
        process_next_job(session_factory, lease_seconds=0.003)

    job = get_job(session_factory, job_id)
    assert (job.status, job.lease_token, job.attempts) == (JobStatus.QUEUED, None, 0)


@pytest.mark.parametrize(
    "setting", ["transaction_timeout", "statement_timeout", "idle_in_transaction_session_timeout"]
)
def test_postgresql_timeout_limit_is_the_largest_value_the_server_accepts(
    engine: Engine, setting: str
) -> None:
    with engine.connect() as connection:
        connection.execute(
            text("SELECT set_config(:setting, :value, true)"),
            {"setting": setting, "value": f"{POSTGRESQL_MAX_TIMEOUT_MS}ms"},
        )
        with pytest.raises(DBAPIError, match="exceeds integer range"):
            connection.execute(
                text("SELECT set_config(:setting, :value, true)"),
                {"setting": setting, "value": f"{POSTGRESQL_MAX_TIMEOUT_MS + 1}ms"},
            )
