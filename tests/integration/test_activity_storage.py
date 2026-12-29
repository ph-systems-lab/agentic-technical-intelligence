"""PostgreSQL tests of durable activity storage by the lease-fenced checkpoint saver."""

import typing
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, TypedDict

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime
from model_fakes import ScriptedValidator
from sqlalchemy import Engine, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.investigations import workflow
from agentic_technical_intelligence.investigations.activity import (
    ActivityStorageError,
    new_activity,
)
from agentic_technical_intelligence.investigations.checkpoints import (
    LeaseFencedCheckpointSaver,
    connect_checkpoint_database,
)
from agentic_technical_intelligence.investigations.job_queue import JobLeaseLostError
from agentic_technical_intelligence.investigations.models import (
    ActivityRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
    Job,
)
from agentic_technical_intelligence.investigations.processing import process_next_job
from agentic_technical_intelligence.investigations.progress import read_progress
from agentic_technical_intelligence.investigations.semantic_validation import (
    ValidationVerdict,
    Verdict,
)
from agentic_technical_intelligence.investigations.workflow import (
    ActivityKind,
    InvestigationState,
    WorkflowContext,
)

from .job_helpers import enqueue_investigations, get_job, reclaim

pytestmark = pytest.mark.integration

DIAGNOSIS_STARTED = ActivityKind.DIAGNOSIS_STARTED.value
REVIEW_STARTED = ActivityKind.REVIEW_STARTED.value
REVISION_STARTED = ActivityKind.REVISION_STARTED.value
REVISION_REVIEW_STARTED = ActivityKind.REVISION_REVIEW_STARTED.value
ALL_REVIEWS = [DIAGNOSIS_STARTED, REVIEW_STARTED, REVISION_STARTED, REVISION_REVIEW_STARTED]

REVISE = ValidationVerdict(Verdict.REVISE_ASSESSMENT, "Unsupported cause.", [])
ACCEPT = ValidationVerdict(Verdict.ACCEPT, "", [])


# --- Helpers -------------------------------------------------------------------------------


def _stored(session_factory: sessionmaker[Session], investigation_id: uuid.UUID) -> list[str]:
    """Return the kinds of the investigation's stored activity, in storage order."""
    with session_factory() as session:
        return list(
            session.scalars(
                select(ActivityRecord.kind)
                .where(ActivityRecord.investigation_id == investigation_id)
                .order_by(ActivityRecord.created_at, ActivityRecord.sequence_number)
            )
        )


def _config(investigation_id: uuid.UUID) -> RunnableConfig:
    return {"configurable": {"thread_id": str(investigation_id), "checkpoint_ns": ""}}


@contextmanager
def _saver(engine: Engine, job: Job) -> Generator[LeaseFencedCheckpointSaver]:
    assert job.lease_token is not None
    with connect_checkpoint_database(engine) as connection:
        yield LeaseFencedCheckpointSaver(
            connection,
            investigation_id=job.investigation_id,
            job_id=job.id,
            lease_token=job.lease_token,
        )


def _write_config(saver: LeaseFencedCheckpointSaver, investigation_id: uuid.UUID) -> RunnableConfig:
    """Store an empty checkpoint and return the config its task writes refer to."""
    return saver.put(_config(investigation_id), empty_checkpoint(), {"step": 0}, {})


def _evidence(evidence_id: str | None = None) -> dict[str, Any]:
    return {
        "id": evidence_id or str(uuid.uuid4()),
        "source": "mcp:get_customer",
        "summary": "Result of tool get_customer.",
        "outcome": "observed",
        "observed_at": "2026-11-09T12:00:00+00:00",
        "data": {"reference": "CUST-1001"},
    }


def _expire_lease(session_factory: sessionmaker[Session], job_id: int) -> None:
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )


def _investigation(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> Investigation:
    with session_factory() as session:
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None
        return investigation


def _crash_once(
    monkeypatch: pytest.MonkeyPatch, step_name: str, when: Callable[[InvestigationState], bool]
) -> list[bool]:
    """Make ``step_name`` crash the worker the first time ``when`` holds as it starts."""
    step = getattr(workflow, step_name)
    crashed: list[bool] = []

    def crashing(state: InvestigationState, runtime: Runtime[WorkflowContext]) -> dict[str, object]:
        if when(state) and not crashed:
            crashed.append(True)
            raise RuntimeError("worker crashed")
        return step(state, runtime)

    monkeypatch.setattr(workflow, step_name, crashing)
    return crashed


def _script_validator(
    monkeypatch: pytest.MonkeyPatch, *verdicts: ValidationVerdict
) -> ScriptedValidator:
    validator = ScriptedValidator(*verdicts)
    monkeypatch.setattr(workflow, "_default_validator", lambda: validator)
    return validator


# --- Order ---------------------------------------------------------------------------------


def test_each_phase_is_stored_once_in_workflow_order(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation = _investigation(
        session_factory, get_job(session_factory, job_id).investigation_id
    )
    _script_validator(monkeypatch, REVISE, ACCEPT)

    assert process_next_job(session_factory) is True

    assert _stored(session_factory, investigation.id) == ALL_REVIEWS
    with session_factory() as session:
        progress = read_progress(session, investigation, None)
    assert progress is not None
    assert progress.status == InvestigationStatus.COMPLETED
    assert [record.kind for record in progress.activity] == ALL_REVIEWS


def test_evidence_and_activity_of_one_task_are_stored_together(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    enqueue_investigations(session_factory, 1)
    job = reclaim(session_factory)
    evidence = _evidence()
    first, second = new_activity(DIAGNOSIS_STARTED), new_activity(REVIEW_STARTED)

    with _saver(engine, job) as saver:
        config = _write_config(saver, job.investigation_id)
        saver.put_writes(
            config, [("evidence", [evidence]), ("activity", [first, second])], "task-1"
        )

    with session_factory() as session:
        [stored_evidence] = session.scalars(
            select(EvidenceRecord).where(EvidenceRecord.investigation_id == job.investigation_id)
        ).all()
        activity = session.scalars(
            select(ActivityRecord)
            .where(ActivityRecord.investigation_id == job.investigation_id)
            .order_by(ActivityRecord.created_at, ActivityRecord.sequence_number)
        ).all()
    assert str(stored_evidence.id) == evidence["id"]
    # One transaction; the task's activity keeps the order it was recorded in.
    assert [str(record.id) for record in activity] == [first["id"], second["id"]]
    assert {record.created_at for record in activity} == {stored_evidence.created_at}


# --- Idempotence and fencing ---------------------------------------------------------------


def test_storing_the_same_activity_again_is_a_no_op(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    enqueue_investigations(session_factory, 1)
    job = reclaim(session_factory)
    activity = new_activity(REVIEW_STARTED)

    with _saver(engine, job) as saver:
        config = _write_config(saver, job.investigation_id)
        saver.put_writes(config, [("activity", [activity])], "task-1")
        saver.put_writes(config, [("activity", [activity])], "task-1")
        # A repeated step records a new event at the same index; the saver keeps the first.
        saver.put_writes(config, [("activity", [new_activity(REVIEW_STARTED)])], "task-1")

    assert _stored(session_factory, job.investigation_id) == [REVIEW_STARTED]


def test_stale_worker_cannot_store_activity(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    stale_job = reclaim(session_factory)
    with _saver(engine, stale_job) as stale:
        config = _write_config(stale, stale_job.investigation_id)
        _expire_lease(session_factory, job_id)
        reclaim(session_factory)

        with pytest.raises(JobLeaseLostError):
            stale.put_writes(config, [("activity", [new_activity(REVIEW_STARTED)])], "task-1")

    assert _stored(session_factory, stale_job.investigation_id) == []


def test_activity_id_of_another_investigation_is_refused(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    enqueue_investigations(session_factory, 2)
    first_job, second_job = reclaim(session_factory), reclaim(session_factory)
    activity = new_activity(REVIEW_STARTED)

    with _saver(engine, first_job) as saver:
        config = _write_config(saver, first_job.investigation_id)
        saver.put_writes(config, [("activity", [activity])], "task-1")
    with _saver(engine, second_job) as saver:
        config = _write_config(saver, second_job.investigation_id)
        with pytest.raises(ActivityStorageError):
            saver.put_writes(config, [("activity", [activity])], "task-1")

    assert _stored(session_factory, first_job.investigation_id) == [REVIEW_STARTED]
    assert _stored(session_factory, second_job.investigation_id) == []


# --- Recovery ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("step_name", "when", "verdicts", "interrupted"),
    [
        pytest.param(
            "diagnose",
            lambda state: state["status"] == "stopping",
            (ACCEPT,),
            [DIAGNOSIS_STARTED],
            id="during-diagnosis",
        ),
        pytest.param(
            "validate",
            lambda state: True,
            (ACCEPT,),
            [DIAGNOSIS_STARTED, REVIEW_STARTED],
            id="during-review",
        ),
        pytest.param(
            "diagnose",
            lambda state: state["status"] == "revising",
            (REVISE, ACCEPT),
            [DIAGNOSIS_STARTED, REVIEW_STARTED, REVISION_STARTED],
            id="during-revision",
        ),
        pytest.param(
            "validate",
            lambda state: state["semantic_revisions"] == 1,
            (REVISE, ACCEPT),
            ALL_REVIEWS,
            id="during-second-review",
        ),
    ],
)
def test_recovery_records_each_phase_exactly_once(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    step_name: str,
    when: Callable[[InvestigationState], bool],
    verdicts: tuple[ValidationVerdict, ...],
    interrupted: list[str],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    _script_validator(monkeypatch, *verdicts)
    crashed = _crash_once(monkeypatch, step_name, when)
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    assert crashed
    assert _stored(session_factory, investigation_id) == interrupted
    _expire_lease(session_factory, job_id)

    assert process_next_job(session_factory) is True

    expected = ALL_REVIEWS if len(verdicts) == 2 else [DIAGNOSIS_STARTED, REVIEW_STARTED]
    assert _stored(session_factory, investigation_id) == expected
    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.COMPLETED


def test_review_whose_revision_request_was_lost_records_the_revision_once(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first review asks for a revision, but the worker dies before it is checkpointed; the
    # resumed review asks again, recording a new event in place of the lost one.
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    _script_validator(monkeypatch, REVISE, REVISE, ACCEPT)
    step = workflow.validate
    crashed: list[bool] = []

    def crashing(state: InvestigationState, runtime: Runtime[WorkflowContext]) -> dict[str, object]:
        update = step(state, runtime)
        if not crashed:
            crashed.append(True)
            raise RuntimeError("worker crashed")
        return update

    monkeypatch.setattr(workflow, "validate", crashing)
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    assert _stored(session_factory, investigation_id) == [DIAGNOSIS_STARTED, REVIEW_STARTED]
    _expire_lease(session_factory, job_id)

    assert process_next_job(session_factory) is True

    assert _stored(session_factory, investigation_id) == ALL_REVIEWS


# --- Checkpoints written before activity existed -------------------------------------------

# Workflow version 3 state as it was before the activity channel was added.
_PreActivityState = TypedDict(  # pyrefly: ignore[invalid-argument]
    "_PreActivityState",
    {
        name: hint
        for name, hint in typing.get_type_hints(InvestigationState, include_extras=True).items()
        if name != "activity"
    },
)


def _without_activity(step: Callable[..., dict[str, object]]) -> Callable[..., dict[str, object]]:
    def run(state: InvestigationState, runtime: Runtime[WorkflowContext]) -> dict[str, object]:
        update = step(state, runtime)
        update.pop("activity", None)
        return update

    return run


def _pre_activity_workflow(saver: LeaseFencedCheckpointSaver) -> Any:
    """Return workflow version 3 as it was before it recorded activity."""
    builder = StateGraph(  # pyrefly: ignore[bad-specialization]
        _PreActivityState, context_schema=WorkflowContext
    )
    for name in workflow.STEPS:
        builder.add_node(name, _without_activity(getattr(workflow, name)))
    builder.add_edge(START, "decide")
    builder.add_conditional_edges("decide", workflow._next_step)
    builder.add_conditional_edges("collect_evidence", workflow._next_step)
    builder.add_conditional_edges("diagnose", workflow._after_diagnosis)
    builder.add_conditional_edges("validate", workflow._after_validation)
    return builder.compile(checkpointer=saver)


def _activity_channel_rows(engine: Engine, investigation_id: uuid.UUID) -> int:
    with engine.connect() as connection:
        return connection.execute(
            text(
                "SELECT (SELECT count(*) FROM investigations.checkpoint_blobs"
                "  WHERE thread_id = :thread AND channel = 'activity')"
                " + (SELECT count(*) FROM investigations.checkpoints"
                "  WHERE thread_id = :thread AND checkpoint -> 'channel_versions' ? 'activity')"
            ),
            {"thread": str(investigation_id)},
        ).scalar_one()


def test_checkpoint_from_before_activity_existed_resumes_without_a_new_version(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    validator: ScriptedValidator,
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    current_initial_state = workflow.initial_state

    def pre_activity_initial_state(*arguments: str) -> dict[str, Any]:
        state = current_initial_state(*arguments)
        return {key: value for key, value in state.items() if key != "activity"}

    with monkeypatch.context() as patch:
        patch.setattr(workflow, "build_workflow", _pre_activity_workflow)
        patch.setattr(workflow, "initial_state", pre_activity_initial_state)
        _crash_once(patch, "validate", lambda state: True)
        with pytest.raises(RuntimeError, match="worker crashed"):
            process_next_job(session_factory)
    # The interrupted workflow's checkpoints have no activity channel at all.
    assert _activity_channel_rows(engine, investigation_id) == 0
    assert _stored(session_factory, investigation_id) == []
    _expire_lease(session_factory, job_id)

    assert process_next_job(session_factory) is True

    # Resumed by the current workflow, of the same version, at the interrupted review.
    investigation = _investigation(session_factory, investigation_id)
    assert (investigation.status, investigation.validation_outcome) == (
        InvestigationStatus.COMPLETED,
        "accepted",
    )
    assert len(validator.cases) == 1
    # Phases that ran before the upgrade are not reconstructed.
    assert _stored(session_factory, investigation_id) == []
    assert get_job(session_factory, job_id).attempts == 2


def test_checkpoint_from_before_activity_existed_records_later_phases(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    current_initial_state = workflow.initial_state

    def pre_activity_initial_state(*arguments: str) -> dict[str, Any]:
        state = current_initial_state(*arguments)
        return {key: value for key, value in state.items() if key != "activity"}

    with monkeypatch.context() as patch:
        patch.setattr(workflow, "build_workflow", _pre_activity_workflow)
        patch.setattr(workflow, "initial_state", pre_activity_initial_state)
        _crash_once(patch, "diagnose", lambda state: state["status"] == "stopping")
        with pytest.raises(RuntimeError, match="worker crashed"):
            process_next_job(session_factory)
    _expire_lease(session_factory, job_id)

    assert process_next_job(session_factory) is True

    assert _stored(session_factory, investigation_id) == [REVIEW_STARTED]
    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.COMPLETED
