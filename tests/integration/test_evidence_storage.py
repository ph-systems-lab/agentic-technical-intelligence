"""PostgreSQL tests of durable evidence storage and the model context built from evidence."""

import logging
import threading
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.runtime import Runtime
from model_fakes import InvestigatingModel
from sqlalchemy import URL, Engine, create_engine, pool, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.investigations import workflow
from agentic_technical_intelligence.investigations.checkpoints import (
    LeaseFencedCheckpointSaver,
    connect_checkpoint_database,
)
from agentic_technical_intelligence.investigations.diagnosis import (
    Confidence,
    Diagnosis,
    Escalation,
    Finding,
    InvestigationOutcome,
)
from agentic_technical_intelligence.investigations.evidence import EvidenceStorageError
from agentic_technical_intelligence.investigations.job_queue import JobLeaseLostError, enqueue_job
from agentic_technical_intelligence.investigations.models import (
    DiagnosisRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
    Job,
)
from agentic_technical_intelligence.investigations.processing import process_next_job
from agentic_technical_intelligence.investigations.workflow import (
    InvestigationState,
    WorkflowContext,
)

from .access_helpers import (
    INITIATING_ENGINEER_ID,
    authorized_investigation_fields,
    revoke_customer_access,
)
from .job_helpers import get_job, reclaim

pytestmark = pytest.mark.integration


def _add_investigation(
    session_factory: sessionmaker[Session], customer_reference: str = "CUST-1001"
) -> tuple[uuid.UUID, int, uuid.UUID]:
    """Create a pending investigation with a queued job; return its ID, job ID, and customer."""
    authorization = authorized_investigation_fields(session_factory, customer_reference)
    with session_factory.begin() as session:
        investigation = Investigation(
            **authorization,
            customer_reference=customer_reference,
            problem_description="Imports fail.",
        )
        session.add(investigation)
        session.flush()
        job_id = enqueue_job(session, investigation.id).id
    return investigation.id, job_id, authorization["customer_id"]


def _stored(session_factory: sessionmaker[Session], investigation_id: uuid.UUID) -> list[Any]:
    with session_factory() as session:
        return list(
            session.scalars(
                select(EvidenceRecord)
                .where(EvidenceRecord.investigation_id == investigation_id)
                .order_by(EvidenceRecord.created_at, EvidenceRecord.observed_at)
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


def _state(engine: Engine, investigation_id: uuid.UUID) -> dict[str, Any]:
    reader = Job(id=0, investigation_id=investigation_id, lease_token=uuid.uuid4())
    with _saver(engine, reader) as saver:
        return workflow.build_workflow(saver).get_state(_config(investigation_id)).values


def _write_config(saver: LeaseFencedCheckpointSaver, investigation_id: uuid.UUID) -> RunnableConfig:
    """Store an empty checkpoint and return the config its task writes refer to."""
    return saver.put(_config(investigation_id), empty_checkpoint(), {"step": 0}, {})


def _record(evidence_id: str | None = None) -> dict[str, Any]:
    return {
        "id": evidence_id or str(uuid.uuid4()),
        "source": "mcp:get_customer",
        "summary": "Result of tool get_customer.",
        "outcome": "observed",
        "observed_at": "2026-11-09T12:00:00+00:00",
        "data": {"reference": "CUST-1001"},
    }


def test_evidence_is_stored_with_the_workflow_and_survives_a_restart(
    engine: Engine, session_factory: sessionmaker[Session], migrated_database_url: URL
) -> None:
    investigation_id, _, customer_id = _add_investigation(session_factory)

    assert process_next_job(session_factory) is True
    engine.dispose()  # Simulates the application and worker restarting.

    restarted = create_engine(migrated_database_url, poolclass=pool.NullPool)
    try:
        stored = _stored(sessionmaker(bind=restarted), investigation_id)
        checkpointed = _state(restarted, investigation_id)["evidence"]
    finally:
        restarted.dispose()
    assert [str(row.id) for row in stored] == [item["id"] for item in checkpointed]
    assert all(row.customer_id == customer_id for row in stored)
    # The customer verification is not evidence; only the tool result is stored.
    [tool_row] = stored
    assert (tool_row.source, tool_row.outcome) == ("mcp:get_customer", "observed")
    assert tool_row.data == {"customer_id": str(customer_id), "reference": "CUST-1001"}
    assert tool_row.observed_at is not None
    assert tool_row.observed_at.isoformat() == checkpointed[0]["observed_at"]


def test_repeated_step_stores_only_committed_evidence_and_resumes_with_it_in_context(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
) -> None:
    investigation_id, job_id, _ = _add_investigation(session_factory)
    collect_evidence = workflow.collect_evidence
    attempts: list[int] = []

    def crash_once(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        result = collect_evidence(state, runtime)
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("worker crashed")
        return result

    monkeypatch.setattr(workflow, "collect_evidence", crash_once)
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    # The interrupted step's evidence was never committed.
    assert _stored(session_factory, investigation_id) == []

    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )
    inference_model.requests.clear()
    assert process_next_job(session_factory) is True

    stored = _stored(session_factory, investigation_id)
    assert [row.source for row in stored] == ["mcp:get_customer"]
    # The resumed workflow's checkpointed evidence is exactly the stored evidence, in order,
    # so each record keeps its position and model-facing handle across the crash.
    evidence = _state(engine, investigation_id)["evidence"]
    assert [record["id"] for record in evidence] == [str(row.id) for row in stored]
    # The resumed workflow's model context references the stored evidence by handle only.
    last_context = inference_model.requests[-1][-1].content
    assert '"evidence_ids": ["E1"]' in last_context
    assert not any(str(row.id) in last_context for row in stored)
    assert '"reference": "CUST-1001"' in last_context
    # The recovered diagnosis cited E1 and stores the canonical ID it stands for.
    assert '"evidence_ids": ["E1"]' in inference_model.diagnosis_requests[-1][-1].content
    with session_factory() as session:
        diagnosis = session.get(DiagnosisRecord, investigation_id)
    assert diagnosis is not None
    assert diagnosis.content["root_cause"]["evidence_ids"] == [str(stored[0].id)]


def test_recovery_after_access_revocation_requests_and_stores_no_diagnosis(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
    caplog: pytest.LogCaptureFixture,
) -> None:
    investigation_id, job_id, customer_id = _add_investigation(session_factory)
    diagnose = workflow.diagnose

    def crash(state: InvestigationState, runtime: Runtime[WorkflowContext]) -> dict[str, object]:
        raise RuntimeError("worker crashed")

    # The worker crashes once the checkpoint holds the evidence its handles name.
    monkeypatch.setattr(workflow, "diagnose", crash)
    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory)
    monkeypatch.setattr(workflow, "diagnose", diagnose)
    stored = _stored(session_factory, investigation_id)
    assert [row.source for row in stored] == ["mcp:get_customer"]

    revoke_customer_access(session_factory, INITIATING_ENGINEER_ID, customer_id)
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )
    inference_model.requests.clear()
    inference_model.diagnosis_requests.clear()
    with caplog.at_level(logging.WARNING):
        assert process_next_job(session_factory) is True

    assert "initiating engineer is not authorized; job not executed" in caplog.text
    assert inference_model.requests == []
    assert inference_model.diagnosis_requests == []
    assert get_job(session_factory, job_id).status == "failed"
    with session_factory() as session:
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None
        assert investigation.status == InvestigationStatus.FAILED
        assert session.get(DiagnosisRecord, investigation_id) is None
    # The evidence collected before revocation is preserved.
    assert [row.id for row in _stored(session_factory, investigation_id)] == [
        row.id for row in stored
    ]


def test_diagnosis_citing_a_stored_customer_verification_is_not_stored(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id, job_id, customer_id = _add_investigation(session_factory)
    # As workflow version 1 stored it, next to a tool result that may be cited.
    verification, tool_result = (
        EvidenceRecord(
            id=uuid.uuid4(),
            investigation_id=investigation_id,
            customer_id=customer_id,
            source=source,
            summary="Summary.",
        )
        for source in ("investigation", "mcp:get_customer")
    )
    cited = [str(tool_result.id), str(verification.id)]
    with session_factory.begin() as session:
        session.add_all([verification, tool_result])
    diagnosis = Diagnosis(
        confidence=Confidence.LOW,
        root_cause=Finding(statement="The API key expired.", evidence_ids=cited),
        escalation=Escalation(recommended=False),
    )

    def handler(*_: object) -> InvestigationOutcome:
        return InvestigationOutcome("Result.", diagnosis)

    assert process_next_job(session_factory, handler) is True

    assert get_job(session_factory, job_id).status == "failed"
    with session_factory() as session:
        investigation = session.get_one(Investigation, investigation_id)
        assert (investigation.status, investigation.result) == (InvestigationStatus.FAILED, None)
        assert session.get(DiagnosisRecord, investigation_id) is None
    # The rejected diagnosis changes no evidence.
    assert {str(row.id) for row in _stored(session_factory, investigation_id)} == set(cited)


def test_storing_the_same_evidence_again_is_a_no_op(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    investigation_id, _, _ = _add_investigation(session_factory)
    job = reclaim(session_factory)
    record = _record()

    with _saver(engine, job) as saver:
        config = _write_config(saver, investigation_id)
        saver.put_writes(config, [("evidence", [record])], "task-1")
        saver.put_writes(config, [("evidence", [record])], "task-1")

    [row] = _stored(session_factory, investigation_id)
    assert str(row.id) == record["id"]


# Task writes as (channel, value) pairs; an evidence value names the records it holds.
Writes = list[tuple[str, Any]]


@pytest.mark.parametrize(
    ("batches", "expected"),
    [
        pytest.param(
            [[("status", "a")], [("evidence", ["A"])]], [], id="evidence-at-index-of-status"
        ),
        pytest.param(
            [[("evidence", ["A"])], [("status", "b"), ("evidence", ["B"])]],
            ["A", "B"],
            id="evidence-repeated-at-a-new-index",
        ),
        pytest.param(
            [[("status", "a"), ("evidence", ["A"])], [("evidence", ["B"])]],
            ["A"],
            id="evidence-repeated-at-index-of-status",
        ),
        pytest.param(
            [[("status", "a"), ("evidence", ["A"])], [("status", "a"), ("evidence", ["A"])]],
            ["A"],
            id="identical-repeat",
        ),
        pytest.param(
            [[("status", "a"), ("evidence", ["A"])], [("status", "b"), ("evidence", ["B"])]],
            ["A"],
            id="conflicting-repeat",
        ),
    ],
)
def test_stored_evidence_matches_the_evidence_writes_the_saver_retains(
    engine: Engine,
    session_factory: sessionmaker[Session],
    batches: list[Writes],
    expected: list[str],
) -> None:
    investigation_id, _, _ = _add_investigation(session_factory)
    job = reclaim(session_factory)
    records = {name: _record() for name in ("A", "B")}

    def resolved(writes: Writes) -> Writes:
        return [
            (channel, [records[name] for name in value] if channel == "evidence" else value)
            for channel, value in writes
        ]

    with _saver(engine, job) as saver:
        config = _write_config(saver, investigation_id)
        for writes in batches:
            saver.put_writes(config, resolved(writes), "task-1")
        stored_tuple = saver.get_tuple(config)

    assert stored_tuple is not None
    retained = [
        record["id"]
        for _, channel, value in stored_tuple.pending_writes or []
        if channel == "evidence"
        for record in value
    ]
    assert retained == [records[name]["id"] for name in expected]
    stored = [str(row.id) for row in _stored(session_factory, investigation_id)]
    assert sorted(stored) == sorted(retained)


def test_stale_worker_cannot_store_evidence(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    investigation_id, job_id, _ = _add_investigation(session_factory)
    stale_job = reclaim(session_factory)
    with _saver(engine, stale_job) as stale:
        config = _write_config(stale, investigation_id)
        with session_factory.begin() as session:
            session.execute(
                update(Job)
                .where(Job.id == job_id)
                .values(lease_expires_at=text("now() - interval '1 second'"))
            )
        reclaim(session_factory)

        with pytest.raises(JobLeaseLostError):
            stale.put_writes(config, [("evidence", [_record()])], "task-1")

    assert _stored(session_factory, investigation_id) == []


def test_evidence_id_of_another_investigation_is_refused(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    first_id, _, _ = _add_investigation(session_factory)
    second_id, _, _ = _add_investigation(session_factory, "CUST-2002")
    first_job, second_job = reclaim(session_factory), reclaim(session_factory)
    record = _record()

    with _saver(engine, first_job) as saver:
        saver.put_writes(_write_config(saver, first_id), [("evidence", [record])], "task-1")
    with _saver(engine, second_job) as saver:
        config = _write_config(saver, second_id)
        with pytest.raises(EvidenceStorageError):
            saver.put_writes(config, [("evidence", [record])], "task-1")

    assert [str(row.id) for row in _stored(session_factory, first_id)] == [record["id"]]
    assert _stored(session_factory, second_id) == []


@pytest.mark.parametrize(
    "customer_references",
    [("CUST-1001", "CUST-2002"), ("CUST-1001", "CUST-1001")],
    ids=["different-customers", "same-customer"],
)
def test_concurrent_investigations_keep_isolated_evidence_and_context(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    inference_model: InvestigatingModel,
    customer_references: tuple[str, str],
) -> None:
    investigations = [
        _add_investigation(session_factory, reference) for reference in customer_references
    ]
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

    monkeypatch.setattr(workflow, "collect_evidence", collect_evidence_together)
    workers = [threading.Thread(target=work) for _ in investigations]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)

    assert errors == []
    customer_ids = {str(customer_id) for _, _, customer_id in investigations}
    for investigation_id, job_id, customer_id in investigations:
        assert get_job(session_factory, job_id).status == "completed"
        with session_factory() as session:
            investigation = session.get(Investigation, investigation_id)
            assert investigation is not None
            assert investigation.status == InvestigationStatus.COMPLETED
        stored = _stored(session_factory, investigation_id)
        assert len(stored) == 1
        assert all(row.customer_id == customer_id for row in stored)
        assert stored[0].data == {"customer_id": str(customer_id), "reference": "CUST-1001"}
        # Both diagnoses cite handle E1; each resolves to its own investigation's evidence.
        with session_factory() as session:
            diagnosis = session.get(DiagnosisRecord, investigation_id)
        assert diagnosis is not None
        assert diagnosis.content["root_cause"]["evidence_ids"] == [str(stored[0].id)]
    assert len(inference_model.diagnosis_requests) == 2
    for messages in inference_model.diagnosis_requests:
        assert '"evidence_ids": ["E1"]' in messages[-1].content
    # Every model context names at most one of the investigations' customers.
    for messages in inference_model.requests:
        named = {customer for customer in customer_ids if customer in messages[-1].content}
        assert len(named) <= 1
