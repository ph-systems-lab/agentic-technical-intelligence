import logging
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from model_fakes import (
    GROUNDED_RESULT,
    INSUFFICIENT_RESULT,
    ROOT_CAUSE,
    ScriptedValidator,
    is_validation_request,
)
from openinference.semconv.trace import SpanAttributes
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import URL, Engine, create_engine, func, pool, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity.dependencies import require_engineer
from agentic_technical_intelligence.identity.sessions import AuthenticatedEngineer
from agentic_technical_intelligence.inference.config import DEFAULT_VALIDATOR_MAX_TOKENS
from agentic_technical_intelligence.inference.provider import ChatMessage
from agentic_technical_intelligence.investigations import api as investigations_api
from agentic_technical_intelligence.investigations import workflow
from agentic_technical_intelligence.investigations.cancellation import Cancellation
from agentic_technical_intelligence.investigations.diagnosis import (
    NOT_VALIDATED_NOTICE,
    Confidence,
    Diagnosis,
    Escalation,
    Finding,
    InvestigationOutcome,
    insufficient_evidence_diagnosis,
)
from agentic_technical_intelligence.investigations.job_queue import claim_next_job
from agentic_technical_intelligence.investigations.models import (
    DiagnosisRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
    ValidationOutcome,
)
from agentic_technical_intelligence.investigations.processing import (
    JobHandler,
    process_next_job,
)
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
    WORKFLOW_VERSION,
    InvestigationFailedError,
)

from .access_helpers import grant_customer_access
from .inference_helpers import (
    INVESTIGATOR_MODEL,
    isolated_inference_environment,
    running_mock_inference_server,
)

pytestmark = pytest.mark.integration

PAYLOAD = {"customer_reference": "CUST-1001", "problem_description": "Nightly import fails."}
ENGINEER = AuthenticatedEngineer(
    id=uuid.UUID("00000000-0000-0000-0000-00000000e001"), email=None, display_name=None
)
WORKER_COMMAND = [sys.executable, "-m", "agentic_technical_intelligence.worker"]


def _client_for(
    session_factory: sessionmaker[Session], raise_server_exceptions: bool = True
) -> TestClient:
    def override_session() -> Iterator[Session]:
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    # Authentication is covered by test_auth.py.
    app.dependency_overrides[require_engineer] = lambda: ENGINEER
    grant_customer_access(session_factory, ENGINEER.id, PAYLOAD["customer_reference"])
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


@pytest.fixture
def client(session_factory: sessionmaker[Session]) -> Iterator[TestClient]:
    try:
        yield _client_for(session_factory)
    finally:
        app.dependency_overrides.clear()


def _jobs_for(session_factory: sessionmaker[Session], investigation_id: str) -> list[Job]:
    with session_factory() as session:
        return list(
            session.scalars(select(Job).where(Job.investigation_id == uuid.UUID(investigation_id)))
        )


def _count(session_factory: sessionmaker[Session], model: type[Investigation] | type[Job]) -> int:
    with session_factory() as session:
        return session.scalar(select(func.count()).select_from(model)) or 0


def _expire_lease(session_factory: sessionmaker[Session], job_id: int) -> None:
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )


def test_create_investigation_enqueues_exactly_one_job_without_executing_it(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    response = client.post("/investigations", json=PAYLOAD)

    assert response.status_code == 201
    assert response.json()["status"] == "pending"
    assert response.json()["result"] is None
    [job] = _jobs_for(session_factory, response.json()["id"])
    assert job.status == JobStatus.QUEUED
    assert job.attempts == 0


def test_create_investigation_rolls_back_when_enqueueing_fails(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    # A real database failure while inserting the job, after the investigation was inserted.
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE FUNCTION fail_job_insert() RETURNS trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'simulated enqueue failure'; END $$"
            )
        )
        connection.execute(
            text(
                "CREATE TRIGGER fail_job_insert BEFORE INSERT ON investigations.jobs "
                "FOR EACH ROW EXECUTE FUNCTION fail_job_insert()"
            )
        )
    try:
        response = _client_for(session_factory, raise_server_exceptions=False).post(
            "/investigations", json=PAYLOAD
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 500
    assert _count(session_factory, Investigation) == 0
    assert _count(session_factory, Job) == 0


def test_investigation_progresses_to_completed_with_persisted_result(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    statuses_during_execution: list[str] = []

    def handler(
        job_id: int, investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        statuses_during_execution.append(
            client.get(f"/investigations/{investigation_id}").json()["status"]
        )
        return InvestigationOutcome(GROUNDED_RESULT)

    assert process_next_job(session_factory, handler) is True

    response = client.get(f"/investigations/{created['id']}")
    assert statuses_during_execution == ["running"]
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["result"] == GROUNDED_RESULT
    [job] = _jobs_for(session_factory, created["id"])
    assert job.status == JobStatus.COMPLETED


def test_stale_worker_cannot_overwrite_current_owners_result(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    [job] = _jobs_for(session_factory, created["id"])

    def current_owner(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        return InvestigationOutcome("current owner's result")

    def stale_worker(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # While this worker stalls, its lease expires and another worker completes the job.
        _expire_lease(session_factory, job.id)
        assert process_next_job(session_factory, current_owner) is True
        return InvestigationOutcome("stale worker's result")

    assert process_next_job(session_factory, stale_worker) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert response["status"] == "completed"
    assert response["result"] == "current owner's result"
    [job] = _jobs_for(session_factory, created["id"])
    assert job.status == JobStatus.COMPLETED
    assert job.attempts == 2


def test_lost_lease_rolls_back_investigation_completion(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    [job] = _jobs_for(session_factory, created["id"])
    current_tokens: list[uuid.UUID | None] = []

    def stale_worker(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # Another worker recovers the job but has not finished it. The default 30-second lease
        # means no heartbeat runs here, so only the fenced completion transaction protects it.
        _expire_lease(session_factory, job.id)
        with session_factory.begin() as session:
            recovered = claim_next_job(session)
            assert recovered is not None
            current_tokens.append(recovered.lease_token)
        return InvestigationOutcome("stale worker's result")

    assert process_next_job(session_factory, stale_worker) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert response["status"] == "running"
    assert response["result"] is None
    [job] = _jobs_for(session_factory, created["id"])
    assert job.status == JobStatus.RUNNING
    assert job.lease_token == current_tokens[0]


def test_recovered_investigation_completes_once_with_the_same_result(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    # A worker claims the job and crashes before completing it.
    with session_factory.begin() as session:
        crashed = claim_next_job(session)
        assert crashed is not None
    _expire_lease(session_factory, crashed.id)

    assert process_next_job(session_factory) is True
    assert process_next_job(session_factory) is False

    response = client.get(f"/investigations/{created['id']}").json()
    assert response["status"] == "completed"
    assert response["result"] == GROUNDED_RESULT
    [job] = _jobs_for(session_factory, created["id"])
    assert job.status == JobStatus.COMPLETED
    assert job.attempts == 2


def _attempt_spans(span_exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    spans = [s for s in span_exporter.get_finished_spans() if s.name == "investigation_attempt"]
    return sorted(spans, key=lambda s: s.start_time or 0)


def test_execution_attempt_is_traced_in_the_investigation_session(
    client: TestClient,
    session_factory: sessionmaker[Session],
    span_exporter: InMemorySpanExporter,
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()

    assert process_next_job(session_factory) is True

    [attempt] = _attempt_spans(span_exporter)
    assert attempt.parent is None
    assert attempt.attributes is not None
    assert attempt.attributes[SpanAttributes.SESSION_ID] == created["id"]
    assert attempt.attributes["job.attempt"] == 1
    assert attempt.attributes["attempt.outcome"] == "completed"
    # Phoenix lists traces and sessions by the root span's input and output.
    assert attempt.attributes[SpanAttributes.INPUT_VALUE] == PAYLOAD["problem_description"]
    assert attempt.attributes[SpanAttributes.OUTPUT_VALUE] == "completed"
    assert attempt.attributes["workflow.resumed"] is False
    assert attempt.attributes["investigation.stop_reason"] == "model_finished"
    assert attempt.attributes["diagnosis.confidence"] == "moderate"
    [validation] = [s for s in span_exporter.get_finished_spans() if s.name == "validate_diagnosis"]
    assert validation.attributes is not None
    assert validation.attributes["diagnosis.accepted"] is True


def test_execution_attempt_records_no_problem_description_without_content_capture(
    client: TestClient,
    session_factory: sessionmaker[Session],
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "false")
    client.post("/investigations", json=PAYLOAD)

    assert process_next_job(session_factory) is True

    [attempt] = _attempt_spans(span_exporter)
    assert attempt.attributes is not None
    assert attempt.attributes["attempt.outcome"] == "completed"
    recorded = " ".join(str(span.attributes) for span in span_exporter.get_finished_spans())
    assert PAYLOAD["problem_description"] not in recorded


def test_recovered_execution_is_a_separate_trace_in_the_same_session(
    client: TestClient,
    session_factory: sessionmaker[Session],
    span_exporter: InMemorySpanExporter,
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    [job] = _jobs_for(session_factory, created["id"])

    def current_owner(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        return InvestigationOutcome("current owner's result")

    def stale_worker(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # The job is recovered and completed by another attempt while this one stalls.
        _expire_lease(session_factory, job.id)
        assert process_next_job(session_factory, current_owner) is True
        return InvestigationOutcome("stale worker's result")

    assert process_next_job(session_factory, stale_worker) is True

    first, second = _attempt_spans(span_exporter)
    assert first.context is not None and second.context is not None
    assert first.context.trace_id != second.context.trace_id
    for attempt, number, outcome in ((first, 1, "lease_lost"), (second, 2, "completed")):
        assert attempt.parent is None
        assert attempt.attributes is not None
        assert attempt.attributes[SpanAttributes.SESSION_ID] == created["id"]
        assert attempt.attributes["job.attempt"] == number
        assert attempt.attributes["customer_access.verified"] is True
        assert attempt.attributes["attempt.outcome"] == outcome


# Inference settings a developer's environment may set, which must not reach the worker.
HOSTED_INFERENCE_SETTINGS = {
    "INFERENCE_PROVIDER": "openai_compatible",
    "INFERENCE_BASE_URL": "https://inference.example.com/v1",
    "INFERENCE_MODEL": "hosted-model",
    "INFERENCE_API_KEY": "sk-not-a-real-key",
    "INFERENCE_TEMPERATURE": "0.7",
}


@pytest.mark.parametrize(
    "surrounding_settings",
    [{}, {"INFERENCE_PROVIDER": "vllm"}, HOSTED_INFERENCE_SETTINGS],
    ids=["unset", "vllm", "openai_compatible"],
)
def test_result_survives_api_and_worker_restarts(
    migrated_database_url: URL,
    monkeypatch: pytest.MonkeyPatch,
    surrounding_settings: dict[str, str],
) -> None:
    for name, value in surrounding_settings.items():
        monkeypatch.setenv(name, value)
    url = migrated_database_url.render_as_string(hide_password=False)

    def start_api() -> tuple[TestClient, Engine]:
        engine = create_engine(migrated_database_url, poolclass=pool.NullPool)
        return _client_for(sessionmaker(bind=engine, expire_on_commit=False)), engine

    first_client, first_engine = start_api()
    try:
        created = first_client.post("/investigations", json=PAYLOAD).json()
    finally:
        app.dependency_overrides.clear()
        first_engine.dispose()

    with running_mock_inference_server() as inference_server:
        worker_env = {
            **isolated_inference_environment(inference_server.base_url, INVESTIGATOR_MODEL),
            "DATABASE_URL": url,
        }
        # The surrounding credentials and tuning do not reach the worker either.
        assert "INFERENCE_API_KEY" not in worker_env
        assert "INFERENCE_TEMPERATURE" not in worker_env
        worker = subprocess.Popen(
            WORKER_COMMAND,
            env=worker_env,
            stderr=subprocess.PIPE,
        )
        try:
            engine = create_engine(migrated_database_url, poolclass=pool.NullPool)
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    with engine.connect() as connection:
                        status = connection.execute(
                            select(Investigation.status).where(
                                Investigation.id == uuid.UUID(created["id"])
                            )
                        ).scalar_one()
                    if status == InvestigationStatus.COMPLETED:
                        break
                    time.sleep(0.2)
            finally:
                engine.dispose()
        finally:
            worker.send_signal(signal.SIGTERM)
            try:
                _, stderr = worker.communicate(timeout=30)
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()
    assert worker.returncode == 0, stderr.decode()

    second_client, second_engine = start_api()
    try:
        response = second_client.get(f"/investigations/{created['id']}")
    finally:
        app.dependency_overrides.clear()
        second_engine.dispose()

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    # The worker process has no MCP server, so no tool result was observed.
    assert response.json()["result"] == INSUFFICIENT_RESULT
    assert response.json()["diagnosis"]["confidence"] == "insufficient_evidence"
    # The worker's configured inference is recorded; its traces were not exported.
    engine = create_engine(migrated_database_url, poolclass=pool.NullPool)
    try:
        stored = _stored_diagnosis(sessionmaker(bind=engine), created["id"])
    finally:
        engine.dispose()
    assert (stored.configured_inference_provider, stored.configured_inference_model) == (
        "vllm",
        INVESTIGATOR_MODEL,
    )
    assert (stored.trace_id, stored.span_id) == (None, None)


def _stored_diagnosis(
    session_factory: sessionmaker[Session], investigation_id: str
) -> DiagnosisRecord:
    with session_factory() as session:
        stored = session.get(DiagnosisRecord, uuid.UUID(investigation_id))
        assert stored is not None
        return stored


def test_diagnosis_records_the_completing_attempt_and_its_root_span(
    client: TestClient,
    session_factory: sessionmaker[Session],
    span_exporter: InMemorySpanExporter,
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()

    assert process_next_job(session_factory) is True

    [attempt] = _attempt_spans(span_exporter)
    assert attempt.context is not None
    stored = _stored_diagnosis(session_factory, created["id"])
    assert stored.trace_id == format(attempt.context.trace_id, "032x")
    assert stored.span_id == format(attempt.context.span_id, "016x")
    assert stored.workflow_version == WORKFLOW_VERSION
    assert stored.application_version == "0.1.0"
    # The test model was not configured from inference settings, so its configuration is unknown.
    assert stored.configured_inference_provider is None
    assert stored.configured_inference_model is None


def test_recovered_diagnosis_records_the_attempt_that_completed_it(
    client: TestClient,
    session_factory: sessionmaker[Session],
    span_exporter: InMemorySpanExporter,
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    [job] = _jobs_for(session_factory, created["id"])
    diagnosis = insufficient_evidence_diagnosis({}, "No tool was called.")

    def current_owner(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        return InvestigationOutcome("current owner's result", diagnosis)

    def stale_worker(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        _expire_lease(session_factory, job.id)
        assert process_next_job(session_factory, current_owner) is True
        return InvestigationOutcome("stale worker's result", diagnosis)

    assert process_next_job(session_factory, stale_worker) is True

    _first, second = _attempt_spans(span_exporter)
    assert second.attributes is not None and second.attributes["job.attempt"] == 2
    assert second.context is not None
    stored = _stored_diagnosis(session_factory, created["id"])
    assert stored.trace_id == format(second.context.trace_id, "032x")
    assert stored.span_id == format(second.context.span_id, "016x")
    # Handlers other than the workflow report no run metadata of their own.
    assert stored.workflow_version is None


def test_completed_investigation_returns_its_diagnosis_with_supporting_evidence(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    assert created["diagnosis"] is None

    assert process_next_job(session_factory) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert response["status"] == "completed"
    diagnosis = response["diagnosis"]
    assert (diagnosis["confidence"], diagnosis["confidence_label"]) == ("moderate", "Moderate")
    assert diagnosis["root_cause"]["statement"] == ROOT_CAUSE
    [cited] = diagnosis["root_cause"]["evidence_ids"]
    assert diagnosis["verified_facts"][0]["evidence_ids"] == [cited]
    assert diagnosis["hypotheses"][0]["evidence_ids"] == []
    assert diagnosis["escalation"] == {"recommended": False, "reason": None}
    [evidence] = diagnosis["supporting_evidence"]
    assert evidence["id"] == cited
    assert (evidence["source"], evidence["outcome"]) == ("mcp:get_customer", "observed")
    # The tool result itself is not part of the diagnosis response.
    assert "data" not in evidence
    with session_factory() as session:
        stored = session.get(DiagnosisRecord, uuid.UUID(created["id"]))
        assert stored is not None
        assert stored.confidence == "moderate"


def _diagnosis_citing(evidence_id: str) -> Diagnosis:
    return Diagnosis(
        confidence=Confidence.LOW,
        root_cause=Finding(statement="Unsupported.", evidence_ids=[evidence_id]),
        escalation=Escalation(recommended=False),
    )


@pytest.mark.parametrize("reference", ["other_investigation", "fabricated"])
def test_diagnosis_citing_evidence_outside_the_investigation_is_not_stored(
    client: TestClient,
    session_factory: sessionmaker[Session],
    caplog: pytest.LogCaptureFixture,
    reference: str,
) -> None:
    other = client.post("/investigations", json=PAYLOAD).json()
    created = client.post("/investigations", json=PAYLOAD).json()
    assert process_next_job(session_factory) is True
    other_diagnosis = client.get(f"/investigations/{other['id']}").json()["diagnosis"]
    other_evidence_id = other_diagnosis["supporting_evidence"][0]["id"]
    cited = other_evidence_id if reference == "other_investigation" else str(uuid.uuid4())

    def handler(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # Bypasses workflow validation, so only the completion check stands in the way.
        return InvestigationOutcome("Unsupported.", _diagnosis_citing(cited))

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        assert process_next_job(session_factory, handler) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["result"], response["diagnosis"]) == (
        "failed",
        None,
        None,
    )
    [job] = _jobs_for(session_factory, created["id"])
    assert job.status == JobStatus.FAILED
    with session_factory() as session:
        assert session.get(DiagnosisRecord, uuid.UUID(created["id"])) is None
    assert "Diagnosis rejected at completion" in caplog.text
    assert cited not in caplog.text


def test_database_rejects_completed_investigation_without_result(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()

    completed_without_result = (
        update(Investigation)
        .where(Investigation.id == uuid.UUID(created["id"]))
        .values(status=InvestigationStatus.COMPLETED)
    )
    with (
        pytest.raises(IntegrityError, match="ck_investigations_result"),
        session_factory.begin() as session,
    ):
        session.execute(completed_without_result)


# --- Validation outcome ------------------------------------------------------------------------


def _completing(outcome: InvestigationOutcome) -> JobHandler:
    def handler(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        return outcome

    return handler


def _failing(validation_outcome: ValidationOutcome | None) -> JobHandler:
    def handler(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        raise InvestigationFailedError("diagnosis_failed", validation_outcome)

    return handler


def _stored_validation_outcome(
    session_factory: sessionmaker[Session], investigation_id: str
) -> str | None:
    with session_factory() as session:
        investigation = session.get(Investigation, uuid.UUID(investigation_id))
        assert investigation is not None
        return investigation.validation_outcome


INSUFFICIENT = insufficient_evidence_diagnosis({}, "the model found no further evidence")


@pytest.mark.parametrize(
    "validation_outcome",
    [
        ValidationOutcome.ACCEPTED,
        ValidationOutcome.UNAVAILABLE,
        ValidationOutcome.NOT_REQUIRED,
    ],
)
def test_completion_stores_and_returns_the_validation_outcome_apart_from_confidence(
    client: TestClient,
    session_factory: sessionmaker[Session],
    validation_outcome: ValidationOutcome,
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    outcome = InvestigationOutcome(
        INSUFFICIENT_RESULT, INSUFFICIENT, validation_outcome=validation_outcome
    )

    assert process_next_job(session_factory, _completing(outcome)) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["validation_outcome"]) == ("completed", validation_outcome)
    assert response["diagnosis"]["confidence"] == "insufficient_evidence"
    assert "validation_outcome" not in response["diagnosis"]
    assert _stored_validation_outcome(session_factory, created["id"]) == validation_outcome


def test_unsuccessful_validation_fails_the_investigation_with_its_validation_outcome(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()

    assert process_next_job(session_factory, _failing(ValidationOutcome.UNSUCCESSFUL)) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["result"], response["diagnosis"]) == ("failed", None, None)
    assert response["validation_outcome"] == "unsuccessful"
    [job] = _jobs_for(session_factory, created["id"])
    assert job.status == JobStatus.FAILED
    assert _stored_validation_outcome(session_factory, created["id"]) == "unsuccessful"


@pytest.mark.parametrize("finished", ["completed", "failed"])
def test_investigations_finished_without_validation_have_no_validation_outcome(
    client: TestClient, session_factory: sessionmaker[Session], finished: str
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    assert created["validation_outcome"] is None
    handler = (
        _completing(InvestigationOutcome(INSUFFICIENT_RESULT, INSUFFICIENT))
        if finished == "completed"
        else _failing(None)
    )

    assert process_next_job(session_factory, handler) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["validation_outcome"]) == (finished, None)


def test_diagnosis_rejected_at_completion_stores_no_validation_outcome(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    outcome = InvestigationOutcome(
        "Unsupported.",
        _diagnosis_citing(str(uuid.uuid4())),
        validation_outcome=ValidationOutcome.ACCEPTED,
    )

    assert process_next_job(session_factory, _completing(outcome)) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["diagnosis"]) == ("failed", None)
    assert response["validation_outcome"] is None
    with session_factory() as session:
        assert session.get(DiagnosisRecord, uuid.UUID(created["id"])) is None


@pytest.mark.parametrize("finished", ["completed", "failed"])
def test_worker_that_lost_its_lease_stores_no_validation_outcome(
    client: TestClient, session_factory: sessionmaker[Session], finished: str
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    [job] = _jobs_for(session_factory, created["id"])

    def stale_worker(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # Another worker recovers the job but has not finished it.
        _expire_lease(session_factory, job.id)
        with session_factory.begin() as session:
            assert claim_next_job(session) is not None
        if finished == "failed":
            raise InvestigationFailedError("diagnosis_failed", ValidationOutcome.UNSUCCESSFUL)
        return InvestigationOutcome(
            INSUFFICIENT_RESULT, INSUFFICIENT, validation_outcome=ValidationOutcome.ACCEPTED
        )

    assert process_next_job(session_factory, stale_worker) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["validation_outcome"]) == ("running", None)
    [job] = _jobs_for(session_factory, created["id"])
    assert job.status == JobStatus.RUNNING


@pytest.mark.parametrize(
    ("status", "validation_outcome"),
    [
        ("completed", "unsuccessful"),
        ("failed", "accepted"),
        ("failed", "unavailable"),
        ("failed", "not_required"),
        ("running", "accepted"),
        ("pending", "unsuccessful"),
        ("completed", "approved"),
    ],
)
def test_database_rejects_a_validation_outcome_that_does_not_match_the_status(
    client: TestClient, session_factory: sessionmaker[Session], status: str, validation_outcome: str
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()

    mismatched = (
        update(Investigation)
        .where(Investigation.id == uuid.UUID(created["id"]))
        .values(
            status=InvestigationStatus(status),
            result="Done.",
            validation_outcome=validation_outcome,
        )
    )
    with (
        pytest.raises(IntegrityError, match="ck_investigations_validation_outcome"),
        session_factory.begin() as session,
    ):
        session.execute(mismatched)


@pytest.mark.parametrize(
    ("status", "validation_outcome"),
    [
        ("completed", "accepted"),
        ("completed", "unavailable"),
        ("completed", "not_required"),
        ("failed", "unsuccessful"),
        ("completed", None),
        ("failed", None),
    ],
)
def test_database_accepts_a_validation_outcome_that_matches_the_status(
    client: TestClient,
    session_factory: sessionmaker[Session],
    status: str,
    validation_outcome: str | None,
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()

    with session_factory.begin() as session:
        session.execute(
            update(Investigation)
            .where(Investigation.id == uuid.UUID(created["id"]))
            .values(
                status=InvestigationStatus(status),
                result="Done.",
                validation_outcome=validation_outcome,
            )
        )

    assert _stored_validation_outcome(session_factory, created["id"]) == validation_outcome


def test_detail_never_shows_a_diagnosis_beside_an_earlier_loaded_status(
    client: TestClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    load_investigation = investigations_api.InvestigationRead.model_validate
    completed_meanwhile: list[bool] = []

    def complete_meanwhile(investigation: Investigation) -> investigations_api.InvestigationRead:
        # The request has loaded the pending investigation. A worker now commits its completion
        # and diagnosis before the request reads the diagnosis.
        if not completed_meanwhile:
            completed_meanwhile.append(True)
            outcome = InvestigationOutcome(
                INSUFFICIENT_RESULT, INSUFFICIENT, validation_outcome=ValidationOutcome.ACCEPTED
            )
            assert process_next_job(session_factory, _completing(outcome)) is True
        return load_investigation(investigation)

    monkeypatch.setattr(investigations_api.InvestigationRead, "model_validate", complete_meanwhile)

    during = client.get(f"/investigations/{created['id']}").json()

    assert completed_meanwhile == [True]
    assert (during["status"], during["validation_outcome"], during["diagnosis"]) == (
        "pending",
        None,
        None,
    )
    after = client.get(f"/investigations/{created['id']}").json()
    assert (after["status"], after["validation_outcome"]) == ("completed", "accepted")
    assert after["diagnosis"]["confidence"] == "insufficient_evidence"


# --- Semantic validation in the workflow -------------------------------------------------------


def test_workflow_publishes_an_accepted_diagnosis_with_its_validation_outcome(
    client: TestClient, session_factory: sessionmaker[Session], validator: ScriptedValidator
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()

    assert process_next_job(session_factory) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["result"]) == ("completed", GROUNDED_RESULT)
    assert response["validation_outcome"] == "accepted"
    [case] = validator.cases
    with session_factory() as session:
        stored = session.scalars(
            select(EvidenceRecord.id).where(
                EvidenceRecord.investigation_id == uuid.UUID(created["id"])
            )
        ).all()
    assert [record["id"] for record in case.evidence] == [str(item) for item in stored]
    assert case.diagnosis.model_dump(mode="json")["root_cause"]["statement"] == ROOT_CAUSE


@pytest.mark.parametrize("verdict", [Verdict.REVISE_ASSESSMENT, Verdict.INVESTIGATE_FURTHER])
def test_rejected_diagnosis_fails_the_investigation_and_is_never_stored(
    client: TestClient,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    verdict: Verdict,
) -> None:
    rejecting = ScriptedValidator(ValidationVerdict(verdict, "Unsupported cause.", []))
    monkeypatch.setattr(workflow, "_default_validator", lambda: rejecting)
    created = client.post("/investigations", json=PAYLOAD).json()

    assert process_next_job(session_factory) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["result"], response["diagnosis"]) == ("failed", None, None)
    assert response["validation_outcome"] == "unsuccessful"
    with session_factory() as session:
        assert session.get(DiagnosisRecord, uuid.UUID(created["id"])) is None
        evidence = session.scalars(
            select(EvidenceRecord).where(
                EvidenceRecord.investigation_id == uuid.UUID(created["id"])
            )
        ).all()
    # The evidence collected is kept.
    assert [record.source for record in evidence] == ["mcp:get_customer"]


def test_diagnosis_the_validator_could_not_judge_is_published_with_a_disclosure(
    client: TestClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    unavailable = ScriptedValidator(ValidationFailure(FailureKind.UNAVAILABLE, "connection failed"))
    monkeypatch.setattr(workflow, "_default_validator", lambda: unavailable)
    created = client.post("/investigations", json=PAYLOAD).json()

    assert process_next_job(session_factory) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["validation_outcome"]) == ("completed", "unavailable")
    assert response["result"] == NOT_VALIDATED_NOTICE + GROUNDED_RESULT
    assert response["diagnosis"]["root_cause"]["statement"] == ROOT_CAUSE


def test_workflow_submits_the_candidate_to_the_configured_validator(
    client: TestClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()
    # The real validator, configured from the environment, instead of the scripted one.
    monkeypatch.setattr(workflow, "_default_validator", lambda: run_validator)

    with running_mock_inference_server() as inference_server:
        for name, value in isolated_inference_environment(
            inference_server.base_url, INVESTIGATOR_MODEL
        ).items():
            monkeypatch.setenv(name, value)
        assert process_next_job(session_factory) is True

    response = client.get(f"/investigations/{created['id']}").json()
    assert (response["status"], response["validation_outcome"]) == ("completed", "accepted")
    assert response["result"] == GROUNDED_RESULT
    [request] = [
        request
        for request in inference_server.state.requests
        if is_validation_request([ChatMessage(**message) for message in request["messages"]])
    ]
    # Sent with the validator's own response allowance.
    assert request["model"] == INVESTIGATOR_MODEL
    assert request["max_completion_tokens"] == DEFAULT_VALIDATOR_MAX_TOKENS
    assert "max_tokens" not in request
    assert ROOT_CAUSE in request["messages"][-1]["content"]
