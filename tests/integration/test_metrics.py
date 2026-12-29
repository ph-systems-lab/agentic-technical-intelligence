import threading
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from model_fakes import GROUNDED_RESULT
from prometheus_client import CollectorRegistry, generate_latest
from sqlalchemy import Engine, event, text, update
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.investigations import metrics
from agentic_technical_intelligence.investigations.cancellation import Cancellation
from agentic_technical_intelligence.investigations.diagnosis import InvestigationOutcome
from agentic_technical_intelligence.investigations.metrics import (
    WORKER_REGISTRY,
    InvestigationStateCollector,
)
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    Job,
)
from agentic_technical_intelligence.investigations.processing import process_next_job
from agentic_technical_intelligence.investigations.tool_execution import ToolCallRejectedError

from .job_helpers import claim, enqueue_investigations

pytestmark = pytest.mark.integration


def _worker_value(name: str, **labels: str) -> float:
    return WORKER_REGISTRY.get_sample_value(name, labels) or 0.0


def _attempts(outcome: str) -> float:
    return _worker_value("ati_worker_job_attempts_total", outcome=outcome)


def _state(session_factory: sessionmaker[Session]) -> CollectorRegistry:
    registry = CollectorRegistry()
    registry.register(InvestigationStateCollector(session_factory))
    return registry


def _expire_lease(session_factory: sessionmaker[Session], job_id: int) -> None:
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )


def _complete(
    _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
) -> InvestigationOutcome:
    return InvestigationOutcome(GROUNDED_RESULT)


def test_state_snapshot_reports_queue_and_recovery_backlog(
    session_factory: sessionmaker[Session],
) -> None:
    registry = _state(session_factory)
    assert registry.get_sample_value("ati_investigation_state_up") == 1
    assert registry.get_sample_value("ati_jobs", {"status": "queued"}) == 0
    assert registry.get_sample_value("ati_queue_oldest_job_age_seconds") == 0

    enqueue_investigations(session_factory, 3)
    crashed = claim(session_factory)
    assert crashed is not None
    _expire_lease(session_factory, crashed)

    registry = _state(session_factory)
    assert registry.get_sample_value("ati_jobs", {"status": "queued"}) == 2
    assert registry.get_sample_value("ati_jobs", {"status": "running"}) == 1
    assert registry.get_sample_value("ati_jobs", {"status": "completed"}) == 0
    assert registry.get_sample_value("ati_investigations", {"status": "pending"}) == 2
    assert registry.get_sample_value("ati_investigations", {"status": "running"}) == 1
    assert registry.get_sample_value("ati_jobs_lease_expired") == 1
    assert (registry.get_sample_value("ati_queue_oldest_job_age_seconds") or 0) > 0


def test_state_snapshot_is_consistent_when_a_job_is_claimed_during_collection(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    enqueue_investigations(session_factory, 1)
    claimed: list[int | None] = []

    def claim_after_the_jobs_query(
        _connection: object, _cursor: object, statement: str, *_args: object
    ) -> None:
        # Between the collector's queries, another worker claims the job and commits: the job and
        # its investigation both become running.
        if not claimed and "GROUP BY investigations.jobs.status" in statement:
            claimed.append(claim(session_factory))

    event.listen(engine, "after_cursor_execute", claim_after_the_jobs_query)
    try:
        # One scrape: the registry queries the database when collected, not when registered.
        samples = {
            (sample.name, sample.labels.get("status")): sample.value
            for family in _state(session_factory).collect()
            for sample in family.samples
        }
    finally:
        event.remove(engine, "after_cursor_execute", claim_after_the_jobs_query)

    assert claimed and claimed[0] is not None
    # Every gauge shows the state before the claim, not a mix of before and after.
    assert samples[("ati_investigation_state_up", None)] == 1
    assert samples[("ati_jobs", "queued")] == 1
    assert samples[("ati_jobs", "running")] == 0
    assert samples[("ati_investigations", "pending")] == 1
    assert samples[("ati_investigations", "running")] == 0
    assert samples[("ati_queue_oldest_job_age_seconds", None)] > 0
    # The next scrape shows the claim.
    registry = _state(session_factory)
    assert registry.get_sample_value("ati_jobs", {"status": "running"}) == 1
    assert registry.get_sample_value("ati_investigations", {"status": "running"}) == 1


def test_queue_wait_needs_no_query_beyond_the_claim(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    enqueue_investigations(session_factory, 1)
    statements: list[str] = []
    executed_before_handler: list[int] = []

    def record(_connection: object, _cursor: object, statement: str, *_args: object) -> None:
        statements.append(statement)

    def handler(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        executed_before_handler.append(len(statements))
        return InvestigationOutcome(GROUNDED_RESULT)

    event.listen(engine, "after_cursor_execute", record)
    try:
        assert process_next_job(session_factory, handler) is True
    finally:
        event.remove(engine, "after_cursor_execute", record)

    # Before execution and the lease heartbeat start, the only read of the job is the claim's own
    # locking query, which also reads the claim time: no telemetry query can delay or fail them.
    before_execution = statements[: executed_before_handler[0]]
    job_reads = [
        statement
        for statement in before_execution
        if statement.lstrip().startswith("SELECT") and "FROM investigations.jobs" in statement
    ]
    assert len(job_reads) == 1
    assert "now()" in job_reads[0]
    assert "FOR UPDATE" in job_reads[0]
    assert "SKIP LOCKED" in job_reads[0]


def test_queue_wait_measures_time_from_enqueue_to_first_claim_only(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(created_at=text("now() - interval '42 seconds'"))
        )
    total = _worker_value("ati_worker_job_queue_wait_seconds_sum")
    count = _worker_value("ati_worker_job_queue_wait_seconds_count")
    recovered = _worker_value("ati_worker_job_claims_total", kind="recovered")

    def stop_for_shutdown(
        _job_id: int, _investigation_id: uuid.UUID, cancellation: Cancellation
    ) -> InvestigationOutcome:
        cancellation.raise_if_canceled()
        raise AssertionError("The attempt must be canceled.")

    # The first claim's worker shuts down mid-job, so the job is recovered after its lease expires.
    assert process_next_job(session_factory, stop_for_shutdown, shutdown_requested=lambda: True)
    first_claim_wait = _worker_value("ati_worker_job_queue_wait_seconds_sum") - total
    assert _worker_value("ati_worker_job_queue_wait_seconds_count") == count + 1
    assert 42 <= first_claim_wait < 52
    _expire_lease(session_factory, job_id)
    assert process_next_job(session_factory, _complete) is True

    assert _worker_value("ati_worker_job_claims_total", kind="recovered") == recovered + 1
    # A recovery is not time spent in the queue, although the job was enqueued long before.
    assert _worker_value("ati_worker_job_queue_wait_seconds_count") == count + 1
    assert _worker_value("ati_worker_job_queue_wait_seconds_sum") - total == first_claim_wait


def test_completed_and_failed_attempts_are_recorded(
    session_factory: sessionmaker[Session],
) -> None:
    enqueue_investigations(session_factory, 2)
    new_claims = _worker_value("ati_worker_job_claims_total", kind="new")
    waits = _worker_value("ati_worker_job_queue_wait_seconds_count")
    completed, failed = _attempts("completed"), _attempts("failed")

    def reject(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        raise ToolCallRejectedError("denied")

    assert process_next_job(session_factory, _complete) is True
    assert process_next_job(session_factory, reject) is True

    assert _worker_value("ati_worker_job_claims_total", kind="new") == new_claims + 2
    assert _worker_value("ati_worker_job_queue_wait_seconds_count") == waits + 2
    assert _attempts("completed") == completed + 1
    assert _attempts("failed") == failed + 1
    assert _worker_value("ati_worker_active_jobs") == 0
    registry = _state(session_factory)
    assert registry.get_sample_value("ati_investigations", {"status": "completed"}) == 1
    assert registry.get_sample_value("ati_investigations", {"status": "failed"}) == 1


def test_canceled_and_recovered_attempts_are_recorded(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    canceled, recovered = (
        _attempts("canceled"),
        _worker_value("ati_worker_job_claims_total", kind="recovered"),
    )
    waits = _worker_value("ati_worker_job_queue_wait_seconds_count")

    def stop_for_shutdown(
        _job_id: int, _investigation_id: uuid.UUID, cancellation: Cancellation
    ) -> InvestigationOutcome:
        cancellation.raise_if_canceled()
        raise AssertionError("The attempt must be canceled.")

    # The worker shuts down mid-job, leaving the job to recovery after its lease expires.
    assert process_next_job(session_factory, stop_for_shutdown, shutdown_requested=lambda: True)
    assert _attempts("canceled") == canceled + 1
    _expire_lease(session_factory, job_id)
    assert _state(session_factory).get_sample_value("ati_jobs_lease_expired") == 1

    assert process_next_job(session_factory, _complete) is True

    assert _worker_value("ati_worker_job_claims_total", kind="recovered") == recovered + 1
    # The recovered claim does not count as time spent in the queue.
    assert _worker_value("ati_worker_job_queue_wait_seconds_count") == waits + 1
    assert _state(session_factory).get_sample_value("ati_jobs_lease_expired") == 0


def test_unexpected_handler_error_is_recorded_and_leaves_job_recoverable(
    session_factory: sessionmaker[Session],
) -> None:
    enqueue_investigations(session_factory, 1)
    errors = _attempts("error")

    def crash(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        raise RuntimeError("unexpected")

    with pytest.raises(RuntimeError):
        process_next_job(session_factory, crash)

    assert _attempts("error") == errors + 1
    assert _worker_value("ati_worker_active_jobs") == 0
    assert _state(session_factory).get_sample_value("ati_jobs", {"status": "running"}) == 1


def test_unauthorized_job_is_recorded_without_execution(
    session_factory: sessionmaker[Session],
) -> None:
    # Without an initiating engineer, no one is authorized to run the investigation.
    with session_factory.begin() as session:
        investigation = Investigation(customer_reference="CUST-1001", problem_description="Fails.")
        session.add(investigation)
        session.flush()
        session.add(Job(investigation_id=investigation.id))
    unauthorized, executed = (
        _attempts("unauthorized"),
        _worker_value("ati_worker_job_execution_seconds_count", outcome="unauthorized"),
    )

    assert process_next_job(session_factory, _complete) is True

    assert _attempts("unauthorized") == unauthorized + 1
    assert (
        _worker_value("ati_worker_job_execution_seconds_count", outcome="unauthorized") == executed
    )


def test_concurrent_investigations_are_visible_while_running(
    session_factory: sessionmaker[Session],
) -> None:
    enqueue_investigations(session_factory, 2)
    completed = _attempts("completed")
    both_running = threading.Barrier(3, timeout=10)
    release = threading.Event()

    def wait_for_release(
        _job_id: int, _investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        both_running.wait()
        assert release.wait(timeout=10)
        return InvestigationOutcome(GROUNDED_RESULT)

    # Two workers, as threads of this process, so they share its worker metrics.
    workers = [
        threading.Thread(target=process_next_job, args=(session_factory, wait_for_release))
        for _ in range(2)
    ]
    for worker in workers:
        worker.start()
    try:
        both_running.wait()
        registry = _state(session_factory)
        assert _worker_value("ati_worker_active_jobs") == 2
        assert registry.get_sample_value("ati_jobs", {"status": "running"}) == 2
        assert registry.get_sample_value("ati_jobs", {"status": "queued"}) == 0
        assert registry.get_sample_value("ati_investigations", {"status": "running"}) == 2
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=10)

    assert _worker_value("ati_worker_active_jobs") == 0
    assert _attempts("completed") == completed + 2
    assert _state(session_factory).get_sample_value("ati_jobs", {"status": "completed"}) == 2


@pytest.fixture
def api_client(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    monkeypatch.setattr(metrics, "get_session_factory", lambda: session_factory)
    with TestClient(app) as client:
        yield client


def test_api_and_worker_metrics_contain_no_identifiers_or_content(
    session_factory: sessionmaker[Session], api_client: TestClient
) -> None:
    enqueue_investigations(session_factory, 1)
    assert process_next_job(session_factory, _complete) is True
    with session_factory() as session:
        investigation = session.query(Investigation).one()
        identifiers = [
            str(investigation.id),
            str(investigation.customer_id),
            str(investigation.created_by_engineer_id),
            investigation.customer_reference,
            investigation.problem_description,
            GROUNDED_RESULT,
        ]

    api_metrics = api_client.get("/metrics").text
    worker_metrics = generate_latest(WORKER_REGISTRY).decode()

    assert 'ati_investigations{status="completed"} 1.0' in api_metrics
    assert "ati_investigation_state_up 1.0" in api_metrics
    for value in identifiers:
        assert value not in api_metrics
        assert value not in worker_metrics
