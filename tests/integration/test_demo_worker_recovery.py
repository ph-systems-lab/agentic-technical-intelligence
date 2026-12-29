"""PostgreSQL tests of the Worker Recovery demonstration: interruption and lease recovery."""

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from typing import Any

import psycopg
import pytest
from model_fakes import CALL_GET_CUSTOMER, InvestigatingModel, grounded_diagnosis
from model_fakes import is_diagnosis_request as is_diagnosis
from sqlalchemy import Engine, func, select, text, update
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import QueuePool

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.demo import worker_recovery
from agentic_technical_intelligence.demo.config import DemoSettings, get_demo_settings
from agentic_technical_intelligence.demo.models import WorkerInterruption
from agentic_technical_intelligence.demo.worker_recovery import (
    DEMO_INTERRUPTION_WATCH,
    InterruptionRejectedError,
    RecoveryPhase,
    acknowledge_interruption,
    read_recovery_state,
    request_interruption,
    watch_for_interruption,
)
from agentic_technical_intelligence.identity.models import Role
from agentic_technical_intelligence.inference.provider import ChatMessage, InferenceResult
from agentic_technical_intelligence.investigations import processing, workflow
from agentic_technical_intelligence.investigations.diagnosis import Diagnosis
from agentic_technical_intelligence.investigations.job_queue import claim_next_job, complete_job
from agentic_technical_intelligence.investigations.models import (
    DiagnosisRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)
from agentic_technical_intelligence.investigations.processing import process_next_job

from .access_helpers import grant_customer_access, revoke_customer_access, set_roles
from .api_helpers import ApiClient, add_evidence, at, parse_events
from .conftest import FakeMcpTransport
from .job_helpers import claim

pytestmark = pytest.mark.integration

OPERATOR = uuid.UUID("00000000-0000-0000-0000-00000000d0d0")
ENGINEER = uuid.UUID("00000000-0000-0000-0000-00000000e0e0")

# The default lease: long enough that "the lease is still active" holds deterministically
# while the test runs. Expiry is then simulated, as in the other lease tests.
LEASE_SECONDS = 30.0
WAIT_SECONDS = 20.0


def _set_demo_mode(enabled: bool) -> None:
    app.dependency_overrides[get_demo_settings] = lambda: DemoSettings(enabled=enabled)


@pytest.fixture
def api(session_factory: sessionmaker[Session]) -> Iterator[ApiClient]:
    try:
        client = ApiClient(session_factory)
        grant_customer_access(
            session_factory, OPERATOR, roles=(Role.SUPPORT_ENGINEER, Role.DEMO_OPERATOR)
        )
        grant_customer_access(session_factory, ENGINEER)
        grant_customer_access(session_factory, ENGINEER, customer_reference="CUST-2002")
        _set_demo_mode(True)
        yield client
    finally:
        app.dependency_overrides.clear()


class _RecordingTransport(FakeMcpTransport):
    """Records every tool call, by the verified customer the application injected."""

    calls: list[tuple[str, str]] = []

    def call_tool(
        self, name: str, arguments: dict[str, Any], timeout_seconds: float | None = None
    ) -> dict[str, Any]:
        type(self).calls.append((str(arguments["customer_id"]), name))
        return super().call_tool(name, arguments, timeout_seconds)


@pytest.fixture
def tool_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(_RecordingTransport, "calls", calls)
    monkeypatch.setattr(workflow, "McpToolTransport", _RecordingTransport)
    return calls


def _create_investigation(api: ApiClient, engineer_id: uuid.UUID, customer: str) -> uuid.UUID:
    api.act_as(engineer_id)
    response = api.client.post(
        "/investigations",
        json={"customer_reference": customer, "problem_description": "Dashboards are slow."},
    )
    assert response.status_code == 201
    return uuid.UUID(response.json()["id"])


def _interrupt(api: ApiClient, investigation_id: uuid.UUID) -> tuple[int, dict]:
    api.act_as(OPERATOR)
    response = api.client.post(f"/demo/worker-recovery/{investigation_id}/interruption")
    return response.status_code, response.json()


def _recovery(api: ApiClient, investigation_id: uuid.UUID) -> dict:
    api.act_as(OPERATOR)
    response = api.client.get(f"/demo/worker-recovery/{investigation_id}")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def _phase(session_factory: sessionmaker[Session], investigation_id: uuid.UUID) -> RecoveryPhase:
    with session_factory() as session:
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None
        state = read_recovery_state(session, investigation)
        assert state is not None
        return state.phase


def _job(session_factory: sessionmaker[Session], investigation_id: uuid.UUID) -> Job:
    with session_factory() as session:
        return session.scalars(select(Job).where(Job.investigation_id == investigation_id)).one()


def _evidence(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> list[EvidenceRecord]:
    with session_factory() as session:
        return list(
            session.scalars(
                select(EvidenceRecord)
                .where(EvidenceRecord.investigation_id == investigation_id)
                .order_by(EvidenceRecord.created_at, EvidenceRecord.id)
            ).all()
        )


def _customer_id(session_factory: sessionmaker[Session], investigation_id: uuid.UUID) -> uuid.UUID:
    with session_factory() as session:
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None and investigation.customer_id is not None
        return investigation.customer_id


def _expire_lease(session_factory: sessionmaker[Session], investigation_id: uuid.UUID) -> datetime:
    """Simulate time passing until the job's lease has expired, and return the expiry."""
    with session_factory.begin() as session:
        expired_at = session.execute(
            update(Job)
            .where(Job.investigation_id == investigation_id)
            .values(lease_expires_at=func.now() - text("interval '1 second'"))
            .returning(Job.lease_expires_at)
        ).scalar_one()
    assert expired_at is not None
    return expired_at


def _wait_until(condition: Callable[[], bool], description: str) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while not condition():
        assert time.monotonic() < deadline, f"Timed out waiting until {description}."
        time.sleep(0.05)


def _wait_for_lock_waiters(engine: Engine, count: int = 1) -> None:
    """Wait until ``count`` other sessions are blocked on a row lock."""

    def waiting() -> bool:
        with engine.connect() as connection:
            return (
                connection.scalar(
                    text(
                        "SELECT count(*) FROM pg_stat_activity"
                        " WHERE datname = current_database() AND wait_event_type = 'Lock'"
                    )
                )
                >= count
            )

    _wait_until(waiting, "a session waits on the lock")


def _watch_threads() -> list[threading.Thread]:
    return [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("demo-interruption-watch-")
    ]


class _InterruptibleModel:
    """Collects ``get_customer`` evidence, then generates until its request is canceled."""

    def __init__(self) -> None:
        self.generating = threading.Event()
        self.canceled = threading.Event()

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        if is_diagnosis(messages):
            return _result(grounded_diagnosis(messages))
        if '"source": "mcp:get_customer"' not in messages[-1].content:
            return _result(CALL_GET_CUSTOMER)
        self.generating.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.canceled.set()
            raise
        raise AssertionError("unreachable")


def _result(content: str) -> InferenceResult:
    return InferenceResult(content=content, model="test-model", finish_reason="stop")


def _run_worker(
    session_factory: sessionmaker[Session], shutdown_requested: Callable[[], bool] | None = None
) -> bool:
    """Process the next job as a worker with Demo Mode enabled does."""
    return process_next_job(
        session_factory,
        lease_seconds=LEASE_SECONDS,
        shutdown_requested=shutdown_requested,
        interruption_watch=DEMO_INTERRUPTION_WATCH,
    )


def _has_tool_result(session_factory: sessionmaker[Session], investigation_id: uuid.UUID) -> bool:
    return any(
        item.source == "mcp:get_customer" for item in _evidence(session_factory, investigation_id)
    )


def test_interrupted_worker_is_recovered_through_lease_expiry_without_losing_state(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tool_calls: list[tuple[str, str]],
) -> None:
    caplog.set_level(logging.INFO, logger="agentic_technical_intelligence")
    demo_id = _create_investigation(api, OPERATOR, "CUST-1001")
    demo_customer = _customer_id(session_factory, demo_id)
    # Not yet processed by a worker, so there is nothing to interrupt.
    assert _interrupt(api, demo_id) == (409, {"detail": "The investigation is not running."})

    model = _InterruptibleModel()
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: model)
    stop = threading.Event()
    worker = threading.Thread(target=_run_worker, args=(session_factory, stop.is_set), daemon=True)
    worker.start()
    try:
        assert model.generating.wait(timeout=WAIT_SECONDS)
        _wait_until(lambda: _has_tool_result(session_factory, demo_id), "the result is stored")
        before = [item.id for item in _evidence(session_factory, demo_id)]
        interrupted_token = _job(session_factory, demo_id).lease_token

        # The worker is actively generating the next decision when the operator interrupts it.
        status_code, requested = _interrupt(api, demo_id)
        assert status_code == 202
        assert requested["phase"] in {"requested", "interrupted"}
        assert requested["requested_attempt"] == 1

        worker.join(timeout=WAIT_SECONDS)
        assert not worker.is_alive(), "The worker did not stop executing the interrupted job."
    finally:
        # Stops the worker even if an assertion failed, by canceling its job.
        stop.set()
        worker.join(timeout=WAIT_SECONDS)
    assert model.canceled.is_set()
    assert _watch_threads() == []

    interrupted = _recovery(api, demo_id)
    assert interrupted["phase"] == "interrupted"
    assert interrupted["investigation_status"] == "running"
    assert (interrupted["interrupted_attempt"], interrupted["current_attempt"]) == (1, 1)
    assert "reason=interruption requested" in caplog.text
    assert "reason=worker shutdown" not in caplog.text

    # Neither completed nor failed: the job keeps its lease, which nothing renews.
    job = _job(session_factory, demo_id)
    assert (job.status, job.lease_token) == (JobStatus.RUNNING, interrupted_token)
    assert job.lease_expires_at == datetime.fromisoformat(interrupted["lease_expires_at"])
    # Recovery is not shortcut: the job cannot be reclaimed while its lease is active.
    assert claim(session_factory) is None
    # One interruption per investigation, so repeated demonstrations stay bounded.
    assert _interrupt(api, demo_id) == (
        409,
        {"detail": "The investigation was already interrupted."},
    )

    # Meanwhile the worker keeps processing other engineers' work, for another customer.
    other_id = _create_investigation(api, ENGINEER, "CUST-2002")
    other_customer = _customer_id(session_factory, other_id)
    monkeypatch.setattr(workflow, "_default_inference_provider", InvestigatingModel)
    assert _run_worker(session_factory)
    assert _job(session_factory, other_id).status == JobStatus.COMPLETED
    assert _job(session_factory, demo_id).attempts == 1
    assert _recovery(api, demo_id)["phase"] == "interrupted"

    # Once the lease expires, a worker recovers the job as a new attempt.
    expired_at = _expire_lease(session_factory, demo_id)
    assert _run_worker(session_factory)

    recovered_job = _job(session_factory, demo_id)
    assert (recovered_job.status, recovered_job.attempts) == (JobStatus.COMPLETED, 2)
    assert recovered_job.started_at is not None and recovered_job.started_at > expired_at
    recovered = _recovery(api, demo_id)
    assert recovered["phase"] == "recovered"
    assert recovered["investigation_status"] == "completed"
    assert (recovered["interrupted_attempt"], recovered["current_attempt"]) == (1, 2)
    assert "Job recovered after lease expiry" in caplog.text

    # The recovered attempt resumed from the checkpoint: the evidence stored before the
    # interruption is exactly the evidence afterwards, and the tool was not called again.
    after = _evidence(session_factory, demo_id)
    assert [item.id for item in after] == before
    assert tool_calls.count((str(demo_customer), "get_customer")) == 1
    assert tool_calls.count((str(other_customer), "get_customer")) == 1
    assert len(tool_calls) == 2
    with session_factory() as session:
        diagnosis = session.get(DiagnosisRecord, demo_id)
        assert diagnosis is not None
        cited = Diagnosis.model_validate(diagnosis.content).evidence_ids()
    collected = [item.id for item in after if item.source == "mcp:get_customer"]
    assert cited == [str(item) for item in collected]
    # Each investigation's evidence belongs to its own customer.
    assert {item.customer_id for item in after} == {demo_customer}
    other_evidence = _evidence(session_factory, other_id)
    assert other_evidence
    assert {item.customer_id for item in other_evidence} == {other_customer}
    assert _job(session_factory, other_id).attempts == 1

    # The investigation's ordinary event stream shows the continued investigation.
    api.act_as(OPERATOR)
    events = parse_events(api.client.get(f"/investigations/{demo_id}/events").text)
    assert [event.id for event in events if event.event == "evidence"] == [
        str(item) for item in before
    ]
    assert events[-1].event == "end"
    assert events[-1].data["status"] == "completed"


# A short real lease, for the test that waits for it to expire on its own.
NATURAL_LEASE_SECONDS = 2.0


def _heartbeat_threads() -> list[threading.Thread]:
    return [
        thread for thread in threading.enumerate() if thread.name.startswith("lease-heartbeat-")
    ]


def test_interrupted_lease_expires_naturally_and_is_then_reclaimed(
    api: ApiClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    demo_id = _create_investigation(api, OPERATOR, "CUST-1001")
    model = _InterruptibleModel()
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: model)
    stop = threading.Event()

    def run_worker() -> None:
        process_next_job(
            session_factory,
            lease_seconds=NATURAL_LEASE_SECONDS,
            shutdown_requested=stop.is_set,
            interruption_watch=DEMO_INTERRUPTION_WATCH,
        )

    worker = threading.Thread(target=run_worker, daemon=True)
    worker.start()
    try:
        assert model.generating.wait(timeout=WAIT_SECONDS)
        _wait_until(lambda: _has_tool_result(session_factory, demo_id), "the result is stored")
        assert _interrupt(api, demo_id)[0] == 202
        worker.join(timeout=WAIT_SECONDS)
        assert not worker.is_alive(), "The worker did not stop executing the interrupted job."
    finally:
        stop.set()
        worker.join(timeout=WAIT_SECONDS)
    assert _heartbeat_threads() == []
    stopped_job = _job(session_factory, demo_id)
    expires_at = stopped_job.lease_expires_at
    assert expires_at is not None

    # Nothing renews the lease, and the job becomes claimable exactly when it expires: each
    # check claims and reads the time in one transaction, then rolls the claim back.
    deadline = time.monotonic() + NATURAL_LEASE_SECONDS + WAIT_SECONDS
    checks_before_expiry = 0
    while True:
        assert time.monotonic() < deadline, "The interrupted lease did not expire."
        with session_factory() as session:
            now = session.scalar(select(func.now()))
            current = session.scalars(select(Job).where(Job.id == stopped_job.id)).one()
            assert (current.lease_token, current.lease_expires_at) == (
                stopped_job.lease_token,
                expires_at,
            )
            claimed = claim_next_job(session, NATURAL_LEASE_SECONDS)
            assert now is not None
            assert (claimed is not None) == (now > expires_at)
            session.rollback()
        if claimed is not None:
            break
        checks_before_expiry += 1
        time.sleep(0.1)
    assert checks_before_expiry > 0

    # A worker then recovers the job through the ordinary claim, without any lease change.
    monkeypatch.setattr(workflow, "_default_inference_provider", InvestigatingModel)
    assert process_next_job(
        session_factory,
        lease_seconds=NATURAL_LEASE_SECONDS,
        interruption_watch=DEMO_INTERRUPTION_WATCH,
    )
    job = _job(session_factory, demo_id)
    assert (job.status, job.attempts) == (JobStatus.COMPLETED, 2)
    assert job.started_at is not None and job.started_at > expires_at
    assert _phase(session_factory, demo_id) is RecoveryPhase.RECOVERED


class _SlowInvestigatingModel(InvestigatingModel):
    """Investigates like ``InvestigatingModel``, slowly enough for heartbeats and checks to run."""

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        await asyncio.sleep(0.5)
        return await super().generate(messages)


def _checkpoint_count(session_factory: sessionmaker[Session], investigation_id: uuid.UUID) -> int:
    with session_factory() as session:
        return session.scalar(
            text("SELECT count(*) FROM investigations.checkpoints WHERE thread_id = :thread_id"),
            {"thread_id": str(investigation_id)},
        )


def test_stalled_checks_across_consecutive_jobs_leave_leases_and_checkpoints_unaffected(
    api: ApiClient,
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    stalled_jobs: list[int] = []

    def stalled_acknowledgment(
        _session: Session, job_id: int, _lease_token: uuid.UUID, executing: Callable[[], bool]
    ) -> bool:
        # The check holds its pooled connection, mid-transaction, as one stalled on I/O would.
        stalled_jobs.append(job_id)
        release.wait(timeout=WAIT_SECONDS)
        return False

    renewals: list[tuple[int, bool]] = []
    real_renewal = processing._renew_lease_with_timeouts

    def recorded_renewal(
        factory: sessionmaker[Session], job_id: int, lease_token: uuid.UUID, lease_seconds: float
    ) -> bool:
        renewed = real_renewal(factory, job_id, lease_token, lease_seconds)
        renewals.append((job_id, renewed))
        return renewed

    monkeypatch.setattr(worker_recovery, "acknowledge_interruption", stalled_acknowledgment)
    monkeypatch.setattr(worker_recovery, "INTERRUPTION_CHECK_SECONDS", 0.05)
    monkeypatch.setattr(processing, "_renew_lease_with_timeouts", recorded_renewal)
    monkeypatch.setattr(workflow, "_default_inference_provider", _SlowInvestigatingModel)
    investigation_ids = [_create_investigation(api, ENGINEER, "CUST-2002") for _ in range(3)]
    connection_pool = engine.pool
    assert isinstance(connection_pool, QueuePool)
    connections_in_use: list[int] = []

    try:
        for _ in investigation_ids:
            assert process_next_job(
                session_factory,
                lease_seconds=NATURAL_LEASE_SECONDS,
                interruption_watch=DEMO_INTERRUPTION_WATCH,
            )
            connections_in_use.append(connection_pool.checkedout())
    finally:
        release.set()

    jobs = [_job(session_factory, investigation_id) for investigation_id in investigation_ids]
    # Only the first job's check ran and stalled; it holds the only connection still in use.
    assert stalled_jobs == [jobs[0].id]
    assert connections_in_use == [1, 1, 1]
    for job, investigation_id in zip(jobs, investigation_ids, strict=True):
        assert (job.status, job.attempts) == (JobStatus.COMPLETED, 1)
        # Each job renewed its lease and wrote its checkpoints while the check stalled.
        assert (job.id, True) in renewals
        assert _checkpoint_count(session_factory, investigation_id) > 0
    assert all(renewed for _, renewed in renewals)
    for thread in _watch_threads():
        thread.join(timeout=WAIT_SECONDS)
    assert _watch_threads() == []


def _running_with_evidence(
    api: ApiClient, session_factory: sessionmaker[Session], engineer_id: uuid.UUID = OPERATOR
) -> uuid.UUID:
    """Create an investigation whose job a worker holds, with stored evidence."""
    investigation_id = _create_investigation(api, engineer_id, "CUST-1001")
    assert claim(session_factory) is not None
    add_evidence(
        session_factory, investigation_id, _customer_id(session_factory, investigation_id), at(0)
    )
    return investigation_id


def _owner(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> tuple[int, uuid.UUID]:
    """Return the job's ID and the lease token of its current owner."""
    job = _job(session_factory, investigation_id)
    assert job.lease_token is not None
    return job.id, job.lease_token


def _acknowledge(session_factory: sessionmaker[Session], job_id: int, token: uuid.UUID) -> bool:
    with session_factory.begin() as session:
        return acknowledge_interruption(session, job_id, token)


def test_only_demo_operators_may_interrupt_while_demo_mode_is_enabled(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _running_with_evidence(api, session_factory)
    paths = [
        ("post", f"/demo/worker-recovery/{investigation_id}/interruption"),
        ("get", f"/demo/worker-recovery/{investigation_id}"),
    ]

    api.act_as(ENGINEER)
    for method, path in paths:
        assert getattr(api.client, method)(path).status_code == 403
    _set_demo_mode(False)
    api.act_as(OPERATOR)
    for method, path in paths:
        assert getattr(api.client, method)(path).status_code == 404
    _set_demo_mode(True)
    set_roles(session_factory, OPERATOR, [Role.SUPPORT_ENGINEER])
    for method, path in paths:
        assert getattr(api.client, method)(path).status_code == 403

    with session_factory() as session:
        assert session.scalars(select(WorkerInterruption)).all() == []


def test_operator_cannot_interrupt_other_engineers_or_inaccessible_investigations(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    others = _running_with_evidence(api, session_factory, engineer_id=ENGINEER)
    own = _running_with_evidence(api, session_factory)
    revoke_customer_access(session_factory, OPERATOR, _customer_id(session_factory, own))

    for investigation_id in (others, own, uuid.uuid4()):
        assert _interrupt(api, investigation_id) == (404, {"detail": "Investigation not found."})
        assert api.client.get(f"/demo/worker-recovery/{investigation_id}").status_code == 404
    with session_factory() as session:
        assert session.scalars(select(WorkerInterruption)).all() == []


def test_interruption_requires_an_active_worker_with_stored_evidence(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _create_investigation(api, OPERATOR, "CUST-1001")
    assert claim(session_factory) is not None
    assert _interrupt(api, investigation_id) == (
        409,
        {"detail": "The investigation has not stored evidence yet."},
    )

    add_evidence(
        session_factory, investigation_id, _customer_id(session_factory, investigation_id), at(0)
    )
    _expire_lease(session_factory, investigation_id)
    # A crashed worker's expired lease: no worker is executing the job to interrupt.
    assert _interrupt(api, investigation_id) == (
        409,
        {"detail": "No worker is executing the investigation."},
    )
    assert api.client.get(f"/demo/worker-recovery/{investigation_id}").status_code == 404


def test_concurrent_interruption_requests_store_exactly_one(
    api: ApiClient, engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _running_with_evidence(api, session_factory)
    results: list[str] = []

    def second_request() -> None:
        with session_factory() as session:
            investigation = session.get(Investigation, investigation_id)
            assert investigation is not None
            try:
                request_interruption(session, investigation, OPERATOR)
                session.commit()
                results.append("stored")
            except InterruptionRejectedError as exc:
                results.append(exc.reason)

    with session_factory() as first:
        investigation = first.get(Investigation, investigation_id)
        assert investigation is not None
        request_interruption(first, investigation, OPERATOR)
        second = threading.Thread(target=second_request, daemon=True)
        second.start()
        try:
            # The second request waits for the first one's uncommitted row.
            _wait_for_lock_waiters(engine)
            first.commit()
        finally:
            second.join(timeout=WAIT_SECONDS)

    assert results == ["The investigation was already interrupted."]
    with session_factory() as session:
        assert len(session.scalars(select(WorkerInterruption)).all()) == 1


def test_acknowledgment_holds_the_job_row_so_the_job_cannot_be_reclaimed_meanwhile(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _running_with_evidence(api, session_factory)
    job_id, token = _owner(session_factory, investigation_id)
    assert _interrupt(api, investigation_id)[0] == 202
    # Expired but not reclaimed: like a checkpoint write, the owner may still record it.
    _expire_lease(session_factory, investigation_id)

    with session_factory.begin() as acknowledging:
        assert acknowledge_interruption(acknowledging, job_id, token)
        # Claiming skips the share-locked job rather than reclaiming it mid-acknowledgment.
        assert claim(session_factory) is None

    assert _phase(session_factory, investigation_id) is RecoveryPhase.INTERRUPTED
    assert claim(session_factory) == job_id
    assert _phase(session_factory, investigation_id) is RecoveryPhase.RECLAIMED


def test_acknowledgment_waiting_on_a_reclaim_records_nothing_for_any_attempt(
    api: ApiClient, engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _running_with_evidence(api, session_factory)
    job_id, stale = _owner(session_factory, investigation_id)
    assert _interrupt(api, investigation_id)[0] == 202
    _expire_lease(session_factory, investigation_id)
    results: list[bool] = []

    with session_factory.begin() as reclaiming:
        reclaimed = claim_next_job(reclaiming)
        assert reclaimed is not None and reclaimed.lease_token is not None
        current = reclaimed.lease_token
        acknowledging = threading.Thread(
            target=lambda: results.append(_acknowledge(session_factory, job_id, stale)),
            daemon=True,
        )
        acknowledging.start()
        # The stale owner's acknowledgment waits for the reclaim to commit.
        _wait_for_lock_waiters(engine)
    acknowledging.join(timeout=WAIT_SECONDS)

    # The stale owner no longer holds the lease, and the request applies to attempt 1 only,
    # so the new owner's attempt 2 is not interrupted either.
    assert results == [False]
    assert not _acknowledge(session_factory, job_id, current)
    assert _phase(session_factory, investigation_id) is RecoveryPhase.NOT_INTERRUPTED


def test_acknowledgment_is_idempotent_even_when_the_commit_response_is_lost(
    api: ApiClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    investigation_id = _running_with_evidence(api, session_factory)
    job_id, token = _owner(session_factory, investigation_id)
    assert _interrupt(api, investigation_id)[0] == 202
    real_check = worker_recovery._check
    results: list[bool] = []

    def check_losing_first_response(
        factory: sessionmaker[Session], job: int, lease_token: uuid.UUID, stopped: threading.Event
    ) -> bool:
        results.append(real_check(factory, job, lease_token, stopped))
        if len(results) == 1:
            # The transaction committed, but the worker never learns it did.
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        return results[-1]

    monkeypatch.setattr(worker_recovery, "_check", check_losing_first_response)
    monkeypatch.setattr(worker_recovery, "INTERRUPTION_CHECK_SECONDS", 0.05)

    with watch_for_interruption(session_factory, job_id, token) as interrupted:
        _wait_until(interrupted, "the watch sees the recorded interruption")

    assert results == [True, True]
    with session_factory() as session:
        first = session.get(WorkerInterruption, investigation_id)
        assert first is not None and first.interrupted_attempt == 1
    # Acknowledging the same attempt again changes nothing.
    assert _acknowledge(session_factory, job_id, token)
    with session_factory() as session:
        again = session.get(WorkerInterruption, investigation_id)
        assert again is not None
        assert (again.interrupted_at, again.interrupted_attempt) == (first.interrupted_at, 1)


def test_no_interruption_is_recorded_once_the_attempt_has_ended(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _running_with_evidence(api, session_factory)
    job_id, token = _owner(session_factory, investigation_id)
    assert _interrupt(api, investigation_id)[0] == 202

    # A check still running after its watch stopped records nothing.
    with session_factory.begin() as session:
        assert not acknowledge_interruption(session, job_id, token, executing=lambda: False)
    assert _phase(session_factory, investigation_id) is RecoveryPhase.REQUESTED

    # Nor does a check after the job finished.
    with session_factory.begin() as session:
        complete_job(session, job_id, token)
    assert not _acknowledge(session_factory, job_id, token)
    assert _phase(session_factory, investigation_id) is RecoveryPhase.NOT_INTERRUPTED


def test_recovery_is_reported_only_when_a_later_attempt_finishes_the_investigation(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _running_with_evidence(api, session_factory)
    job_id, token = _owner(session_factory, investigation_id)
    assert _interrupt(api, investigation_id)[0] == 202
    assert _acknowledge(session_factory, job_id, token)
    assert _phase(session_factory, investigation_id) is RecoveryPhase.INTERRUPTED

    # The recovering attempt is canceled by a worker shutdown: claimed, but not recovered.
    _expire_lease(session_factory, investigation_id)
    assert _run_worker(session_factory, shutdown_requested=lambda: True)
    assert _job(session_factory, investigation_id).attempts == 2
    assert _phase(session_factory, investigation_id) is RecoveryPhase.RECLAIMED

    # The next attempt finds the operator's customer access revoked and fails the investigation.
    revoke_customer_access(
        session_factory, OPERATOR, _customer_id(session_factory, investigation_id)
    )
    _expire_lease(session_factory, investigation_id)
    assert _run_worker(session_factory)
    job = _job(session_factory, investigation_id)
    assert (job.status, job.attempts) == (JobStatus.FAILED, 3)
    assert _phase(session_factory, investigation_id) is RecoveryPhase.RECOVERY_FAILED


def test_worker_without_demo_mode_ignores_interruption_requests(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _create_investigation(api, OPERATOR, "CUST-1001")
    job = _job(session_factory, investigation_id)
    # A request for the attempt about to run, as an API with Demo Mode enabled would store.
    with session_factory.begin() as session:
        session.add(
            WorkerInterruption(
                investigation_id=investigation_id,
                job_id=job.id,
                requested_by_engineer_id=OPERATOR,
                requested_attempt=1,
            )
        )

    # Worker processes started without Demo Mode watch for no interruption.
    assert process_next_job(session_factory, lease_seconds=LEASE_SECONDS) is True

    recovery = _recovery(api, investigation_id)
    assert (recovery["phase"], recovery["investigation_status"]) == (
        "not_interrupted",
        InvestigationStatus.COMPLETED.value,
    )
