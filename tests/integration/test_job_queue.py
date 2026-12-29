import threading
import uuid

import pytest
from sqlalchemy import URL, create_engine, pool, update
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.investigations.job_queue import (
    JobLeaseLostError,
    claim_next_job,
    complete_job,
    enqueue_job,
)
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)
from agentic_technical_intelligence.investigations.processing import process_next_job

from .job_helpers import (
    add_investigation_with_jobs,
    claim,
    enqueue_investigations,
    get_job,
    investigation_status,
)

pytestmark = pytest.mark.integration


def test_enqueued_job_persists_across_restart(migrated_database_url: URL) -> None:
    first_engine = create_engine(migrated_database_url, poolclass=pool.NullPool)
    try:
        [job_id] = enqueue_investigations(sessionmaker(bind=first_engine), 1)
    finally:
        first_engine.dispose()

    second_engine = create_engine(migrated_database_url, poolclass=pool.NullPool)
    try:
        job = get_job(sessionmaker(bind=second_engine), job_id)
    finally:
        second_engine.dispose()

    assert job.status == JobStatus.QUEUED
    assert job.started_at is None
    assert job.completed_at is None


def test_claim_returns_none_when_queue_is_empty(session_factory: sessionmaker[Session]) -> None:
    assert claim(session_factory) is None


def test_claim_marks_job_and_investigation_running(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id
    assert investigation_status(session_factory, investigation_id) == InvestigationStatus.PENDING

    assert claim(session_factory) == job_id

    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.RUNNING
    assert job.started_at is not None
    assert investigation_status(session_factory, investigation_id) == InvestigationStatus.RUNNING


def test_rolled_back_claim_leaves_job_and_investigation_unchanged(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    investigation_id = get_job(session_factory, job_id).investigation_id

    with session_factory() as session:
        claimed = claim_next_job(session)
        assert claimed is not None
        session.rollback()

    assert get_job(session_factory, job_id).status == JobStatus.QUEUED
    assert investigation_status(session_factory, investigation_id) == InvestigationStatus.PENDING


def test_jobs_are_claimed_in_fifo_order(session_factory: sessionmaker[Session]) -> None:
    job_ids = enqueue_investigations(session_factory, 3)
    # Rewriting the oldest row moves it to the end of the table, so only ORDER BY returns it first.
    with session_factory.begin() as session:
        session.execute(update(Job).where(Job.id == job_ids[0]).values(status=JobStatus.QUEUED))

    claimed = [claim(session_factory) for _ in job_ids]

    assert claimed == job_ids
    assert claim(session_factory) is None


def test_jobs_enqueued_in_one_transaction_are_claimed_in_fifo_order(
    session_factory: sessionmaker[Session],
) -> None:
    # Rows created in one transaction share now(), so ordering must not rely on timestamps.
    with session_factory.begin() as session:
        investigations = [
            Investigation(customer_reference=f"CUST-{index}", problem_description="Fails.")
            for index in range(3)
        ]
        session.add_all(investigations)
        session.flush()
        job_ids = [enqueue_job(session, investigation.id).id for investigation in investigations]

    assert [claim(session_factory) for _ in job_ids] == job_ids


def test_claim_skips_job_whose_investigation_is_already_running(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id, (first_job_id, second_job_id) = add_investigation_with_jobs(
        session_factory, 2
    )
    [other_job_id] = enqueue_investigations(session_factory, 1)
    assert claim(session_factory) == first_job_id
    running_since = get_job(session_factory, first_job_id).started_at

    # The older second job is not eligible, so the next claim takes the other investigation's job.
    assert claim(session_factory) == other_job_id
    assert claim(session_factory) is None

    second_job = get_job(session_factory, second_job_id)
    assert second_job.status == JobStatus.QUEUED
    assert second_job.started_at is None
    assert investigation_status(session_factory, investigation_id) == InvestigationStatus.RUNNING
    assert get_job(session_factory, first_job_id).started_at == running_since


def test_claim_skips_jobs_of_investigation_being_claimed_by_another_worker(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id, (first_job_id, second_job_id) = add_investigation_with_jobs(
        session_factory, 2
    )
    [other_job_id] = enqueue_investigations(session_factory, 1)

    with session_factory.begin() as first_worker:
        first_claim = claim_next_job(first_worker)
        assert first_claim is not None
        assert first_claim.id == first_job_id

        # The first worker has not committed, so its investigation is still locked and pending.
        assert claim(session_factory) == other_job_id
        assert claim(session_factory) is None

    # After the first worker commits, the investigation is running and its other job ineligible.
    assert claim(session_factory) is None
    assert get_job(session_factory, second_job_id).status == JobStatus.QUEUED
    assert investigation_status(session_factory, investigation_id) == InvestigationStatus.RUNNING


def test_claim_skips_job_locked_by_another_worker(session_factory: sessionmaker[Session]) -> None:
    first_job_id, second_job_id = enqueue_investigations(session_factory, 2)

    with session_factory.begin() as first_worker:
        first_claim = claim_next_job(first_worker)
        assert first_claim is not None
        assert first_claim.id == first_job_id

        # The first worker has not committed, so its job is still locked.
        assert claim(session_factory) == second_job_id
        assert claim(session_factory) is None

    assert get_job(session_factory, first_job_id).status == JobStatus.RUNNING


def test_concurrent_workers_never_claim_the_same_job(
    session_factory: sessionmaker[Session],
) -> None:
    job_ids = enqueue_investigations(session_factory, 50)
    worker_count = 8
    claimed_by_worker: list[list[int]] = [[] for _ in range(worker_count)]
    errors: list[BaseException] = []
    start = threading.Barrier(worker_count)

    def claim_until_empty(claimed: list[int]) -> None:
        try:
            start.wait(timeout=10)
            while (job_id := claim(session_factory)) is not None:
                claimed.append(job_id)
        except BaseException as exc:  # Surface failures from worker threads.
            errors.append(exc)

    workers = [
        threading.Thread(target=claim_until_empty, args=(claimed,), daemon=True)
        for claimed in claimed_by_worker
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)

    assert not errors
    assert not any(worker.is_alive() for worker in workers)
    all_claimed = [job_id for claimed in claimed_by_worker for job_id in claimed]
    assert sorted(all_claimed) == job_ids


def test_concurrent_workers_claim_each_investigation_at_most_once(
    session_factory: sessionmaker[Session],
) -> None:
    investigations = [add_investigation_with_jobs(session_factory, 3) for _ in range(10)]
    worker_count = 8
    claimed_by_worker: list[list[int]] = [[] for _ in range(worker_count)]
    errors: list[BaseException] = []
    start = threading.Barrier(worker_count)

    def claim_until_empty(claimed: list[int]) -> None:
        try:
            start.wait(timeout=10)
            while (job_id := claim(session_factory)) is not None:
                claimed.append(job_id)
        except BaseException as exc:  # Surface failures from worker threads.
            errors.append(exc)

    workers = [
        threading.Thread(target=claim_until_empty, args=(claimed,), daemon=True)
        for claimed in claimed_by_worker
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)

    assert not errors
    assert not any(worker.is_alive() for worker in workers)
    claimed_investigations = [
        get_job(session_factory, job_id).investigation_id
        for claimed in claimed_by_worker
        for job_id in claimed
    ]
    assert sorted(claimed_investigations) == sorted(inv_id for inv_id, _ in investigations)


def test_complete_job_marks_running_job_completed(session_factory: sessionmaker[Session]) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)
    claim(session_factory)
    lease_token = get_job(session_factory, job_id).lease_token
    assert lease_token is not None

    with session_factory.begin() as session:
        complete_job(session, job_id, lease_token)

    job = get_job(session_factory, job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.lease_token is None
    assert job.lease_expires_at is None
    assert job.completed_at is not None
    assert job.started_at is not None
    assert job.completed_at >= job.started_at


def test_complete_job_rejects_job_that_is_not_running(
    session_factory: sessionmaker[Session],
) -> None:
    [job_id] = enqueue_investigations(session_factory, 1)

    with pytest.raises(JobLeaseLostError), session_factory.begin() as session:
        complete_job(session, job_id, uuid.uuid4())
    with pytest.raises(JobLeaseLostError), session_factory.begin() as session:
        complete_job(session, job_id + 1000, uuid.uuid4())

    assert get_job(session_factory, job_id).status == JobStatus.QUEUED


def test_process_next_job_claims_executes_and_completes(
    session_factory: sessionmaker[Session],
) -> None:
    first_job_id, second_job_id = enqueue_investigations(session_factory, 2)

    assert process_next_job(session_factory) is True
    assert process_next_job(session_factory) is True
    assert process_next_job(session_factory) is False

    assert get_job(session_factory, first_job_id).status == JobStatus.COMPLETED
    assert get_job(session_factory, second_job_id).status == JobStatus.COMPLETED
