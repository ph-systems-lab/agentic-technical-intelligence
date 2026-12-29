"""Helpers shared by the job queue and lease integration tests."""

import time
import uuid

from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.investigations.job_queue import claim_next_job, enqueue_job
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
)

from .access_helpers import authorized_investigation_fields


def enqueue_investigations(session_factory: sessionmaker[Session], count: int) -> list[int]:
    """Create ``count`` pending investigations with queued jobs, in separate transactions."""
    job_ids = []
    authorization = authorized_investigation_fields(session_factory)
    for _ in range(count):
        with session_factory.begin() as session:
            investigation = Investigation(
                **authorization, customer_reference="CUST-1001", problem_description="Imports fail."
            )
            session.add(investigation)
            session.flush()
            job_ids.append(enqueue_job(session, investigation.id).id)
    return job_ids


def add_investigation_with_jobs(
    session_factory: sessionmaker[Session], job_count: int
) -> tuple[uuid.UUID, list[int]]:
    """Create one pending investigation with ``job_count`` queued jobs."""
    authorization = authorized_investigation_fields(session_factory)
    with session_factory.begin() as session:
        investigation = Investigation(
            **authorization, customer_reference="CUST-1001", problem_description="Fails."
        )
        session.add(investigation)
        session.flush()
        job_ids = [enqueue_job(session, investigation.id).id for _ in range(job_count)]
    return investigation.id, job_ids


def get_job(session_factory: sessionmaker[Session], job_id: int) -> Job:
    with session_factory() as session:
        job = session.get(Job, job_id)
        assert job is not None
        return job


def investigation_status(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> InvestigationStatus:
    with session_factory() as session:
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None
        return investigation.status


def claim(session_factory: sessionmaker[Session]) -> int | None:
    with session_factory.begin() as session:
        job = claim_next_job(session)
        return None if job is None else job.id


def reclaim(session_factory: sessionmaker[Session], timeout_seconds: float = 5) -> Job:
    """Claim a job the way a polling worker does, retrying while its row is locked.

    A concurrent fenced checkpoint write briefly share-locks the job row, and
    claiming skips locked rows. LangGraph does not wait for a step's task writes
    to be saved before starting the next step, even with ``durability="sync"``,
    so such a write can still be in progress inside a workflow node.
    """
    deadline = time.monotonic() + timeout_seconds
    while True:
        with session_factory.begin() as session:
            job = claim_next_job(session)
            if job is not None:
                assert job.lease_token is not None
                return job
        assert time.monotonic() < deadline, "The job could not be claimed in time."
        time.sleep(0.05)
