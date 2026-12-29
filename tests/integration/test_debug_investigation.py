import debug_investigation
import pytest
from debug_investigation import (
    DEBUG_CUSTOMER_REFERENCE,
    DEBUG_ENGINEER_ID,
    delete_debug_data,
    queue_debug_investigation,
)
from local_database import LocalDatabaseRefusedError, enforce_local_database
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.identity.models import Engineer
from agentic_technical_intelligence.investigations.models import (
    ActivityRecord,
    DiagnosisRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)
from agentic_technical_intelligence.investigations.processing import process_next_job

from .job_helpers import enqueue_investigations

pytestmark = pytest.mark.integration


def _count(session_factory: sessionmaker[Session], model: type) -> int:
    with session_factory() as session:
        return session.execute(select(func.count()).select_from(model)).scalar_one()


def test_debug_investigation_is_executed_like_any_other(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id, job_id = queue_debug_investigation(session_factory, "Imports fail.")

    # Executed with the default workflow, authorization check, and lease handling.
    assert process_next_job(session_factory)

    with session_factory() as session:
        investigation = session.get(Investigation, investigation_id)
        job = session.get(Job, job_id)
        assert investigation is not None and job is not None
        assert investigation.status == InvestigationStatus.COMPLETED
        assert investigation.created_by_engineer_id == DEBUG_ENGINEER_ID
        assert investigation.customer_reference == DEBUG_CUSTOMER_REFERENCE
        assert job.status == JobStatus.COMPLETED


def test_debug_investigations_reuse_the_debug_engineer_and_customer(
    session_factory: sessionmaker[Session],
) -> None:
    queue_debug_investigation(session_factory)
    queue_debug_investigation(session_factory)

    assert _count(session_factory, Engineer) == 1
    assert _count(session_factory, Customer) == 1
    assert _count(session_factory, Job) == 2


def test_cleanup_deletes_only_debug_data(session_factory: sessionmaker[Session]) -> None:
    [other_job_id] = enqueue_investigations(session_factory, 1)
    debug_investigation_id, _ = queue_debug_investigation(session_factory)
    assert process_next_job(session_factory)  # The other investigation, queued first.
    assert process_next_job(session_factory)  # The debug investigation, which checkpoints.

    assert delete_debug_data(session_factory) == 1

    with session_factory() as session:
        assert session.get(Investigation, debug_investigation_id) is None
        assert session.get(Engineer, DEBUG_ENGINEER_ID) is None
        assert (
            session.scalars(
                select(Customer).where(Customer.reference == DEBUG_CUSTOMER_REFERENCE)
            ).all()
            == []
        )
        other_job = session.get(Job, other_job_id)
        assert other_job is not None
        evidence = select(func.count()).select_from(EvidenceRecord)
        assert (
            session.scalar(
                evidence.where(EvidenceRecord.investigation_id == debug_investigation_id)
            )
            == 0
        )
        assert session.get(DiagnosisRecord, debug_investigation_id) is None
        # The other investigation's evidence and diagnosis are kept.
        assert session.get(DiagnosisRecord, other_job.investigation_id) is not None
        assert (
            session.scalar(
                evidence.where(EvidenceRecord.investigation_id == other_job.investigation_id)
            )
            == 1
        )
        activity = select(func.count()).select_from(ActivityRecord)
        assert (
            session.scalar(
                activity.where(ActivityRecord.investigation_id == debug_investigation_id)
            )
            == 0
        )
        # The other investigation's activity, its diagnosis and review, is kept.
        assert (
            session.scalar(
                activity.where(ActivityRecord.investigation_id == other_job.investigation_id)
            )
            == 2
        )
        checkpoints = text(
            "SELECT count(*) FROM investigations.checkpoints WHERE thread_id = :thread_id"
        )
        remaining = session.execute(checkpoints, {"thread_id": str(debug_investigation_id)})
        assert remaining.scalar_one() == 0
    assert delete_debug_data(session_factory) == 0


def test_a_local_database_is_accepted(
    engine: Engine, session_factory: sessionmaker[Session]
) -> None:
    enforce_local_database(engine)

    queue_debug_investigation(session_factory)

    assert _count(session_factory, Investigation) == 1


def test_cleanup_with_a_nonlocal_checkpoint_connection_deletes_nothing(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_info: object) -> None:
        raise LocalDatabaseRefusedError("Refusing a database connection to host 'elsewhere'.")

    investigation_id, _ = queue_debug_investigation(session_factory)
    monkeypatch.setattr(debug_investigation, "require_local_target", refuse)

    with pytest.raises(LocalDatabaseRefusedError, match="elsewhere"):
        delete_debug_data(session_factory)

    with session_factory() as session:
        assert session.get(Investigation, investigation_id) is not None
        assert session.get(Engineer, DEBUG_ENGINEER_ID) is not None
