import logging
import uuid
from collections.abc import Iterator
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity.authorization import has_customer_access
from agentic_technical_intelligence.identity.dependencies import require_engineer
from agentic_technical_intelligence.identity.models import CustomerAccessAssignment, Role
from agentic_technical_intelligence.identity.sessions import AuthenticatedEngineer
from agentic_technical_intelligence.investigations.cancellation import Cancellation
from agentic_technical_intelligence.investigations.diagnosis import InvestigationOutcome
from agentic_technical_intelligence.investigations.job_queue import claim_next_job, enqueue_job
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)
from agentic_technical_intelligence.investigations.processing import process_next_job

from .access_helpers import add_customer, grant_customer_access, revoke_customer_access, set_roles

pytestmark = pytest.mark.integration

# Authentication is covered by test_auth.py; these tests focus on customer authorization.
ADA = AuthenticatedEngineer(
    id=uuid.UUID("00000000-0000-0000-0000-00000000a0a0"), email=None, display_name=None
)
GRACE = AuthenticatedEngineer(
    id=uuid.UUID("00000000-0000-0000-0000-00000000b0b0"), email=None, display_name=None
)
PAYLOAD: dict[str, object] = {
    "customer_reference": "CUST-1001",
    "problem_description": "Imports fail.",
}


class Requests:
    """Sends API requests as a chosen engineer."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.engineer = ADA
        self.client = TestClient(app)

        def override_session() -> Iterator[Session]:
            with session_factory() as session:
                yield session

        app.dependency_overrides[get_session] = override_session
        app.dependency_overrides[require_engineer] = lambda: self.engineer

    def create(self, engineer: AuthenticatedEngineer, payload: dict[str, object] = PAYLOAD) -> int:
        self.engineer = engineer
        self.last = self.client.post("/investigations", json=payload)
        return self.last.status_code

    def get(self, engineer: AuthenticatedEngineer, investigation_id: object) -> int:
        self.engineer = engineer
        self.last = self.client.get(f"/investigations/{investigation_id}")
        return self.last.status_code


@pytest.fixture
def requests(session_factory: sessionmaker[Session]) -> Iterator[Requests]:
    try:
        yield Requests(session_factory)
    finally:
        app.dependency_overrides.clear()


def _created_investigation(requests: Requests) -> str:
    assert requests.create(ADA) == 201
    return requests.last.json()["id"]


def _count(session_factory: sessionmaker[Session], model: type[Investigation] | type[Job]) -> int:
    with session_factory() as session:
        return session.scalar(select(func.count()).select_from(model)) or 0


def test_assigned_engineer_creates_investigation_for_verified_customer(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    customer_id = grant_customer_access(session_factory, ADA.id)

    assert requests.create(ADA) == 201

    body = requests.last.json()
    assert body["customer_id"] == str(customer_id)
    with session_factory() as session:
        investigation = session.get(Investigation, uuid.UUID(body["id"]))
        assert investigation is not None
        assert investigation.customer_id == customer_id
        assert investigation.created_by_engineer_id == ADA.id


def test_engineer_without_assignment_cannot_create_investigation(
    requests: Requests, session_factory: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    customer_id = add_customer(session_factory)
    grant_customer_access(session_factory, ADA.id, "CUST-2002")

    with caplog.at_level(logging.WARNING, logger="agentic_technical_intelligence"):
        status_code = requests.create(ADA)

    assert status_code == 403
    assert requests.last.json() == {"detail": "Customer access denied."}
    assert _count(session_factory, Investigation) == 0
    assert _count(session_factory, Job) == 0
    assert f"Customer access denied: engineer_id={ADA.id} customer_id={customer_id}" in caplog.text


def test_unknown_customer_is_denied_like_unassigned_customer(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)

    status_code = requests.create(ADA, {**PAYLOAD, "customer_reference": "CUST-9999"})

    assert status_code == 403
    assert requests.last.json() == {"detail": "Customer access denied."}
    assert _count(session_factory, Investigation) == 0


def test_client_supplied_customer_id_is_rejected(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    other_customer_id = add_customer(session_factory, "CUST-2002")

    status_code = requests.create(ADA, {**PAYLOAD, "customer_id": str(other_customer_id)})

    assert status_code == 422
    assert _count(session_factory, Investigation) == 0


def test_engineer_cannot_retrieve_investigation_of_unassigned_customer(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    grant_customer_access(session_factory, GRACE.id, "CUST-2002")
    investigation_id = _created_investigation(requests)

    assert requests.get(GRACE, investigation_id) == 404
    assert requests.last.json() == {"detail": "Investigation not found."}


def test_assigned_engineer_can_retrieve_another_engineers_investigation(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    grant_customer_access(session_factory, GRACE.id)
    investigation_id = _created_investigation(requests)

    assert requests.get(GRACE, investigation_id) == 200


def test_removing_assignment_immediately_prevents_access(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    customer_id = grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    assert requests.get(ADA, investigation_id) == 200

    revoke_customer_access(session_factory, ADA.id, customer_id)

    assert requests.get(ADA, investigation_id) == 404
    assert requests.create(ADA) == 403


def test_role_changes_affect_subsequent_checks(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)

    set_roles(session_factory, ADA.id, [])
    assert requests.get(ADA, investigation_id) == 404
    assert requests.create(ADA) == 403

    set_roles(session_factory, ADA.id, [Role.SUPPORT_ENGINEER])
    assert requests.get(ADA, investigation_id) == 200
    assert requests.create(ADA) == 201


def test_admin_role_alone_grants_no_customer_access(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id, roles=[Role.ADMIN])

    assert requests.create(ADA) == 403


def test_investigation_without_verified_customer_is_inaccessible(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    with session_factory.begin() as session:
        legacy = Investigation(customer_reference="CUST-1001", problem_description="Fails.")
        session.add(legacy)

    assert requests.get(ADA, legacy.id) == 404


def test_has_customer_access_requires_assignment_and_role(
    session_factory: sessionmaker[Session],
) -> None:
    assigned = grant_customer_access(session_factory, ADA.id)
    unassigned = add_customer(session_factory, "CUST-2002")
    grant_customer_access(session_factory, GRACE.id, roles=[])

    with session_factory() as session:
        assert has_customer_access(session, ADA.id, assigned)
        assert not has_customer_access(session, ADA.id, unassigned)
        assert not has_customer_access(session, GRACE.id, assigned)
        assert not has_customer_access(session, uuid.uuid4(), assigned)


def test_deleting_engineer_or_customer_removes_assignments(
    session_factory: sessionmaker[Session],
) -> None:
    ada_customer = grant_customer_access(session_factory, ADA.id)
    grant_customer_access(session_factory, GRACE.id, "CUST-2002")

    with session_factory.begin() as session:
        session.execute(text("DELETE FROM identity.engineers WHERE id = :id"), {"id": GRACE.id})
        session.execute(
            text("DELETE FROM customers.customers WHERE id = :id"), {"id": ada_customer}
        )

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(CustomerAccessAssignment)) == 0


def test_database_rejects_unknown_role(session_factory: sessionmaker[Session]) -> None:
    grant_customer_access(session_factory, ADA.id)

    with (
        pytest.raises(IntegrityError, match="ck_engineer_roles_role"),
        session_factory.begin() as session,
    ):
        session.execute(
            text("INSERT INTO identity.engineer_roles (engineer_id, role) VALUES (:id, 'root')"),
            {"id": ADA.id},
        )


def test_database_rejects_duplicate_customer_reference(
    session_factory: sessionmaker[Session],
) -> None:
    add_customer(session_factory)

    with (
        pytest.raises(IntegrityError, match="uq_customers_reference"),
        session_factory.begin() as session,
    ):
        session.execute(
            text(
                "INSERT INTO customers.customers (id, reference, name)"
                " VALUES (gen_random_uuid(), 'CUST-1001', 'Duplicate')"
            )
        )


class RecordingHandler:
    """A job handler that records which investigations it executed."""

    def __init__(self) -> None:
        self.executed: list[uuid.UUID] = []

    def __call__(
        self, job_id: int, investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        self.executed.append(investigation_id)
        return InvestigationOutcome("Diagnosis.")


def _job_state(
    session_factory: sessionmaker[Session], investigation_id: str | uuid.UUID
) -> tuple[InvestigationStatus, str | None, list[JobStatus], bool]:
    """Return the investigation's status and result, its job statuses, and if any is leased."""
    with session_factory() as session:
        investigation = session.get(Investigation, uuid.UUID(str(investigation_id)))
        assert investigation is not None
        jobs = session.scalars(
            select(Job).where(Job.investigation_id == investigation.id).order_by(Job.id)
        ).all()
        leased = any(job.lease_token is not None for job in jobs)
        return investigation.status, investigation.result, [job.status for job in jobs], leased


FAILED_CLOSED = (InvestigationStatus.FAILED, None, [JobStatus.FAILED], False)


def test_worker_executes_investigation_while_initiator_is_authorized(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    handler = RecordingHandler()

    assert process_next_job(session_factory, handler) is True

    assert handler.executed == [uuid.UUID(investigation_id)]
    assert _job_state(session_factory, investigation_id) == (
        InvestigationStatus.COMPLETED,
        "Diagnosis.",
        [JobStatus.COMPLETED],
        False,
    )


def _verification(
    session_factory: sessionmaker[Session], investigation_id: object
) -> tuple[datetime | None, datetime]:
    with session_factory() as session:
        investigation = session.get_one(Investigation, uuid.UUID(str(investigation_id)))
        return investigation.customer_access_verified_at, investigation.updated_at


def _crash_worker(session_factory: sessionmaker[Session], investigation_id: object) -> None:
    """Claim the investigation's job, crash while executing it, and let its lease expire."""

    def crash(*_: object) -> InvestigationOutcome:
        raise RuntimeError("worker crashed")

    with pytest.raises(RuntimeError, match="worker crashed"):
        process_next_job(session_factory, crash)
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.investigation_id == uuid.UUID(str(investigation_id)))
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )


def test_access_verification_is_recorded_once_with_the_first_authorized_claim(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    assert _verification(session_factory, investigation_id)[0] is None

    _crash_worker(session_factory, investigation_id)
    first = _verification(session_factory, investigation_id)
    # Recorded by the transaction that marked the investigation running.
    assert first[0] is not None and first[0] == first[1]
    _crash_worker(session_factory, investigation_id)

    assert _verification(session_factory, investigation_id) == first


def test_failed_claim_commit_rolls_back_the_verification_and_the_claim(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    before = _verification(session_factory, investigation_id)
    # A real database failure as the claim commits, only once the verification was written.
    with session_factory.begin() as session:
        session.execute(
            text(
                "CREATE FUNCTION fail_verified_claim() RETURNS trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'simulated commit failure'; END $$"
            )
        )
        session.execute(
            text(
                "CREATE CONSTRAINT TRIGGER fail_verified_claim "
                "AFTER UPDATE ON investigations.investigations "
                "DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
                "WHEN (NEW.customer_access_verified_at IS NOT NULL) "
                "EXECUTE FUNCTION fail_verified_claim()"
            )
        )
    handler = RecordingHandler()

    with pytest.raises(DBAPIError, match="simulated commit failure"):
        process_next_job(session_factory, handler)

    assert handler.executed == []
    assert before[0] is None
    assert _verification(session_factory, investigation_id) == before
    assert _job_state(session_factory, investigation_id) == (
        InvestigationStatus.PENDING,
        None,
        [JobStatus.QUEUED],
        False,
    )
    with session_factory.begin() as session:
        assert session.scalars(select(Job.attempts)).all() == [0]
        session.execute(text("DROP TRIGGER fail_verified_claim ON investigations.investigations"))

    # The job is still claimable, and its next claim records the verification.
    assert process_next_job(session_factory, handler) is True
    assert handler.executed == [uuid.UUID(investigation_id)]
    assert _verification(session_factory, investigation_id)[0] is not None


def test_recovery_records_a_missing_verification_without_changing_the_start_time(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    _crash_worker(session_factory, investigation_id)
    _, started_at = _verification(session_factory, investigation_id)
    # As if a worker that did not record the verification had started the investigation.
    with session_factory.begin() as session:
        session.execute(
            update(Investigation).values(
                customer_access_verified_at=None, updated_at=Investigation.updated_at
            )
        )

    _crash_worker(session_factory, investigation_id)

    verified_at, updated_at = _verification(session_factory, investigation_id)
    assert verified_at is not None and verified_at > started_at
    assert updated_at == started_at


def test_access_verification_is_kept_when_access_is_revoked_before_recovery(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    customer_id = grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    _crash_worker(session_factory, investigation_id)
    verified_at, _ = _verification(session_factory, investigation_id)
    revoke_customer_access(session_factory, ADA.id, customer_id)
    handler = RecordingHandler()

    assert process_next_job(session_factory, handler) is True

    assert handler.executed == []
    assert _job_state(session_factory, investigation_id) == FAILED_CLOSED
    assert verified_at is not None
    assert _verification(session_factory, investigation_id)[0] == verified_at


def test_worker_fails_job_when_assignment_is_revoked_before_execution(
    requests: Requests, session_factory: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    customer_id = grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    revoke_customer_access(session_factory, ADA.id, customer_id)
    handler = RecordingHandler()

    with caplog.at_level(logging.WARNING, logger="agentic_technical_intelligence"):
        assert process_next_job(session_factory, handler) is True

    assert handler.executed == []
    assert _job_state(session_factory, investigation_id) == FAILED_CLOSED
    assert _verification(session_factory, investigation_id)[0] is None
    assert f"Customer access denied: engineer_id={ADA.id} customer_id={customer_id}" in caplog.text
    assert "Investigation failed: initiating engineer is not authorized" in caplog.text
    assert process_next_job(session_factory, handler) is False


def test_worker_fails_job_when_initiator_loses_role(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    set_roles(session_factory, ADA.id, [Role.ADMIN])
    handler = RecordingHandler()

    assert process_next_job(session_factory, handler) is True

    assert handler.executed == []
    assert _job_state(session_factory, investigation_id) == FAILED_CLOSED


def test_worker_uses_initiator_not_other_assigned_engineers(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    customer_id = grant_customer_access(session_factory, ADA.id)
    grant_customer_access(session_factory, GRACE.id)
    investigation_id = _created_investigation(requests)
    revoke_customer_access(session_factory, ADA.id, customer_id)

    assert process_next_job(session_factory, RecordingHandler()) is True

    assert _job_state(session_factory, investigation_id) == FAILED_CLOSED


def test_recovered_job_is_not_executed_after_revocation(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    customer_id = grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    # A worker claims the job and crashes; its lease then expires.
    with session_factory.begin() as session:
        crashed = claim_next_job(session)
        assert crashed is not None
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == crashed.id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )
    revoke_customer_access(session_factory, ADA.id, customer_id)
    handler = RecordingHandler()

    assert process_next_job(session_factory, handler) is True

    assert handler.executed == []
    assert _job_state(session_factory, investigation_id) == FAILED_CLOSED
    with session_factory() as session:
        job = session.get(Job, crashed.id)
        assert job is not None
        assert job.attempts == 2


def test_failed_investigation_is_retrievable_by_authorized_engineer(
    requests: Requests, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, ADA.id)
    grant_customer_access(session_factory, GRACE.id)
    investigation_id = _created_investigation(requests)
    set_roles(session_factory, ADA.id, [])
    process_next_job(session_factory, RecordingHandler())

    assert requests.get(GRACE, investigation_id) == 200
    assert requests.last.json()["status"] == "failed"
    assert requests.last.json()["result"] is None


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"created_by_engineer_id": ADA.id},
        {"customer_id": "assigned"},
    ],
    ids=["no-authorization-context", "no-customer", "no-initiator"],
)
def test_worker_fails_legacy_job_without_authorization_context(
    session_factory: sessionmaker[Session], fields: dict[str, object]
) -> None:
    customer_id = grant_customer_access(session_factory, ADA.id)
    if fields.get("customer_id") == "assigned":
        fields = {"customer_id": customer_id}
    with session_factory.begin() as session:
        legacy = Investigation(
            **fields, customer_reference="CUST-1001", problem_description="Fails."
        )
        session.add(legacy)
        session.flush()
        enqueue_job(session, legacy.id)
    handler = RecordingHandler()

    assert process_next_job(session_factory, handler) is True

    assert handler.executed == []
    assert _job_state(session_factory, legacy.id) == FAILED_CLOSED


def _lease_token(session_factory: sessionmaker[Session], investigation_id: str) -> uuid.UUID:
    with session_factory() as session:
        token = session.scalar(
            select(Job.lease_token).where(Job.investigation_id == uuid.UUID(investigation_id))
        )
        assert token is not None
        return token


def test_lease_token_is_not_logged_or_returned_while_job_runs(
    requests: Requests, session_factory: sessionmaker[Session], caplog: pytest.LogCaptureFixture
) -> None:
    grant_customer_access(session_factory, ADA.id)
    investigation_id = _created_investigation(requests)
    seen: dict[str, object] = {}

    def handler(
        job_id: int, executed_investigation_id: uuid.UUID, _cancellation: Cancellation
    ) -> InvestigationOutcome:
        # While the job runs, its investigation is visible through the API.
        seen["token"] = _lease_token(session_factory, investigation_id)
        requests.get(ADA, investigation_id)
        seen["response"] = requests.last.text
        return InvestigationOutcome("Diagnosis.")

    with caplog.at_level(logging.DEBUG):
        assert process_next_job(session_factory, handler) is True

    token = str(seen["token"])
    assert '"status":"running"' in str(seen["response"])
    assert token not in str(seen["response"])
    assert token not in caplog.text
    assert "Job claimed" in caplog.text
