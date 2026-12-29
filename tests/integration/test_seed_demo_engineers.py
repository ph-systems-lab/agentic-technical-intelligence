"""Tests of the demo engineer seed script against PostgreSQL."""

import uuid
from collections.abc import Callable

import pytest
from seed_demo_engineers import (
    DEMO_ISSUER,
    ENGINEERS,
    ISOLATION_AUTHORIZED_INVESTIGATION,
    ISOLATION_INVESTIGATIONS,
    ISOLATION_RESTRICTED_INVESTIGATION,
    PreparedInvestigation,
    seed_demo_engineers,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.customers.accounts import (
    find_customer_id,
    search_accessible_customers,
)
from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.identity.authorization import has_role
from agentic_technical_intelligence.identity.models import (
    CustomerAccessAssignment,
    Engineer,
    EngineerRole,
    Role,
)
from agentic_technical_intelligence.identity.oidc import OidcIdentity
from agentic_technical_intelligence.identity.sessions import upsert_engineer
from agentic_technical_intelligence.investigations.job_queue import enqueue_job
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
)

from .access_helpers import TEST_ISSUER, add_customer, grant_customer_access, set_roles
from .api_helpers import ApiClient, add_investigation

pytestmark = pytest.mark.integration

ALICE, BEN = ENGINEERS


def _accessible(session_factory: sessionmaker[Session], engineer_id: uuid.UUID) -> list[str]:
    with session_factory() as session:
        entries = search_accessible_customers(session, engineer_id, None, 100)
    return [entry.reference for entry in entries]


def _count(session_factory: sessionmaker[Session], model: type) -> int:
    with session_factory() as session:
        return session.execute(select(func.count()).select_from(model)).scalar_one()


def test_engineers_access_only_their_assigned_customers(
    session_factory: sessionmaker[Session],
) -> None:
    engineer_ids = seed_demo_engineers(session_factory)

    assert _accessible(session_factory, engineer_ids["alice"]) == ["CUST-1001", "CUST-1002"]
    assert _accessible(session_factory, engineer_ids["ben"]) == ["CUST-1003"]


def test_sign_in_updates_the_seeded_engineer(session_factory: sessionmaker[Session]) -> None:
    engineer_ids = seed_demo_engineers(session_factory)
    identity = OidcIdentity(
        issuer=DEMO_ISSUER, subject=ALICE.subject, email="alice@example.com", display_name="A. M."
    )

    with session_factory.begin() as session:
        signed_in_id = upsert_engineer(session, identity)

    assert signed_in_id == engineer_ids["alice"]
    assert _accessible(session_factory, signed_in_id) == ["CUST-1001", "CUST-1002"]


def test_seeding_is_repeatable_and_restores_demo_access(
    session_factory: sessionmaker[Session],
) -> None:
    engineer_ids = seed_demo_engineers(session_factory)
    add_customer(session_factory, "CUST-2002")
    grant_customer_access(session_factory, engineer_ids["ben"], "CUST-2002")

    assert seed_demo_engineers(session_factory) == engineer_ids
    assert _accessible(session_factory, engineer_ids["ben"]) == ["CUST-1003"]
    assert _count(session_factory, Engineer) == len(ENGINEERS)
    assert _count(session_factory, CustomerAccessAssignment) == 3


def test_existing_customers_and_other_engineers_are_not_changed(
    session_factory: sessionmaker[Session],
) -> None:
    add_customer(session_factory, "CUST-1001")
    with session_factory.begin() as session:
        other_id = upsert_engineer(
            session,
            OidcIdentity(issuer=TEST_ISSUER, subject=ALICE.subject, email=None, display_name=None),
        )
    grant_customer_access(session_factory, other_id, "CUST-1001")

    seed_demo_engineers(session_factory)

    with session_factory() as session:
        customer_id = find_customer_id(session, "CUST-1001")
        assert customer_id is not None
        assert session.get_one(Customer, customer_id).name == "Customer CUST-1001"
    assert _accessible(session_factory, other_id) == ["CUST-1001"]


def _is_demo_operator(session_factory: sessionmaker[Session], engineer_id: uuid.UUID) -> bool:
    with session_factory() as session:
        return has_role(session, engineer_id, Role.DEMO_OPERATOR)


def test_only_alice_is_a_demo_operator_and_reseeding_restores_that(
    session_factory: sessionmaker[Session],
) -> None:
    engineer_ids = seed_demo_engineers(session_factory)
    assert _is_demo_operator(session_factory, engineer_ids["alice"])
    assert not _is_demo_operator(session_factory, engineer_ids["ben"])
    set_roles(session_factory, engineer_ids["alice"], [Role.SUPPORT_ENGINEER])
    set_roles(session_factory, engineer_ids["ben"], [Role.SUPPORT_ENGINEER, Role.DEMO_OPERATOR])

    seed_demo_engineers(session_factory)

    assert _is_demo_operator(session_factory, engineer_ids["alice"])
    assert not _is_demo_operator(session_factory, engineer_ids["ben"])
    assert _count(session_factory, EngineerRole) == 3


def _roles(session_factory: sessionmaker[Session], engineer_id: uuid.UUID) -> set[Role]:
    with session_factory() as session:
        rows = session.scalars(
            select(EngineerRole.role).where(EngineerRole.engineer_id == engineer_id)
        )
        return set(rows)


def test_reseeded_alice_keeps_both_roles_and_can_create_investigations(
    session_factory: sessionmaker[Session],
) -> None:
    seed_demo_engineers(session_factory)
    engineer_ids = seed_demo_engineers(session_factory)
    alice_id = engineer_ids["alice"]

    assert _roles(session_factory, alice_id) == {Role.SUPPORT_ENGINEER, Role.DEMO_OPERATOR}
    assert _roles(session_factory, engineer_ids["ben"]) == {Role.SUPPORT_ENGINEER}
    try:
        api = ApiClient(session_factory)
        api.act_as(alice_id)
        statuses = {
            reference: api.client.post(
                "/investigations",
                json={"customer_reference": reference, "problem_description": "Imports fail."},
            ).status_code
            for reference in ("CUST-1001", "CUST-1002", "CUST-1003")
        }
    finally:
        app.dependency_overrides.clear()

    assert statuses == {"CUST-1001": 201, "CUST-1002": 201, "CUST-1003": 403}


def _investigation_rows(session_factory: sessionmaker[Session]) -> dict[uuid.UUID, tuple]:
    with session_factory() as session:
        investigations = session.scalars(select(Investigation)).all()
        return {
            investigation.id: (
                investigation.customer_id,
                investigation.customer_reference,
                investigation.created_by_engineer_id,
                investigation.problem_description,
                investigation.status,
                investigation.result,
                investigation.updated_at,
            )
            for investigation in investigations
        }


def test_prepared_isolation_investigations_are_stored_completed_without_jobs(
    session_factory: sessionmaker[Session],
) -> None:
    engineer_ids = seed_demo_engineers(session_factory)

    with session_factory() as session:
        for prepared in ISOLATION_INVESTIGATIONS:
            stored = session.get_one(Investigation, prepared.id)
            assert stored.customer_id == find_customer_id(session, prepared.customer_reference)
            assert stored.customer_reference == prepared.customer_reference
            assert stored.created_by_engineer_id == engineer_ids[prepared.created_by]
            assert stored.status == InvestigationStatus.COMPLETED
            assert stored.result == prepared.result
    assert _count(session_factory, Job) == 0


def test_reseeding_keeps_prepared_and_unrelated_investigations_unchanged(
    session_factory: sessionmaker[Session],
) -> None:
    engineer_ids = seed_demo_engineers(session_factory)
    with session_factory() as session:
        customer_id = find_customer_id(session, "CUST-1001")
    unrelated_id = add_investigation(session_factory, customer_id, engineer_ids["alice"])
    before = _investigation_rows(session_factory)

    seed_demo_engineers(session_factory)

    assert _investigation_rows(session_factory) == before
    assert set(before) == {unrelated_id, *(prepared.id for prepared in ISOLATION_INVESTIGATIONS)}


@pytest.mark.parametrize(
    "prepared", [ISOLATION_AUTHORIZED_INVESTIGATION, ISOLATION_RESTRICTED_INVESTIGATION]
)
def test_seeding_refuses_to_take_over_another_investigation_with_a_prepared_id(
    session_factory: sessionmaker[Session], prepared: PreparedInvestigation
) -> None:
    other_engineer = uuid.UUID("00000000-0000-0000-0000-0000000000f1")
    customer_id = grant_customer_access(session_factory, other_engineer, "CUST-2002")
    with session_factory.begin() as session:
        session.add(
            Investigation(
                id=prepared.id,
                customer_id=customer_id,
                customer_reference="CUST-2002",
                created_by_engineer_id=other_engineer,
                problem_description="Not a demo investigation.",
            )
        )
    before = _investigation_rows(session_factory)

    with pytest.raises(ValueError, match="not the prepared demo investigation"):
        seed_demo_engineers(session_factory)

    assert _investigation_rows(session_factory) == before
    # The whole seed is one transaction, so no demo engineer was stored either.
    assert _count(session_factory, Engineer) == 1


def _change_problem_description(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> None:
    with session_factory.begin() as session:
        session.get_one(Investigation, investigation_id).problem_description = "Changed."


def _queue_job(session_factory: sessionmaker[Session], investigation_id: uuid.UUID) -> None:
    with session_factory.begin() as session:
        enqueue_job(session, investigation_id)


@pytest.mark.parametrize(
    ("collision", "reason"),
    [
        (_change_problem_description, "fields differ: problem_description"),
        (_queue_job, "it has a job"),
    ],
)
@pytest.mark.parametrize(
    "prepared", [ISOLATION_AUTHORIZED_INVESTIGATION, ISOLATION_RESTRICTED_INVESTIGATION]
)
def test_seeding_refuses_a_prepared_id_whose_investigation_differs_from_the_fixture(
    session_factory: sessionmaker[Session],
    prepared: PreparedInvestigation,
    collision: Callable[[sessionmaker[Session], uuid.UUID], None],
    reason: str,
) -> None:
    seed_demo_engineers(session_factory)
    # Same ID, customer, and creator as the fixture, but no longer the prepared investigation.
    collision(session_factory, prepared.id)
    investigations_before = _investigation_rows(session_factory)
    jobs_before = _count(session_factory, Job)

    with pytest.raises(ValueError, match=reason):
        seed_demo_engineers(session_factory)

    assert _investigation_rows(session_factory) == investigations_before
    assert _count(session_factory, Job) == jobs_before
