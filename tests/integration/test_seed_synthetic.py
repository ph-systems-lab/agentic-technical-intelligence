"""Tests of the synthetic operational dataset seed script against PostgreSQL."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
import seed_synthetic
from seed_demo_engineers import seed_demo_engineers
from seed_synthetic import (
    DATASET,
    SyntheticSeedRefusedError,
    seed_synthetic_data,
    synthetic_customer_id,
    synthetic_incident_id,
    synthetic_record_id,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.models import (
    ApiKey,
    AuthenticationFailure,
    ImportJob,
    Integration,
)
from agentic_technical_intelligence.customers.accounts import search_accessible_customers
from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.identity.models import CustomerAccessAssignment, Engineer
from agentic_technical_intelligence.incidents.models import (
    Incident,
    IncidentCustomer,
    IncidentService,
    IncidentUpdate,
)
from agentic_technical_intelligence.incidents.service_incidents import get_service_incidents

from .access_helpers import add_customer, grant_customer_access

pytestmark = pytest.mark.integration

SYNTHETIC_REFERENCES = [customer.reference for customer in DATASET.customers]
DEMO_ALICE = ["CUST-1001", "CUST-1002"]
DEMO_BEN = ["CUST-1003"]
SYNTHETIC_BEN = ["CUST-2003", "CUST-2005", "CUST-2007", "CUST-2009", "CUST-2011"]


def _count(session_factory: sessionmaker[Session], model: type) -> int:
    with session_factory() as session:
        return session.execute(select(func.count()).select_from(model)).scalar_one()


def _accessible(session_factory: sessionmaker[Session], engineer_id: uuid.UUID) -> list[str]:
    with session_factory() as session:
        return [e.reference for e in search_accessible_customers(session, engineer_id, None, 100)]


def _record_counts(session_factory: sessionmaker[Session]) -> dict[type, int]:
    models = (Customer, ApiKey, AuthenticationFailure, Integration, ImportJob, Incident)
    return {model: _count(session_factory, model) for model in models}


EXPECTED_COUNTS = {
    Customer: len(DATASET.customers),
    ApiKey: len(DATASET.api_keys),
    AuthenticationFailure: len(DATASET.failures),
    Integration: len(DATASET.integrations),
    ImportJob: len(DATASET.imports),
    Incident: len(DATASET.incidents),
}


def test_seeds_all_records_with_fixed_ids_including_old_history(
    session_factory: sessionmaker[Session],
) -> None:
    assert seed_synthetic_data(session_factory) == []

    assert _record_counts(session_factory) == EXPECTED_COUNTS
    with session_factory() as session:
        now = session.execute(select(func.now())).scalar_one()
        customer = session.get_one(Customer, synthetic_customer_id("CUST-2001"))
        assert (customer.reference, customer.name) == ("CUST-2001", "Northstar Commerce Group")
        # Records older than the diagnostics periods are kept.
        historic = session.get_one(
            AuthenticationFailure,
            synthetic_record_id("CUST-2001", "failure", "ns-unknown-historic"),
        )
        assert now - historic.occurred_at > timedelta(days=180)
        assert historic.occurred_at > customer.created_at
        failed = session.get_one(
            ImportJob, synthetic_record_id("CUST-2002", "import", "lf-orders-schema-3h")
        )
        assert failed.integration_id == synthetic_record_id("CUST-2002", "integration", "lf-orders")
        assert failed.started_at is not None and failed.finished_at is not None
        assert failed.created_at < failed.started_at < failed.finished_at < now
        key = session.get_one(ApiKey, synthetic_record_id("CUST-2001", "key", "ns-export-prod"))
        assert key.key_prefix.startswith("ak_live_") and key.revoked_at is not None
        # Engineers are created only by the demo seed script.
        assert session.execute(select(func.count()).select_from(Engineer)).scalar_one() == 0


def test_repeated_runs_create_no_duplicates_and_keep_other_records(
    session_factory: sessionmaker[Session],
) -> None:
    other_customer_id = add_customer(session_factory, "CUST-1001")
    seed_synthetic_data(session_factory)
    with session_factory.begin() as session:
        manual = ImportJob(
            customer_id=synthetic_customer_id("CUST-2002"), source="manual.csv", status="queued"
        )
        other = ImportJob(customer_id=other_customer_id, source="other.csv", status="queued")
        session.add_all([manual, other])
        session.flush()
        manual_ids = [manual.id, other.id]
    update_id = synthetic_record_id("CUST-2001", "failure", "ns-export-401-4")

    occurred_at = []
    for _ in range(2):
        seed_synthetic_data(session_factory)
        with session_factory() as session:
            occurred_at.append(session.get_one(AuthenticationFailure, update_id).occurred_at)

    counts = _record_counts(session_factory)
    assert counts == EXPECTED_COUNTS | {
        Customer: len(DATASET.customers) + 1,
        ImportJob: len(DATASET.imports) + 2,
    }
    assert _count(session_factory, IncidentUpdate) == sum(
        len(scoped.incident.updates) for scoped in DATASET.incidents
    )
    # Each run anchors times to its own database clock, moving the timeline forward.
    assert occurred_at[0] < occurred_at[1]
    with session_factory() as session:
        assert all(session.get(ImportJob, job_id) is not None for job_id in manual_ids)
        assert session.get_one(Customer, other_customer_id).name == "Customer CUST-1001"


@pytest.mark.parametrize("existing", ["customer", "incident"])
def test_refuses_and_writes_nothing_when_a_synthetic_reference_is_taken(
    session_factory: sessionmaker[Session], existing: str
) -> None:
    with session_factory.begin() as session:
        if existing == "customer":
            session.add(Customer(reference="CUST-2003", name="Real customer"))
        else:
            session.add(
                Incident(
                    reference="INC-9201",
                    title="Real incident",
                    status="investigating",
                    impact="minor",
                    summary="Real.",
                    affects_all_customers=True,
                    started_at=datetime.now(UTC),
                )
            )

    with pytest.raises(SyntheticSeedRefusedError, match="CUST-2003|INC-9201"):
        seed_synthetic_data(session_factory)

    assert _count(session_factory, ApiKey) == 0
    assert _count(session_factory, Customer) == (1 if existing == "customer" else 0)
    assert _count(session_factory, Incident) == (0 if existing == "customer" else 1)


def test_a_failure_after_writes_rolls_back_the_whole_seeding_transaction(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    engineer_ids = seed_demo_engineers(session_factory)
    with session_factory() as session:
        demo_customers = set(session.execute(select(Customer.id, Customer.name)))
        demo_assignments = set(
            session.execute(
                select(CustomerAccessAssignment.engineer_id, CustomerAccessAssignment.customer_id)
            )
        )
    grant_access = seed_synthetic._grant_engineer_access

    def grant_then_fail(session: Session, dataset: seed_synthetic.SyntheticDataset) -> list[str]:
        # The last step: every record and access assignment is written, but not committed.
        granted = grant_access(session, dataset)
        assert granted == ["alice", "ben"]
        assert session.get(Customer, synthetic_customer_id("CUST-2001")) is not None
        assert (
            session.scalar(select(func.count()).select_from(CustomerAccessAssignment)) == 3 + 11 + 5
        )
        raise RuntimeError("injected failure")

    monkeypatch.setattr(seed_synthetic, "_grant_engineer_access", grant_then_fail)

    with pytest.raises(RuntimeError, match="injected failure"):
        seed_synthetic_data(session_factory)

    synthetic_models = (ApiKey, AuthenticationFailure, Integration, ImportJob, Incident)
    synthetic_models += (IncidentService, IncidentCustomer, IncidentUpdate)
    assert {model: _count(session_factory, model) for model in synthetic_models} == dict.fromkeys(
        synthetic_models, 0
    )
    with session_factory() as session:
        assert set(session.execute(select(Customer.id, Customer.name))) == demo_customers
        assignments = set(
            session.execute(
                select(CustomerAccessAssignment.engineer_id, CustomerAccessAssignment.customer_id)
            )
        )
        assert assignments == demo_assignments
    assert _accessible(session_factory, engineer_ids["alice"]) == DEMO_ALICE
    assert _accessible(session_factory, engineer_ids["ben"]) == DEMO_BEN


def test_demo_engineers_gain_access_without_losing_their_permissions(
    session_factory: sessionmaker[Session],
) -> None:
    engineer_ids = seed_demo_engineers(session_factory)
    extra_id = add_customer(session_factory, "CUST-3000")
    grant_customer_access(session_factory, engineer_ids["alice"], "CUST-3000")

    assert seed_synthetic_data(session_factory) == ["alice", "ben"]

    alice = _accessible(session_factory, engineer_ids["alice"])
    assert alice == [*DEMO_ALICE, *SYNTHETIC_REFERENCES, "CUST-3000"]
    assert _accessible(session_factory, engineer_ids["ben"]) == [*DEMO_BEN, *SYNTHETIC_BEN]

    # The demo seed script resets its engineers' access; seeding again restores it.
    seed_demo_engineers(session_factory)
    assert _accessible(session_factory, engineer_ids["alice"]) == DEMO_ALICE
    seed_synthetic_data(session_factory)
    seed_synthetic_data(session_factory)
    assert _accessible(session_factory, engineer_ids["ben"]) == [*DEMO_BEN, *SYNTHETIC_BEN]
    # Assignments are unioned per engineer: 11 synthetic customers for alice and 5 for ben.
    assert _count(session_factory, CustomerAccessAssignment) == 3 + 11 + 5
    with session_factory() as session:
        assert session.get(Customer, extra_id) is not None


def test_incidents_are_scoped_to_their_affected_customers(
    session_factory: sessionmaker[Session],
) -> None:
    seed_synthetic_data(session_factory)

    with session_factory() as session:
        linked = {
            (row.incident_id, row.customer_id) for row in session.scalars(select(IncidentCustomer))
        }
        relevant = {}
        for reference in SYNTHETIC_REFERENCES:
            result = get_service_incidents(session, synthetic_customer_id(reference))
            assert result is not None
            relevant[reference] = [incident.reference for incident in result.incidents]

    expected = {
        (synthetic_incident_id(scoped.incident.slug), synthetic_customer_id(reference))
        for scoped in DATASET.incidents
        for reference in scoped.affected_customer_references
    }
    assert linked == expected
    # The ongoing scoped incidents are relevant only to their affected customers.
    assert relevant == dict.fromkeys(SYNTHETIC_REFERENCES, ["INC-9202"]) | {
        "CUST-2003": ["INC-9201", "INC-9202"],
        "CUST-2005": ["INC-9201", "INC-9202"],
        "CUST-2006": ["INC-9301", "INC-9202"],
    }


def test_seeded_timelines_keep_their_order_relative_to_the_seeding_time(
    session_factory: sessionmaker[Session],
) -> None:
    seed_synthetic_data(session_factory)

    with session_factory() as session:
        now = session.execute(select(func.now())).scalar_one()
        customers = {c.id: c.created_at for c in session.scalars(select(Customer))}
        keys = {k.id: k.created_at for k in session.scalars(select(ApiKey))}
        integrations = {i.id: i.created_at for i in session.scalars(select(Integration))}
        for failure in session.scalars(select(AuthenticationFailure)):
            assert customers[failure.customer_id] < failure.occurred_at < now
            if failure.api_key_id is not None:
                assert keys[failure.api_key_id] < failure.occurred_at
        for job in session.scalars(select(ImportJob)):
            assert job.integration_id is not None
            assert job.started_at is not None and job.finished_at is not None
            assert integrations[job.integration_id] < job.created_at
            assert job.created_at < job.started_at < job.finished_at < now
        for incident in session.scalars(select(Incident)):
            assert incident.started_at < now
            assert incident.resolved_at is None or incident.started_at < incident.resolved_at < now
        # Source fetch failures read no rows; partial imports account for every row.
        timeout = session.get_one(
            ImportJob, synthetic_record_id("CUST-2010", "import", "bm-erp-timeout-2")
        )
        assert (timeout.status, timeout.rows_total, timeout.rows_imported) == ("failed", None, None)
        partial = session.get_one(
            ImportJob, synthetic_record_id("CUST-2009", "import", "jm-catalog-partial-3")
        )
        assert partial.rows_imported is not None and partial.rows_rejected is not None
        assert partial.rows_total == partial.rows_imported + partial.rows_rejected
        assert partial.rows_imported > 0 and partial.rows_rejected > 0


def test_reseeding_moves_the_timeline_forward_without_changing_its_shape(
    session_factory: sessionmaker[Session],
) -> None:
    def ages() -> dict[uuid.UUID, timedelta]:
        seed_synthetic_data(session_factory)
        with session_factory() as session:
            # func.now() is the seeding transaction's anchor only within it; compare offsets.
            customer = session.get_one(Customer, synthetic_customer_id("CUST-2011"))
            jobs = session.scalars(select(ImportJob))
            return {job.id: job.created_at - customer.created_at for job in jobs}

    first, second = ages(), ages()

    assert first == second
    assert len(first) == len(DATASET.imports)
