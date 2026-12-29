"""Tests of the synthetic service incident seed script against PostgreSQL."""

import re
import uuid
from typing import Any

import pytest
from debug_investigation import (
    DEBUG_CUSTOMER_REFERENCE,
    DebugCleanupRefusedError,
    delete_debug_data,
    queue_debug_investigation,
)
from seed_service_incidents import (
    INCIDENTS,
    seed_service_incident_data,
    seeded_incident_id,
    seeded_incident_ids,
)
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.customers.accounts import find_customer_id
from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.incidents.models import (
    Incident,
    IncidentCustomer,
    IncidentService,
    IncidentUpdate,
)
from agentic_technical_intelligence.incidents.service_incidents import get_service_incidents
from agentic_technical_intelligence.investigations.models import Investigation

from .access_helpers import add_customer

pytestmark = pytest.mark.integration

LINKED_INCIDENTS = sum(not incident.affects_all_customers for incident in INCIDENTS)
UPDATES = sum(len(incident.updates) for incident in INCIDENTS)


def _count(session_factory: sessionmaker[Session], model: type, *conditions: Any) -> int:
    with session_factory() as session:
        return session.execute(
            select(func.count()).select_from(model).where(*conditions)
        ).scalar_one()


def _links(session_factory: sessionmaker[Session], customer_id: uuid.UUID) -> int:
    return _count(session_factory, IncidentCustomer, IncidentCustomer.customer_id == customer_id)


def test_seeds_incidents_for_existing_synthetic_customers_only(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    other_customer_id = add_customer(session_factory, "CUST-2002")

    assert seed_service_incident_data(session_factory) == ["CUST-1001"]

    assert _count(session_factory, Incident) == len(INCIDENTS)
    assert _count(session_factory, IncidentUpdate) == UPDATES
    assert _links(session_factory, customer_id) == LINKED_INCIDENTS
    assert _links(session_factory, other_customer_id) == 0
    with session_factory() as session:
        # No customer is created, including the missing debug customer.
        assert session.execute(select(func.count()).select_from(Customer)).scalar_one() == 2


def test_without_synthetic_customers_nothing_is_seeded(
    session_factory: sessionmaker[Session],
) -> None:
    assert seed_service_incident_data(session_factory) == []

    assert _count(session_factory, Incident) == 0


def test_repeated_runs_create_no_duplicates_and_keep_manual_records(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    add_customer(session_factory, DEBUG_CUSTOMER_REFERENCE)
    with session_factory.begin() as session:
        manual = Incident(
            reference="INC-MANUAL",
            title="Manual",
            status="investigating",
            impact="minor",
            summary="Manual",
            affects_all_customers=True,
            started_at=func.now(),
        )
        session.add(manual)
        session.flush()
        manual_id = manual.id
    seeded_id = seeded_incident_id(INCIDENTS[0].slug)

    started_at = []
    for _ in range(3):
        assert seed_service_incident_data(session_factory) == [
            "CUST-1001",
            DEBUG_CUSTOMER_REFERENCE,
        ]
        with session_factory() as session:
            seeded = session.get(Incident, seeded_id)
            assert seeded is not None
            started_at.append(seeded.started_at)

    assert _count(session_factory, Incident) == len(INCIDENTS) + 1
    assert _count(session_factory, IncidentService) == sum(len(i.services) for i in INCIDENTS)
    assert _count(session_factory, IncidentUpdate) == UPDATES
    assert _links(session_factory, customer_id) == LINKED_INCIDENTS
    # Seeded times are relative to each run.
    assert started_at == sorted(started_at) and started_at[0] < started_at[-1]
    with session_factory() as session:
        kept = session.get(Incident, manual_id)
        assert kept is not None and kept.reference == "INC-MANUAL"


def test_seeded_data_covers_the_incident_scenarios(session_factory: sessionmaker[Session]) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    seed_service_incident_data(session_factory)

    with session_factory() as session:
        result = get_service_incidents(session, customer_id)

    assert result is not None
    # The import incident resolved before the period is not listed.
    assert [(i.reference, i.status, i.affects_all_customers) for i in result.incidents] == [
        ("INC-9001", "identified", False),
        ("INC-9002", "monitoring", True),
        ("INC-9003", "resolved", True),
    ]
    assert result.incidents[0].affected_services == ["api", "dashboards"]
    assert result.incidents[0].latest_updates[0].status == "identified"


def _debug_customer_id(session_factory: sessionmaker[Session]) -> uuid.UUID | None:
    with session_factory() as session:
        return find_customer_id(session, DEBUG_CUSTOMER_REFERENCE)


def test_debug_cleanup_deletes_the_debug_customers_links_and_keeps_incidents(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    queue_debug_investigation(session_factory)
    debug_customer_id = _debug_customer_id(session_factory)
    assert debug_customer_id is not None
    seed_service_incident_data(session_factory)

    assert delete_debug_data(session_factory) == 1

    assert _debug_customer_id(session_factory) is None
    assert _links(session_factory, debug_customer_id) == 0
    assert _links(session_factory, customer_id) == LINKED_INCIDENTS
    assert _count(session_factory, Incident) == len(INCIDENTS)


def test_debug_cleanup_refuses_and_keeps_everything_when_manual_links_exist(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id, _ = queue_debug_investigation(session_factory)
    customer_id = _debug_customer_id(session_factory)
    assert customer_id is not None
    seed_service_incident_data(session_factory)
    with session_factory.begin() as session:
        manual = Incident(
            reference="INC-MANUAL",
            title="Manual",
            status="investigating",
            impact="minor",
            summary="Manual",
            affects_all_customers=False,
            started_at=func.now(),
        )
        session.add(manual)
        session.flush()
        session.add(IncidentCustomer(incident_id=manual.id, customer_id=customer_id))
        manual_id = manual.id

    with pytest.raises(DebugCleanupRefusedError, match=re.escape("affected by 1 incident(s)")):
        delete_debug_data(session_factory)

    # Nothing was deleted, including the seeded links and the debug investigation.
    with session_factory() as session:
        assert session.get(Investigation, investigation_id) is not None
    assert _debug_customer_id(session_factory) == customer_id
    assert _links(session_factory, customer_id) == LINKED_INCIDENTS + 1

    # Once the manual link is gone, cleanup deletes the seeded links with the customer.
    with session_factory.begin() as session:
        session.execute(delete(IncidentCustomer).where(IncidentCustomer.incident_id == manual_id))
    assert delete_debug_data(session_factory) == 1
    assert _debug_customer_id(session_factory) is None
    # Incidents are not the customer's, so they are kept.
    assert _count(session_factory, Incident, Incident.id.in_(seeded_incident_ids())) == len(
        INCIDENTS
    )
