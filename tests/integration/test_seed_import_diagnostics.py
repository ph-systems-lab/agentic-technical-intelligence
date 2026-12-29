"""Tests of the synthetic integration and import seed script against PostgreSQL."""

import re
import uuid

import pytest
from debug_investigation import (
    DEBUG_CUSTOMER_REFERENCE,
    DebugCleanupRefusedError,
    delete_debug_data,
    queue_debug_investigation,
)
from seed_api_authentication import seed_api_authentication_data
from seed_import_diagnostics import (
    IMPORTS,
    INTEGRATIONS,
    seed_import_diagnostics_data,
    seeded_import_id,
    seeded_integration_id,
)
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.import_diagnostics import (
    get_import_diagnostics,
)
from agentic_technical_intelligence.api_management.models import ImportJob, Integration
from agentic_technical_intelligence.customers.accounts import find_customer_id
from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.investigations.models import Investigation

from .access_helpers import add_customer

pytestmark = pytest.mark.integration


def _count(session_factory: sessionmaker[Session], model: type, customer_id: uuid.UUID) -> int:
    with session_factory() as session:
        return session.execute(
            select(func.count()).select_from(model).where(model.customer_id == customer_id)
        ).scalar_one()


def test_seeds_only_existing_synthetic_customers(session_factory: sessionmaker[Session]) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    other_customer_id = add_customer(session_factory, "CUST-2002")

    assert seed_import_diagnostics_data(session_factory) == ["CUST-1001"]

    assert _count(session_factory, Integration, customer_id) == len(INTEGRATIONS)
    assert _count(session_factory, ImportJob, customer_id) == len(IMPORTS)
    assert _count(session_factory, Integration, other_customer_id) == 0
    with session_factory() as session:
        # No customer is created, including the missing debug customer.
        assert session.execute(select(func.count()).select_from(Customer)).scalar_one() == 2


def test_without_synthetic_customers_nothing_is_seeded(
    session_factory: sessionmaker[Session],
) -> None:
    assert seed_import_diagnostics_data(session_factory) == []


def test_repeated_runs_create_no_duplicates_and_keep_manual_records(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    debug_customer_id = add_customer(session_factory, DEBUG_CUSTOMER_REFERENCE)
    with session_factory.begin() as session:
        manual = ImportJob(customer_id=customer_id, source="manual.csv", status="queued")
        session.add(manual)
        session.flush()
        manual_id = manual.id
    latest_id = seeded_import_id(customer_id, "orders-0")

    created_at = []
    for _ in range(3):
        assert seed_import_diagnostics_data(session_factory) == [
            "CUST-1001",
            DEBUG_CUSTOMER_REFERENCE,
        ]
        with session_factory() as session:
            latest = session.get(ImportJob, latest_id)
            assert latest is not None
            created_at.append(latest.created_at)

    assert _count(session_factory, ImportJob, customer_id) == len(IMPORTS) + 1
    assert _count(session_factory, Integration, customer_id) == len(INTEGRATIONS)
    assert _count(session_factory, ImportJob, debug_customer_id) == len(IMPORTS)
    # Seeded times are relative to each run.
    assert created_at == sorted(created_at) and created_at[0] < created_at[-1]
    with session_factory() as session:
        kept = session.get(ImportJob, manual_id)
        assert kept is not None and (kept.source, kept.status) == ("manual.csv", "queued")
        integration = session.get(Integration, seeded_integration_id(customer_id, "sftp-orders"))
        assert integration is not None and integration.customer_id == customer_id


def test_seeded_data_covers_the_diagnostic_scenarios(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    seed_import_diagnostics_data(session_factory)

    with session_factory() as session:
        diagnostics = get_import_diagnostics(session, customer_id)

    assert diagnostics is not None
    statuses = {i.name: i.status for i in diagnostics.integrations}
    assert statuses == {
        "Nightly orders SFTP": "active",
        "CRM accounts sync": "disconnected",
        "Marketing events": "paused",
    }
    sftp, crm, marketing = diagnostics.integrations
    assert sftp.last_succeeded_at is not None and sftp.last_failed_at is not None
    assert sftp.last_succeeded_at < sftp.last_failed_at
    assert crm.last_failed_at is not None
    assert (marketing.last_succeeded_at, marketing.last_failed_at) == (None, None)
    # The failure before the period is not counted.
    assert diagnostics.failed_import_count == 5
    reasons = [(job.source, job.failure_reason) for job in diagnostics.import_jobs]
    assert reasons == [
        ("orders_daily.csv", "schema_mismatch"),
        ("customers_upload.csv", "validation_errors"),
        ("orders_daily.csv", "schema_mismatch"),
        ("Account", "source_authentication_failed"),
        ("Account", "source_authentication_failed"),
    ]


def test_debug_cleanup_deletes_the_debug_customers_seeded_data(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    queue_debug_investigation(session_factory)
    debug_customer_id = _debug_customer_id(session_factory)
    assert debug_customer_id is not None
    seed_api_authentication_data(session_factory)
    seed_import_diagnostics_data(session_factory)

    assert delete_debug_data(session_factory) == 1

    assert _debug_customer_id(session_factory) is None
    assert _count(session_factory, Integration, debug_customer_id) == 0
    assert _count(session_factory, ImportJob, debug_customer_id) == 0
    assert _count(session_factory, ImportJob, customer_id) == len(IMPORTS)


def _debug_customer_id(session_factory: sessionmaker[Session]) -> uuid.UUID | None:
    with session_factory() as session:
        return find_customer_id(session, DEBUG_CUSTOMER_REFERENCE)


@pytest.mark.parametrize(
    ("manual_record", "message"),
    [
        ("integration", "1 integration(s) and 0 import job(s)"),
        ("import-of-seeded-integration", "0 integration(s) and 1 import job(s)"),
    ],
)
def test_debug_cleanup_refuses_and_keeps_everything_when_manual_records_exist(
    session_factory: sessionmaker[Session], manual_record: str, message: str
) -> None:
    investigation_id, _ = queue_debug_investigation(session_factory)
    customer_id = _debug_customer_id(session_factory)
    assert customer_id is not None
    seed_import_diagnostics_data(session_factory)
    with session_factory.begin() as session:
        if manual_record == "integration":
            manual: Integration | ImportJob = Integration(
                customer_id=customer_id, name="Manual", provider="sftp", status="active"
            )
        else:
            manual = ImportJob(
                customer_id=customer_id,
                integration_id=seeded_integration_id(customer_id, "sftp-orders"),
                source="manual.csv",
                status="queued",
            )
        session.add(manual)
        session.flush()
        manual_type, manual_id = type(manual), manual.id

    with pytest.raises(DebugCleanupRefusedError, match=re.escape(message)):
        delete_debug_data(session_factory)

    # Nothing was deleted, including the seeded records and the debug investigation.
    with session_factory() as session:
        assert session.get(manual_type, manual_id) is not None
        assert session.get(Investigation, investigation_id) is not None
    assert _debug_customer_id(session_factory) == customer_id
    assert _count(session_factory, ImportJob, customer_id) >= len(IMPORTS)

    # Once the manual record is gone, cleanup deletes the seeded records with the customer.
    with session_factory.begin() as session:
        session.execute(delete(manual_type).where(manual_type.id == manual_id))
    assert delete_debug_data(session_factory) == 1
    assert _debug_customer_id(session_factory) is None
    assert _count(session_factory, Integration, customer_id) == 0
