"""Tests of the synthetic API authentication seed script against PostgreSQL."""

import re
import uuid
from datetime import UTC, datetime

import pytest
from debug_investigation import (
    DEBUG_CUSTOMER_REFERENCE,
    DEBUG_ENGINEER_ID,
    DebugCleanupRefusedError,
    delete_debug_data,
    queue_debug_investigation,
)
from seed_api_authentication import (
    FAILURES,
    KEYS,
    seed_api_authentication_data,
    seeded_failure_id,
    seeded_key_id,
)
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.diagnostics import (
    get_api_authentication_diagnostics,
)
from agentic_technical_intelligence.api_management.models import ApiKey, AuthenticationFailure
from agentic_technical_intelligence.customers.accounts import find_customer_id
from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.identity.models import Engineer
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

    assert seed_api_authentication_data(session_factory) == ["CUST-1001"]

    assert _count(session_factory, ApiKey, customer_id) == len(KEYS)
    assert _count(session_factory, AuthenticationFailure, customer_id) == len(FAILURES)
    assert _count(session_factory, ApiKey, other_customer_id) == 0
    with session_factory() as session:
        # No customer is created, including the missing debug customer.
        assert session.execute(select(func.count()).select_from(Customer)).scalar_one() == 2


def test_without_synthetic_customers_nothing_is_seeded(
    session_factory: sessionmaker[Session],
) -> None:
    assert seed_api_authentication_data(session_factory) == []


def _seeded_occurred_at(session_factory: sessionmaker[Session], failure_id: uuid.UUID) -> datetime:
    with session_factory() as session:
        failure = session.get(AuthenticationFailure, failure_id)
        assert failure is not None
        return failure.occurred_at


def test_repeated_runs_create_no_duplicates_and_keep_manual_records(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    debug_customer_id = add_customer(session_factory, DEBUG_CUSTOMER_REFERENCE)
    manual_occurred_at = datetime(2026, 1, 1, tzinfo=UTC)
    with session_factory.begin() as session:
        manual_key = ApiKey(
            customer_id=customer_id, name="Manual", key_prefix="ak_manual", scopes=[]
        )
        session.add(manual_key)
        session.flush()
        manual_failure = AuthenticationFailure(
            customer_id=customer_id,
            api_key_id=manual_key.id,
            reason="insufficient_scope",
            endpoint="DELETE /v1/datasets",
            occurred_at=manual_occurred_at,
        )
        session.add(manual_failure)
        session.flush()
        manual_failure_id = manual_failure.id
    latest_seeded_id = seeded_failure_id(customer_id, "etl-revoked-1")

    occurred_at = []
    for _ in range(3):
        assert seed_api_authentication_data(session_factory) == [
            "CUST-1001",
            DEBUG_CUSTOMER_REFERENCE,
        ]
        occurred_at.append(_seeded_occurred_at(session_factory, latest_seeded_id))

    assert _count(session_factory, AuthenticationFailure, customer_id) == len(FAILURES) + 1
    assert _count(session_factory, AuthenticationFailure, debug_customer_id) == len(FAILURES)
    assert _count(session_factory, ApiKey, debug_customer_id) == len(KEYS)
    # Seeded times are relative to each run.
    assert occurred_at == sorted(occurred_at) and occurred_at[0] < occurred_at[-1]
    with session_factory() as session:
        names = session.scalars(select(ApiKey.name).where(ApiKey.customer_id == customer_id))
        assert sorted(names) == sorted([key.name for key in KEYS] + ["Manual"])
        key = session.get(ApiKey, seeded_key_id(customer_id, "nightly-etl"))
        assert key is not None and key.customer_id == customer_id
        manual = session.get(AuthenticationFailure, manual_failure_id)
        assert manual is not None
        assert (manual.endpoint, manual.occurred_at) == ("DELETE /v1/datasets", manual_occurred_at)
        seeded_ids = set(
            session.scalars(
                select(AuthenticationFailure.id).where(
                    AuthenticationFailure.customer_id == customer_id,
                    AuthenticationFailure.id != manual_failure_id,
                )
            )
        )
        assert seeded_ids == {seeded_failure_id(customer_id, f.slug) for f in FAILURES}


def test_seeded_data_covers_the_diagnostic_scenarios(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    seed_api_authentication_data(session_factory)

    with session_factory() as session:
        diagnostics = get_api_authentication_diagnostics(session, customer_id)

    assert diagnostics is not None
    statuses = {key.name: key.status for key in diagnostics.api_keys}
    assert statuses == {
        "Reporting dashboard": "active",
        "Nightly ETL": "revoked",
        "Trial connector": "expired",
        "Data warehouse export": "active",
    }
    counts = {summary.reason: summary.count for summary in diagnostics.failure_summary}
    assert counts == {
        "revoked_key": 3,
        "insufficient_scope": 1,
        "missing_credentials": 1,
        "unknown_key": 1,
        "expired_key": 1,
    }
    latest = diagnostics.recent_failures[0]
    assert (latest.reason, latest.endpoint) == ("revoked_key", "POST /v1/imports")
    assert latest.key_prefix is not None and latest.key_prefix.startswith("ak_live_")


def test_debug_cleanup_deletes_the_debug_customers_seeded_data(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = add_customer(session_factory, "CUST-1001")
    debug_customer_id = add_customer(session_factory, DEBUG_CUSTOMER_REFERENCE)
    seed_api_authentication_data(session_factory)

    delete_debug_data(session_factory)

    assert _count(session_factory, ApiKey, debug_customer_id) == 0
    assert _count(session_factory, AuthenticationFailure, debug_customer_id) == 0
    assert _count(session_factory, ApiKey, customer_id) == len(KEYS)


def _debug_customer_id(session_factory: sessionmaker[Session]) -> uuid.UUID | None:
    with session_factory() as session:
        return find_customer_id(session, DEBUG_CUSTOMER_REFERENCE)


@pytest.mark.parametrize(
    ("manual_record", "message"),
    [
        ("key", "1 API key(s) and 0 authentication failure(s)"),
        ("failure-with-seeded-key", "0 API key(s) and 1 authentication failure(s)"),
        ("failure-without-key", "0 API key(s) and 1 authentication failure(s)"),
    ],
)
def test_debug_cleanup_refuses_and_keeps_everything_when_manual_records_exist(
    session_factory: sessionmaker[Session], manual_record: str, message: str
) -> None:
    investigation_id, _ = queue_debug_investigation(session_factory)
    customer_id = _debug_customer_id(session_factory)
    assert customer_id is not None
    seed_api_authentication_data(session_factory)
    with session_factory.begin() as session:
        if manual_record == "key":
            manual: ApiKey | AuthenticationFailure = ApiKey(
                customer_id=customer_id, name="Manual", key_prefix="ak_manual", scopes=[]
            )
        else:
            key_id = seeded_key_id(customer_id, "nightly-etl")
            manual = AuthenticationFailure(
                customer_id=customer_id,
                api_key_id=key_id if manual_record == "failure-with-seeded-key" else None,
                reason="revoked_key",
                endpoint="GET /v1/manual",
                occurred_at=datetime.now(UTC),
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
        assert session.get(Engineer, DEBUG_ENGINEER_ID) is not None
    assert _debug_customer_id(session_factory) == customer_id
    extra_keys = 1 if manual_record == "key" else 0
    assert _count(session_factory, ApiKey, customer_id) == len(KEYS) + extra_keys
    assert _count(session_factory, AuthenticationFailure, customer_id) == (
        len(FAILURES) + 1 - extra_keys
    )

    # Once the manual record is gone, cleanup deletes the seeded records with the customer.
    with session_factory.begin() as session:
        session.execute(delete(manual_type).where(manual_type.id == manual_id))
    assert delete_debug_data(session_factory) == 1
    assert _debug_customer_id(session_factory) is None
    assert _count(session_factory, ApiKey, customer_id) == 0
    assert _count(session_factory, AuthenticationFailure, customer_id) == 0
