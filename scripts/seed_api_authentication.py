"""Seed synthetic API authentication data for existing local customers.

Development only. This script lives outside the application package and is
never part of a deployment. It refuses to run unless every database destination is
on this machine; see ``local_database.py``.

For each synthetic customer that exists, ``CUST-1001`` (see the customer
access steps in docs/local-development.md) and ``DEBUG-1001`` (see ``debug_investigation.py``), it
writes API keys and authentication failures that cover the diagnostic
scenarios of ``get_api_authentication_diagnostics``: a revoked key an
integration still uses, an expired key, a key without a required scope,
requests with an unknown key or without credentials, and a failure older than
the diagnostics period. The records are defined in
``data/seeds/api_authentication.json``. Customers that do not exist are
skipped; the script never creates customers.

The script is repeatable. Seeded API keys and authentication failures have
fixed IDs derived from their customer and are updated in place, so running it
again creates no duplicates, and records the script did not create are never
changed. Times are relative to the database clock when the script runs, so the
data stays within the diagnostics period.

Usage::

    uv run --env-file .env python scripts/seed_api_authentication.py
"""

import json
import logging
import sys
import uuid
from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from pathlib import Path

from debug_investigation import DEBUG_CUSTOMER_REFERENCE
from local_database import enforce_local_database
from seed_records import (
    check_fields,
    duration,
    optional_duration,
    record_name,
    strings,
    value,
)
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.models import (
    ApiKey,
    AuthenticationFailure,
    AuthenticationFailureReason,
)
from agentic_technical_intelligence.customers.accounts import find_customer_id
from agentic_technical_intelligence.database import get_engine, get_session_factory
from agentic_technical_intelligence.logging_config import configure_logging

logger = logging.getLogger("agentic_technical_intelligence.seed_api_authentication")

CUSTOMER_REFERENCES = ("CUST-1001", DEBUG_CUSTOMER_REFERENCE)
# Derives each seeded record's fixed ID from its customer and slug.
SEED_ID_NAMESPACE = uuid.UUID("5e1f0d2a-7b6c-4c1e-9a8f-3d2b1c0e4f5a")
SEED_FILE = Path(__file__).resolve().parents[1] / "data" / "seeds" / "api_authentication.json"


@dataclass(frozen=True)
class SeedKey:
    """A synthetic API key; times are relative to when the script runs.

    ``slug`` identifies the key among a customer's seeded keys, and
    ``environment`` is the ``live`` or ``test`` part of its display prefix.
    """

    slug: str
    name: str
    environment: str
    scopes: tuple[str, ...]
    created_ago: timedelta
    last_used_ago: timedelta | None = None
    expires_ago: timedelta | None = None
    revoked_ago: timedelta | None = None


@dataclass(frozen=True)
class SeedFailure:
    """A synthetic authentication failure; times are relative to when the script runs.

    ``slug`` identifies the failure among a customer's seeded failures, and
    ``key_slug`` the seeded key the request presented, if any.
    """

    slug: str
    key_slug: str | None
    reason: AuthenticationFailureReason
    endpoint: str
    occurred_ago: timedelta


def parse_key(record: object, index: int) -> SeedKey:
    """Return an API key read from a decoded seed record.

    ``index`` names the record in error messages if it has no slug.

    Raises:
        ValueError: If the record has an unexpected or missing field or an invalid value.
    """
    name = record_name(record, "API key", "slug", index)
    record = check_fields(record, {f.name for f in fields(SeedKey)}, name)
    return SeedKey(
        slug=value(record, "slug", str, name),
        name=value(record, "name", str, name),
        environment=value(record, "environment", str, name),
        scopes=strings(record, "scopes", name),
        created_ago=duration(record, "created_ago", name),
        last_used_ago=optional_duration(record, "last_used_ago", name),
        expires_ago=optional_duration(record, "expires_ago", name),
        revoked_ago=optional_duration(record, "revoked_ago", name),
    )


def parse_failure(record: object, index: int) -> SeedFailure:
    """Return an authentication failure read from a decoded seed record.

    ``index`` names the record in error messages if it has no slug.

    Raises:
        ValueError: If the record has an unexpected or missing field or an invalid value.
    """
    name = record_name(record, "authentication failure", "slug", index)
    record = check_fields(record, {f.name for f in fields(SeedFailure)}, name)
    return SeedFailure(
        slug=value(record, "slug", str, name),
        key_slug=value(record, "key_slug", str, name, nullable=True),
        reason=AuthenticationFailureReason(value(record, "reason", str, name)),
        endpoint=value(record, "endpoint", str, name),
        occurred_ago=duration(record, "occurred_ago", name),
    )


def load_seed_data(path: Path = SEED_FILE) -> tuple[tuple[SeedKey, ...], tuple[SeedFailure, ...]]:
    """Load the synthetic API keys and authentication failures from a seed file.

    Times are durations before the script runs, written as ``timedelta``
    keyword arguments. A record's optional ``note`` describes its scenario and
    is not stored.

    Args:
        path: The JSON seed file.

    Returns:
        The API keys and the authentication failures.

    Raises:
        ValueError: If a record has an unexpected or missing field or a value of
            the wrong type, a slug is repeated, a failure names a key the file
            does not define, or a status or reason is not valid.
    """
    file_name = f"seed file {path}"
    data = check_fields(
        json.loads(path.read_text()), {"api_keys", "authentication_failures"}, file_name
    )
    keys = tuple(
        parse_key(record, index)
        for index, record in enumerate(value(data, "api_keys", list, file_name))
    )
    failures = tuple(
        parse_failure(record, index)
        for index, record in enumerate(value(data, "authentication_failures", list, file_name))
    )
    key_slugs = {key.slug for key in keys}
    if len(key_slugs) < len(keys) or len({f.slug for f in failures}) < len(failures):
        raise ValueError(f"Seed slugs must be unique: {path}")
    unknown = {f.key_slug for f in failures if f.key_slug is not None} - key_slugs
    if unknown:
        raise ValueError(f"Authentication failures name unknown API keys: {sorted(unknown)}")
    return keys, failures


KEYS, FAILURES = load_seed_data()


def seeded_key_id(customer_id: uuid.UUID, slug: str) -> uuid.UUID:
    """Return the fixed ID of a customer's seeded API key."""
    return uuid.uuid5(SEED_ID_NAMESPACE, f"{customer_id}:key:{slug}")


def seeded_failure_id(customer_id: uuid.UUID, slug: str) -> uuid.UUID:
    """Return the fixed ID of a customer's seeded authentication failure."""
    return uuid.uuid5(SEED_ID_NAMESPACE, f"{customer_id}:failure:{slug}")


def seeded_record_ids(customer_id: uuid.UUID) -> tuple[set[uuid.UUID], set[uuid.UUID]]:
    """Return the fixed IDs of a customer's seeded API keys and authentication failures."""
    key_ids = {seeded_key_id(customer_id, key.slug) for key in KEYS}
    failure_ids = {seeded_failure_id(customer_id, failure.slug) for failure in FAILURES}
    return key_ids, failure_ids


def _ago(now: datetime, delta: timedelta | None) -> datetime | None:
    return None if delta is None else now - delta


def _upsert_keys(session: Session, customer_id: uuid.UUID, now: datetime) -> dict[str, uuid.UUID]:
    key_ids = {}
    for key in KEYS:
        key_id = seeded_key_id(customer_id, key.slug)
        values = {
            "customer_id": customer_id,
            "name": key.name,
            # Not a key value: a display prefix, made unique per customer from the fixed ID.
            "key_prefix": f"ak_{key.environment}_{key_id.hex[:6]}",
            "scopes": list(key.scopes),
            "created_at": now - key.created_ago,
            "expires_at": _ago(now, key.expires_ago),
            "revoked_at": _ago(now, key.revoked_ago),
            "last_used_at": _ago(now, key.last_used_ago),
        }
        statement = insert(ApiKey).values(id=key_id, **values)
        session.execute(statement.on_conflict_do_update(index_elements=[ApiKey.id], set_=values))
        key_ids[key.slug] = key_id
    return key_ids


def _upsert_failures(
    session: Session, customer_id: uuid.UUID, key_ids: dict[str, uuid.UUID], now: datetime
) -> None:
    for failure in FAILURES:
        values = {
            "customer_id": customer_id,
            "api_key_id": None if failure.key_slug is None else key_ids[failure.key_slug],
            "reason": failure.reason.value,
            "endpoint": failure.endpoint,
            "occurred_at": now - failure.occurred_ago,
        }
        statement = insert(AuthenticationFailure).values(
            id=seeded_failure_id(customer_id, failure.slug), **values
        )
        session.execute(
            statement.on_conflict_do_update(index_elements=[AuthenticationFailure.id], set_=values)
        )


def seed_api_authentication_data(session_factory: sessionmaker[Session]) -> list[str]:
    """Write the synthetic API authentication data for each existing synthetic customer.

    Runs in one transaction. Seeded keys and failures are inserted, or updated
    in place by their fixed IDs, so repeated runs leave the same records.
    Records the script did not create are kept unchanged.

    Args:
        session_factory: Creates the session for the transaction.

    Returns:
        The references of the customers that were seeded.
    """
    seeded = []
    with session_factory.begin() as session:
        now = session.execute(select(func.now())).scalar_one()
        for reference in CUSTOMER_REFERENCES:
            customer_id = find_customer_id(session, reference)
            if customer_id is None:
                logger.info("Customer skipped: reason=not found customer_reference=%s", reference)
                continue
            key_ids = _upsert_keys(session, customer_id, now)
            _upsert_failures(session, customer_id, key_ids, now)
            seeded.append(reference)
    for reference in seeded:
        logger.info(
            "API authentication data seeded: customer_reference=%s api_keys=%d failures=%d",
            reference,
            len(KEYS),
            len(FAILURES),
        )
    return seeded


def main() -> int:
    """Seed the data and return the exit code: ``1`` if no synthetic customer exists."""
    configure_logging()
    enforce_local_database(get_engine())
    if not seed_api_authentication_data(get_session_factory()):
        logger.error(
            "No synthetic customer found: create one of %s first; see docs/local-development.md.",
            ", ".join(CUSTOMER_REFERENCES),
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
