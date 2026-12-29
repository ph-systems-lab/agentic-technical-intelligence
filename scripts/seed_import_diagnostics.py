"""Seed synthetic integration and import job data for existing local customers.

Development only. This script lives outside the application package and is
never part of a deployment. It refuses to run unless every database destination is
on this machine; see ``local_database.py``.

For each synthetic customer that exists, ``CUST-1001`` (see the customer
access steps in docs/local-development.md) and ``DEBUG-1001`` (see ``debug_investigation.py``), it
writes integrations and import jobs that cover the diagnostic scenarios of
``get_import_diagnostics``: a nightly SFTP import failing after its file's
columns changed, a disconnected CRM integration whose imports fail to
authenticate, a paused integration, an uploaded file with rejected rows, a
running import, and a failure older than the diagnostics period. The records
are defined in ``data/seeds/import_diagnostics.json``. Customers that do not
exist are skipped; the script never creates customers.

The script is repeatable. Seeded integrations and import jobs have fixed IDs
derived from their customer and are updated in place, so running it again
creates no duplicates, and records the script did not create are never
changed. Times are relative to the database clock when the script runs, so the
data stays within the diagnostics period.

Usage::

    uv run --env-file .env python scripts/seed_import_diagnostics.py
"""

import json
import logging
import sys
import uuid
from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from debug_investigation import DEBUG_CUSTOMER_REFERENCE
from local_database import enforce_local_database
from seed_records import (
    check_fields,
    duration,
    optional_duration,
    record_name,
    value,
)
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.models import (
    ImportFailureReason,
    ImportJob,
    ImportStatus,
    Integration,
    IntegrationStatus,
)
from agentic_technical_intelligence.customers.accounts import find_customer_id
from agentic_technical_intelligence.database import get_engine, get_session_factory
from agentic_technical_intelligence.logging_config import configure_logging

logger = logging.getLogger("agentic_technical_intelligence.seed_import_diagnostics")

CUSTOMER_REFERENCES = ("CUST-1001", DEBUG_CUSTOMER_REFERENCE)
# Derives each seeded record's fixed ID from its customer and slug.
SEED_ID_NAMESPACE = uuid.UUID("8c3e6f1a-2d4b-4a7e-b5c9-0f1e2d3c4b5a")
SEED_FILE = Path(__file__).resolve().parents[1] / "data" / "seeds" / "import_diagnostics.json"


@dataclass(frozen=True)
class SeedIntegration:
    """A synthetic integration; ``slug`` identifies it among a customer's seeded integrations."""

    slug: str
    name: str
    provider: str
    status: IntegrationStatus
    created_ago: timedelta


@dataclass(frozen=True)
class SeedImport:
    """A synthetic import job; times are relative to when the script runs.

    ``slug`` identifies the import among a customer's seeded imports, and
    ``integration_slug`` the seeded integration that ran it, or ``None`` for an
    uploaded file. An import runs for ``duration``, or is still running if that
    is ``None``.
    """

    slug: str
    integration_slug: str | None
    source: str
    status: ImportStatus
    created_ago: timedelta
    duration: timedelta | None
    rows: tuple[int, int, int] | None = None
    failure_reason: ImportFailureReason | None = None
    error_summary: str | None = None


def parse_integration(record: object, index: int) -> SeedIntegration:
    """Return an integration read from a decoded seed record.

    ``index`` names the record in error messages if it has no slug.

    Raises:
        ValueError: If the record has an unexpected or missing field or an invalid value.
    """
    name = record_name(record, "integration", "slug", index)
    record = check_fields(record, {f.name for f in fields(SeedIntegration)}, name)
    return SeedIntegration(
        slug=value(record, "slug", str, name),
        name=value(record, "name", str, name),
        provider=value(record, "provider", str, name),
        status=IntegrationStatus(value(record, "status", str, name)),
        created_ago=duration(record, "created_ago", name),
    )


def _rows(record: dict[str, Any], name: str) -> tuple[int, int, int] | None:
    rows = value(record, "rows", dict, name, nullable=True)
    if rows is None:
        return None
    rows_name = f"rows of {name}"
    check_fields(rows, {"total", "imported", "rejected"}, rows_name)
    return (
        value(rows, "total", int, rows_name),
        value(rows, "imported", int, rows_name),
        value(rows, "rejected", int, rows_name),
    )


def parse_import(record: object, index: int) -> SeedImport:
    """Return an import job read from a decoded seed record.

    ``index`` names the record in error messages if it has no slug.

    Raises:
        ValueError: If the record has an unexpected or missing field or an invalid value.
    """
    name = record_name(record, "import job", "slug", index)
    record = check_fields(record, {f.name for f in fields(SeedImport)}, name)
    failure_reason = value(record, "failure_reason", str, name, nullable=True)
    return SeedImport(
        slug=value(record, "slug", str, name),
        integration_slug=value(record, "integration_slug", str, name, nullable=True),
        source=value(record, "source", str, name),
        status=ImportStatus(value(record, "status", str, name)),
        created_ago=duration(record, "created_ago", name),
        duration=optional_duration(record, "duration", name),
        rows=_rows(record, name),
        failure_reason=None if failure_reason is None else ImportFailureReason(failure_reason),
        error_summary=value(record, "error_summary", str, name, nullable=True),
    )


def load_seed_data(
    path: Path = SEED_FILE,
) -> tuple[tuple[SeedIntegration, ...], tuple[SeedImport, ...]]:
    """Load the synthetic integrations and import jobs from a seed file.

    Times are durations before the script runs, written as ``timedelta``
    keyword arguments. A record's optional ``note`` describes its scenario and
    is not stored.

    Args:
        path: The JSON seed file.

    Returns:
        The integrations and the import jobs.

    Raises:
        ValueError: If a record has an unexpected or missing field or a value of
            the wrong type, a slug is repeated, an import names an integration the
            file does not define, or a status or reason is not valid.
    """
    file_name = f"seed file {path}"
    data = check_fields(json.loads(path.read_text()), {"integrations", "import_jobs"}, file_name)
    integrations = tuple(
        parse_integration(record, index)
        for index, record in enumerate(value(data, "integrations", list, file_name))
    )
    imports = tuple(
        parse_import(record, index)
        for index, record in enumerate(value(data, "import_jobs", list, file_name))
    )
    integration_slugs = {integration.slug for integration in integrations}
    if len(integration_slugs) < len(integrations) or len({j.slug for j in imports}) < len(imports):
        raise ValueError(f"Seed slugs must be unique: {path}")
    unknown = {job.integration_slug for job in imports if job.integration_slug} - integration_slugs
    if unknown:
        raise ValueError(f"Import jobs name unknown integrations: {sorted(unknown)}")
    return integrations, imports


INTEGRATIONS, IMPORTS = load_seed_data()


def seeded_integration_id(customer_id: uuid.UUID, slug: str) -> uuid.UUID:
    """Return the fixed ID of a customer's seeded integration."""
    return uuid.uuid5(SEED_ID_NAMESPACE, f"{customer_id}:integration:{slug}")


def seeded_import_id(customer_id: uuid.UUID, slug: str) -> uuid.UUID:
    """Return the fixed ID of a customer's seeded import job."""
    return uuid.uuid5(SEED_ID_NAMESPACE, f"{customer_id}:import:{slug}")


def seeded_record_ids(customer_id: uuid.UUID) -> tuple[set[uuid.UUID], set[uuid.UUID]]:
    """Return the fixed IDs of a customer's seeded integrations and import jobs."""
    integration_ids = {seeded_integration_id(customer_id, i.slug) for i in INTEGRATIONS}
    import_ids = {seeded_import_id(customer_id, job.slug) for job in IMPORTS}
    return integration_ids, import_ids


def _upsert_integrations(
    session: Session, customer_id: uuid.UUID, now: datetime
) -> dict[str, uuid.UUID]:
    integration_ids = {}
    for integration in INTEGRATIONS:
        integration_id = seeded_integration_id(customer_id, integration.slug)
        values = {
            "customer_id": customer_id,
            "name": integration.name,
            "provider": integration.provider,
            "status": integration.status.value,
            "created_at": now - integration.created_ago,
        }
        statement = insert(Integration).values(id=integration_id, **values)
        session.execute(
            statement.on_conflict_do_update(index_elements=[Integration.id], set_=values)
        )
        integration_ids[integration.slug] = integration_id
    return integration_ids


def _import_values(
    job: SeedImport, customer_id: uuid.UUID, integration_ids: dict[str, uuid.UUID], now: datetime
) -> dict[str, object]:
    created_at = now - job.created_ago
    # Imports start a few seconds after they are queued.
    started_at = created_at + timedelta(seconds=5)
    rows_total, rows_imported, rows_rejected = job.rows or (None, None, None)
    return {
        "customer_id": customer_id,
        "integration_id": None
        if job.integration_slug is None
        else integration_ids[job.integration_slug],
        "source": job.source,
        "status": job.status.value,
        "failure_reason": None if job.failure_reason is None else job.failure_reason.value,
        "error_summary": job.error_summary,
        "rows_total": rows_total,
        "rows_imported": rows_imported,
        "rows_rejected": rows_rejected,
        "created_at": created_at,
        "started_at": started_at,
        "finished_at": None if job.duration is None else started_at + job.duration,
    }


def _upsert_imports(
    session: Session, customer_id: uuid.UUID, integration_ids: dict[str, uuid.UUID], now: datetime
) -> None:
    for job in IMPORTS:
        values = _import_values(job, customer_id, integration_ids, now)
        statement = insert(ImportJob).values(id=seeded_import_id(customer_id, job.slug), **values)
        session.execute(statement.on_conflict_do_update(index_elements=[ImportJob.id], set_=values))


def seed_import_diagnostics_data(session_factory: sessionmaker[Session]) -> list[str]:
    """Write the synthetic integration and import data for each existing synthetic customer.

    Runs in one transaction. Seeded integrations and imports are inserted, or
    updated in place by their fixed IDs, so repeated runs leave the same
    records. Records the script did not create are kept unchanged.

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
            integration_ids = _upsert_integrations(session, customer_id, now)
            _upsert_imports(session, customer_id, integration_ids, now)
            seeded.append(reference)
    for reference in seeded:
        logger.info(
            "Import diagnostics data seeded: customer_reference=%s integrations=%d imports=%d",
            reference,
            len(INTEGRATIONS),
            len(IMPORTS),
        )
    return seeded


def main() -> int:
    """Seed the data and return the exit code: ``1`` if no synthetic customer exists."""
    configure_logging()
    enforce_local_database(get_engine())
    if not seed_import_diagnostics_data(get_session_factory()):
        logger.error(
            "No synthetic customer found: create one of %s first; see docs/local-development.md.",
            ", ".join(CUSTOMER_REFERENCES),
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
