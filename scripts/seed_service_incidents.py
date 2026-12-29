"""Seed synthetic service incidents relevant to existing local customers.

Development only. This script lives outside the application package and is
never part of a deployment. It refuses to run unless every database destination is
on this machine; see ``local_database.py``.

It writes incidents that cover the scenarios of ``get_service_incidents``: an
ongoing dashboard incident that affects only some customers, linked to each
synthetic customer that exists, ``CUST-1001`` (see the customer access
steps in docs/local-development.md) and ``DEBUG-1001`` (see ``debug_investigation.py``); an ongoing
reporting incident in monitoring that affects all customers; an API
authentication incident resolved three days ago; and an import incident
resolved before the lookup period. The records are defined in
``data/seeds/service_incidents.json``. Customers that do not exist are
skipped; the script never creates customers.

The script is repeatable. Seeded incidents and updates have fixed IDs and are
updated in place, so running it again creates no duplicates, and records the
script did not create are never changed. Times are relative to the database
clock when the script runs. Seeded incident references start with
``INC-90``.

Usage::

    uv run --env-file .env python scripts/seed_service_incidents.py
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

from agentic_technical_intelligence.customers.accounts import find_customer_id
from agentic_technical_intelligence.database import get_engine, get_session_factory
from agentic_technical_intelligence.incidents.models import (
    Incident,
    IncidentCustomer,
    IncidentImpact,
    IncidentService,
    IncidentStatus,
    IncidentUpdate,
    Service,
)
from agentic_technical_intelligence.logging_config import configure_logging

logger = logging.getLogger("agentic_technical_intelligence.seed_service_incidents")

CUSTOMER_REFERENCES = ("CUST-1001", DEBUG_CUSTOMER_REFERENCE)
# Derives each seeded record's fixed ID from its slug.
SEED_ID_NAMESPACE = uuid.UUID("4f9d2c1b-7a3e-4b8d-9c6f-1e2a3b4c5d6e")
SEED_FILE = Path(__file__).resolve().parents[1] / "data" / "seeds" / "service_incidents.json"


@dataclass(frozen=True)
class SeedUpdate:
    """A synthetic status update, posted ``posted_ago`` before the script runs."""

    status: IncidentStatus
    posted_ago: timedelta
    message: str


@dataclass(frozen=True)
class SeedIncident:
    """A synthetic incident; times are relative to when the script runs.

    ``slug`` identifies the incident among the seeded ones. A resolved incident
    was resolved ``resolved_ago`` before the script runs. An incident that does
    not affect all customers affects the synthetic customers.
    """

    slug: str
    reference: str
    title: str
    status: IncidentStatus
    impact: IncidentImpact
    services: tuple[Service, ...]
    affects_all_customers: bool
    summary: str
    started_ago: timedelta
    updates: tuple[SeedUpdate, ...]
    resolved_ago: timedelta | None = None


def _update(record: object, name: str) -> SeedUpdate:
    record = check_fields(record, {f.name for f in fields(SeedUpdate)}, name)
    return SeedUpdate(
        status=IncidentStatus(value(record, "status", str, name)),
        posted_ago=duration(record, "posted_ago", name),
        message=value(record, "message", str, name),
    )


def parse_incident(record: object, index: int) -> SeedIncident:
    """Return an incident and its status updates read from a decoded seed record.

    ``index`` names the record in error messages if it has no slug.

    Raises:
        ValueError: If the record has an unexpected or missing field or an invalid value.
    """
    name = record_name(record, "incident", "slug", index)
    record = check_fields(record, {f.name for f in fields(SeedIncident)}, name)
    return SeedIncident(
        slug=value(record, "slug", str, name),
        reference=value(record, "reference", str, name),
        title=value(record, "title", str, name),
        status=IncidentStatus(value(record, "status", str, name)),
        impact=IncidentImpact(value(record, "impact", str, name)),
        services=tuple(Service(service) for service in strings(record, "services", name)),
        affects_all_customers=value(record, "affects_all_customers", bool, name),
        summary=value(record, "summary", str, name),
        started_ago=duration(record, "started_ago", name),
        updates=tuple(
            _update(update, f"update {update_index} of {name}")
            for update_index, update in enumerate(value(record, "updates", list, name))
        ),
        resolved_ago=optional_duration(record, "resolved_ago", name),
    )


def load_seed_data(path: Path = SEED_FILE) -> tuple[SeedIncident, ...]:
    """Load the synthetic incidents and their status updates from a seed file.

    Times are durations before the script runs, written as ``timedelta``
    keyword arguments. A record's optional ``note`` describes its scenario and
    is not stored.

    Args:
        path: The JSON seed file.

    Returns:
        The incidents, each with its status updates in the order they were posted.

    Raises:
        ValueError: If a record has an unexpected or missing field or a value of
            the wrong type, a slug or reference is repeated, or a status, impact,
            or service is not valid.
    """
    file_name = f"seed file {path}"
    data = check_fields(json.loads(path.read_text()), {"incidents"}, file_name)
    incidents = tuple(
        parse_incident(record, index)
        for index, record in enumerate(value(data, "incidents", list, file_name))
    )
    for field in ("slug", "reference"):
        if len({getattr(incident, field) for incident in incidents}) < len(incidents):
            raise ValueError(f"Incident {field}s must be unique: {path}")
    return incidents


INCIDENTS = load_seed_data()


def seeded_incident_id(slug: str) -> uuid.UUID:
    """Return the fixed ID of a seeded incident."""
    return uuid.uuid5(SEED_ID_NAMESPACE, f"incident:{slug}")


def seeded_update_id(slug: str, index: int) -> uuid.UUID:
    """Return the fixed ID of a seeded incident's ``index``-th update."""
    return uuid.uuid5(SEED_ID_NAMESPACE, f"incident:{slug}:update:{index}")


def seeded_incident_ids() -> set[uuid.UUID]:
    """Return the fixed IDs of the seeded incidents."""
    return {seeded_incident_id(incident.slug) for incident in INCIDENTS}


def _upsert_incident(session: Session, incident: SeedIncident, now: datetime) -> uuid.UUID:
    incident_id = seeded_incident_id(incident.slug)
    values = {
        "reference": incident.reference,
        "title": incident.title,
        "status": incident.status.value,
        "impact": incident.impact.value,
        "summary": incident.summary,
        "affects_all_customers": incident.affects_all_customers,
        "started_at": now - incident.started_ago,
        "resolved_at": None if incident.resolved_ago is None else now - incident.resolved_ago,
    }
    statement = insert(Incident).values(id=incident_id, **values)
    session.execute(statement.on_conflict_do_update(index_elements=[Incident.id], set_=values))
    for service in incident.services:
        session.execute(
            insert(IncidentService)
            .values(incident_id=incident_id, service=service.value)
            .on_conflict_do_nothing()
        )
    for index, update in enumerate(incident.updates):
        values = {
            "incident_id": incident_id,
            "status": update.status.value,
            "message": update.message,
            "posted_at": now - update.posted_ago,
        }
        statement = insert(IncidentUpdate).values(
            id=seeded_update_id(incident.slug, index), **values
        )
        session.execute(
            statement.on_conflict_do_update(index_elements=[IncidentUpdate.id], set_=values)
        )
    return incident_id


def seed_service_incident_data(session_factory: sessionmaker[Session]) -> list[str]:
    """Write the synthetic incidents, linked to each existing synthetic customer.

    Runs in one transaction. Nothing is written if no synthetic customer exists.
    Seeded records are inserted, or updated in place by their fixed IDs, so
    repeated runs leave the same records. Records the script did not create
    are kept unchanged.

    Args:
        session_factory: Creates the session for the transaction.

    Returns:
        The references of the synthetic customers the incidents were seeded for.
    """
    with session_factory.begin() as session:
        customers = {
            reference: customer_id
            for reference in CUSTOMER_REFERENCES
            if (customer_id := find_customer_id(session, reference)) is not None
        }
        for reference in CUSTOMER_REFERENCES:
            if reference not in customers:
                logger.info("Customer skipped: reason=not found customer_reference=%s", reference)
        if not customers:
            return []
        now = session.execute(select(func.now())).scalar_one()
        for incident in INCIDENTS:
            incident_id = _upsert_incident(session, incident, now)
            if incident.affects_all_customers:
                continue
            for customer_id in customers.values():
                session.execute(
                    insert(IncidentCustomer)
                    .values(incident_id=incident_id, customer_id=customer_id)
                    .on_conflict_do_nothing()
                )
    logger.info(
        "Service incident data seeded: incidents=%d customer_references=%s",
        len(INCIDENTS),
        ",".join(customers),
    )
    return list(customers)


def main() -> int:
    """Seed the data and return the exit code: ``1`` if no synthetic customer exists."""
    configure_logging()
    enforce_local_database(get_engine())
    if not seed_service_incident_data(get_session_factory()):
        logger.error(
            "No synthetic customer found: create one of %s first; see docs/local-development.md.",
            ", ".join(CUSTOMER_REFERENCES),
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
