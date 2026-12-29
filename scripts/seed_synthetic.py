"""Seed the synthetic operational dataset in ``data/synthetic/``.

Development only. This script lives outside the application package and is
never part of a deployment. ``run_local.sh`` runs it at every local start, after
the demo seed scripts, and it can also be run on its own. It refuses to run
unless every database destination is on this machine; see ``local_database.py``.

It creates eleven fictional customers, ``CUST-2001`` to ``CUST-2011``, with
several months of API keys, authentication failures, integrations, import jobs,
and service incidents, including records older than the diagnostics periods.
The investigation scenarios these records support are described in
``data/synthetic/ground_truth/``, which this script never reads: expected
answers stay out of the database and away from the investigation agent.

It then assigns the synthetic customers to the demo engineers listed in
``data/synthetic/customers.json``. Assignments are only added, never removed.
``seed_demo_engineers.py`` resets its engineers' assignments, so run this
script after it, and again whenever it runs, as ``run_local.sh`` does. Demo
engineers that do not exist yet are skipped.

The script is repeatable. Every record it writes has a fixed ID derived from a
namespace of its own and is updated in place, so running it again creates no
duplicates. Records it did not create are never changed or deleted: it refuses
to write anything if a customer or incident with one of its references already
exists with a different ID. Times are relative to the database clock at the
start of its transaction, so the simulated timeline moves forward with each
run.

Usage::

    uv run --env-file .env python scripts/seed_synthetic.py
"""

import json
import logging
import sys
import uuid
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from local_database import enforce_local_database
from seed_api_authentication import SeedFailure, SeedKey, parse_failure, parse_key
from seed_demo_engineers import DEMO_ISSUER, ENGINEERS
from seed_import_diagnostics import SeedImport, SeedIntegration, parse_import, parse_integration
from seed_records import check_fields, duration, record_name, strings, value
from seed_service_incidents import SeedIncident, parse_incident
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.models import (
    ApiKey,
    AuthenticationFailure,
    ImportJob,
    Integration,
)
from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.database import Base, get_engine, get_session_factory
from agentic_technical_intelligence.demo.data_origin import (
    SYNTHETIC_SEED_ID_NAMESPACE,
    synthetic_customer_id,
)
from agentic_technical_intelligence.identity.models import CustomerAccessAssignment, Engineer
from agentic_technical_intelligence.incidents.models import (
    Incident,
    IncidentCustomer,
    IncidentService,
    IncidentUpdate,
)
from agentic_technical_intelligence.logging_config import configure_logging

logger = logging.getLogger("agentic_technical_intelligence.seed_synthetic")

# Derives each record's fixed ID; distinct from the namespaces of the demo seed scripts. The
# application recognizes synthetic customers by it; see ``demo.data_origin``.
SEED_ID_NAMESPACE = SYNTHETIC_SEED_ID_NAMESPACE
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic"
DEMO_SUBJECTS = {engineer.username: engineer.subject for engineer in ENGINEERS}


class SyntheticSeedRefusedError(Exception):
    """Raised, before anything is written, when seeding would change records it did not create."""


@dataclass(frozen=True)
class SyntheticCustomer:
    """A fictional customer, created ``created_ago`` before the script runs."""

    reference: str
    name: str
    created_ago: timedelta


@dataclass(frozen=True)
class EngineerAccess:
    """Synthetic customers to assign to a demo engineer, identified by demo realm username."""

    username: str
    customer_references: tuple[str, ...]


@dataclass(frozen=True)
class ScopedIncident:
    """An incident and the customers it affects; none if it affects all customers."""

    incident: SeedIncident
    affected_customer_references: tuple[str, ...]


@dataclass(frozen=True)
class SyntheticDataset:
    """The synthetic records; each customer record is paired with its customer reference."""

    customers: tuple[SyntheticCustomer, ...]
    engineer_access: tuple[EngineerAccess, ...]
    api_keys: tuple[tuple[str, SeedKey], ...]
    failures: tuple[tuple[str, SeedFailure], ...]
    integrations: tuple[tuple[str, SeedIntegration], ...]
    imports: tuple[tuple[str, SeedImport], ...]
    incidents: tuple[ScopedIncident, ...]


def _customer(record: object, index: int) -> SyntheticCustomer:
    name = record_name(record, "customer", "reference", index)
    record = check_fields(record, {"reference", "name", "created_ago"}, name)
    return SyntheticCustomer(
        reference=value(record, "reference", str, name),
        name=value(record, "name", str, name),
        created_ago=duration(record, "created_ago", name),
    )


def _engineer_access(record: object, index: int) -> EngineerAccess:
    name = record_name(record, "engineer access", "engineer_username", index)
    record = check_fields(record, {"engineer_username", "customer_references"}, name)
    return EngineerAccess(
        username=value(record, "engineer_username", str, name),
        customer_references=strings(record, "customer_references", name),
    )


def _split_field(record: object, field: str, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a record and the record without ``field``, for parsing by a demo seed parser."""
    if not isinstance(record, dict):
        raise ValueError(f"{name} must be an object")
    return record, {key: item for key, item in record.items() if key != field}


def _customer_records[T](
    records: list[Any], kind: str, parse: Callable[[object, int], T]
) -> tuple[tuple[str, T], ...]:
    parsed = []
    for index, record in enumerate(records):
        name = record_name(record, kind, "slug", index)
        record, rest = _split_field(record, "customer_reference", name)
        parsed.append((value(record, "customer_reference", str, name), parse(rest, index)))
    return tuple(parsed)


def _scoped_incident(record: object, index: int) -> ScopedIncident:
    name = record_name(record, "incident", "slug", index)
    record, rest = _split_field(record, "affected_customer_references", name)
    return ScopedIncident(
        incident=parse_incident(rest, index),
        affected_customer_references=strings(record, "affected_customer_references", name),
    )


def _check_unique(kind: str, identifiers: Iterable[object]) -> None:
    duplicates = [item for item, count in Counter(identifiers).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate {kind}: {sorted(map(str, duplicates))}")


def _check_known(kind: str, names: Iterable[object], known: set[Any]) -> None:
    unknown = set(names) - known - {None}
    if unknown:
        raise ValueError(f"Unknown {kind}: {sorted(map(str, unknown))}")


def _check_customer_records(dataset: SyntheticDataset) -> None:
    references = {customer.reference for customer in dataset.customers}
    record_sets = [dataset.api_keys, dataset.failures, dataset.integrations, dataset.imports]
    for kind, records in zip(
        ("API key", "authentication failure", "integration", "import job"), record_sets, strict=True
    ):
        _check_unique(f"{kind} slugs", ((ref, record.slug) for ref, record in records))
        _check_known(f"customers of {kind}s", (ref for ref, _ in records), references)
    keys = {(ref, key.slug) for ref, key in dataset.api_keys}
    integrations = {(ref, integration.slug) for ref, integration in dataset.integrations}
    # A key or integration must be its own customer's, as the database's foreign keys require.
    _check_known(
        "API keys of the same customer",
        ((ref, f.key_slug) for ref, f in dataset.failures if f.key_slug is not None),
        keys,
    )
    _check_known(
        "integrations of the same customer",
        ((ref, j.integration_slug) for ref, j in dataset.imports if j.integration_slug is not None),
        integrations,
    )


def _check_access_and_incidents(dataset: SyntheticDataset) -> None:
    references = {customer.reference for customer in dataset.customers}
    _check_unique("customer references", references)
    _check_unique("engineer usernames", (entry.username for entry in dataset.engineer_access))
    _check_known(
        "demo engineers", (e.username for e in dataset.engineer_access), set(DEMO_SUBJECTS)
    )
    for entry in dataset.engineer_access:
        _check_known(f"customers of {entry.username}", entry.customer_references, references)
    incidents = [scoped.incident for scoped in dataset.incidents]
    _check_unique("incident slugs", (incident.slug for incident in incidents))
    _check_unique("incident references", (incident.reference for incident in incidents))
    for scoped in dataset.incidents:
        affected = scoped.affected_customer_references
        if scoped.incident.affects_all_customers == bool(affected):
            raise ValueError(
                f"Incident {scoped.incident.reference} must list affected customers exactly "
                "when it does not affect all customers"
            )
        _check_known(f"customers of {scoped.incident.reference}", affected, references)


def _read(data_dir: Path, file_name: str, fields: set[str]) -> dict[str, Any]:
    path = data_dir / file_name
    return check_fields(json.loads(path.read_text()), fields, f"seed file {path}")


def load_dataset(data_dir: Path = DATA_DIR) -> SyntheticDataset:
    """Load and check the synthetic dataset's operational fixtures.

    Times are durations before the script runs, written as ``timedelta``
    keyword arguments. Ground truth is not read.

    Args:
        data_dir: The directory with the operational fixture files.

    Returns:
        The dataset.

    Raises:
        ValueError: If a record has an unexpected or missing field or an invalid
            value, a slug or reference is repeated, or a record refers to a
            customer, API key, integration, or demo engineer that does not
            exist or belongs to another customer.
    """
    customers = _read(data_dir, "customers.json", {"customers", "additive_engineer_access"})
    auth = _read(data_dir, "api_authentication.json", {"api_keys", "authentication_failures"})
    imports = _read(data_dir, "import_diagnostics.json", {"integrations", "import_jobs"})
    incidents = _read(data_dir, "service_incidents.json", {"incidents"})
    dataset = SyntheticDataset(
        customers=tuple(_customer(r, i) for i, r in enumerate(customers["customers"])),
        engineer_access=tuple(
            _engineer_access(r, i) for i, r in enumerate(customers["additive_engineer_access"])
        ),
        api_keys=_customer_records(auth["api_keys"], "API key", parse_key),
        failures=_customer_records(
            auth["authentication_failures"], "authentication failure", parse_failure
        ),
        integrations=_customer_records(imports["integrations"], "integration", parse_integration),
        imports=_customer_records(imports["import_jobs"], "import job", parse_import),
        incidents=tuple(_scoped_incident(r, i) for i, r in enumerate(incidents["incidents"])),
    )
    _check_access_and_incidents(dataset)
    _check_customer_records(dataset)
    return dataset


DATASET = load_dataset()


def synthetic_record_id(customer_reference: str, kind: str, slug: str) -> uuid.UUID:
    """Return the fixed ID of a customer's synthetic record.

    ``kind`` is ``key``, ``failure``, ``integration``, or ``import``.
    """
    return uuid.uuid5(SEED_ID_NAMESPACE, f"{customer_reference}:{kind}:{slug}")


def synthetic_incident_id(slug: str) -> uuid.UUID:
    """Return the fixed ID of a synthetic incident."""
    return uuid.uuid5(SEED_ID_NAMESPACE, f"incident:{slug}")


def synthetic_update_id(slug: str, index: int) -> uuid.UUID:
    """Return the fixed ID of a synthetic incident's ``index``-th status update."""
    return uuid.uuid5(SEED_ID_NAMESPACE, f"incident:{slug}:update:{index}")


def _ago(now: datetime, delta: timedelta | None) -> datetime | None:
    return None if delta is None else now - delta


def _upsert(session: Session, model: type[Base], record_id: uuid.UUID, values: dict) -> None:
    statement = insert(model).values(id=record_id, **values)
    session.execute(statement.on_conflict_do_update(index_elements=["id"], set_=values))


def _refuse_unowned_records(session: Session, dataset: SyntheticDataset) -> None:
    """Refuse customers and incidents that have a synthetic reference but another ID."""
    customer_rows = session.execute(
        select(Customer.reference, Customer.id).where(
            Customer.reference.in_([customer.reference for customer in dataset.customers])
        )
    )
    conflicts = [ref for ref, row_id in customer_rows if row_id != synthetic_customer_id(ref)]
    slugs = {scoped.incident.reference: scoped.incident.slug for scoped in dataset.incidents}
    incident_rows = session.execute(
        select(Incident.reference, Incident.id).where(Incident.reference.in_(slugs))
    )
    conflicts += [
        ref for ref, row_id in incident_rows if row_id != synthetic_incident_id(slugs[ref])
    ]
    if conflicts:
        raise SyntheticSeedRefusedError(
            f"Records with synthetic references were not created by this script: "
            f"{', '.join(sorted(conflicts))}. Nothing was written."
        )


def _upsert_customers(session: Session, dataset: SyntheticDataset, now: datetime) -> None:
    for customer in dataset.customers:
        values = {
            "reference": customer.reference,
            "name": customer.name,
            "created_at": now - customer.created_ago,
        }
        _upsert(session, Customer, synthetic_customer_id(customer.reference), values)


def _upsert_api_authentication(session: Session, dataset: SyntheticDataset, now: datetime) -> None:
    for reference, key in dataset.api_keys:
        key_id = synthetic_record_id(reference, "key", key.slug)
        values = {
            "customer_id": synthetic_customer_id(reference),
            "name": key.name,
            # Not a key value: a display prefix, made unique from the fixed ID.
            "key_prefix": f"ak_{key.environment}_{key_id.hex[:6]}",
            "scopes": list(key.scopes),
            "created_at": now - key.created_ago,
            "expires_at": _ago(now, key.expires_ago),
            "revoked_at": _ago(now, key.revoked_ago),
            "last_used_at": _ago(now, key.last_used_ago),
        }
        _upsert(session, ApiKey, key_id, values)
    for reference, failure in dataset.failures:
        values = {
            "customer_id": synthetic_customer_id(reference),
            "api_key_id": None
            if failure.key_slug is None
            else synthetic_record_id(reference, "key", failure.key_slug),
            "reason": failure.reason.value,
            "endpoint": failure.endpoint,
            "occurred_at": now - failure.occurred_ago,
        }
        failure_id = synthetic_record_id(reference, "failure", failure.slug)
        _upsert(session, AuthenticationFailure, failure_id, values)


def _import_values(reference: str, job: SeedImport, now: datetime) -> dict[str, object]:
    created_at = now - job.created_ago
    # Imports start a few seconds after they are queued.
    started_at = created_at + timedelta(seconds=5)
    rows_total, rows_imported, rows_rejected = job.rows or (None, None, None)
    return {
        "customer_id": synthetic_customer_id(reference),
        "integration_id": None
        if job.integration_slug is None
        else synthetic_record_id(reference, "integration", job.integration_slug),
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


def _upsert_imports(session: Session, dataset: SyntheticDataset, now: datetime) -> None:
    for reference, integration in dataset.integrations:
        values = {
            "customer_id": synthetic_customer_id(reference),
            "name": integration.name,
            "provider": integration.provider,
            "status": integration.status.value,
            "created_at": now - integration.created_ago,
        }
        _upsert(
            session,
            Integration,
            synthetic_record_id(reference, "integration", integration.slug),
            values,
        )
    for reference, job in dataset.imports:
        job_id = synthetic_record_id(reference, "import", job.slug)
        _upsert(session, ImportJob, job_id, _import_values(reference, job, now))


def _upsert_incident(session: Session, scoped: ScopedIncident, now: datetime) -> None:
    incident = scoped.incident
    incident_id = synthetic_incident_id(incident.slug)
    values = {
        "reference": incident.reference,
        "title": incident.title,
        "status": incident.status.value,
        "impact": incident.impact.value,
        "summary": incident.summary,
        "affects_all_customers": incident.affects_all_customers,
        "started_at": now - incident.started_ago,
        "resolved_at": _ago(now, incident.resolved_ago),
    }
    _upsert(session, Incident, incident_id, values)
    for service in incident.services:
        session.execute(
            insert(IncidentService)
            .values(incident_id=incident_id, service=service.value)
            .on_conflict_do_nothing()
        )
    for reference in scoped.affected_customer_references:
        session.execute(
            insert(IncidentCustomer)
            .values(incident_id=incident_id, customer_id=synthetic_customer_id(reference))
            .on_conflict_do_nothing()
        )
    for index, update in enumerate(incident.updates):
        values = {
            "incident_id": incident_id,
            "status": update.status.value,
            "message": update.message,
            "posted_at": now - update.posted_ago,
        }
        _upsert(session, IncidentUpdate, synthetic_update_id(incident.slug, index), values)


def _grant_engineer_access(session: Session, dataset: SyntheticDataset) -> list[str]:
    granted = []
    for entry in dataset.engineer_access:
        engineer_id = session.scalar(
            select(Engineer.id).where(
                Engineer.oidc_issuer == DEMO_ISSUER,
                Engineer.oidc_subject == DEMO_SUBJECTS[entry.username],
            )
        )
        if engineer_id is None:
            logger.warning(
                "Engineer access skipped: reason=demo engineer not found username=%s",
                entry.username,
            )
            continue
        for reference in entry.customer_references:
            session.execute(
                insert(CustomerAccessAssignment)
                .values(engineer_id=engineer_id, customer_id=synthetic_customer_id(reference))
                .on_conflict_do_nothing()
            )
        granted.append(entry.username)
    return granted


def seed_synthetic_data(
    session_factory: sessionmaker[Session], dataset: SyntheticDataset = DATASET
) -> list[str]:
    """Write the synthetic dataset and add the demo engineers' access to its customers.

    Runs in one transaction, with one database clock reading as the anchor of
    every time. Seeded records are inserted, or updated in place by their fixed
    IDs, so repeated runs leave the same records. Records the script did not
    create are kept unchanged, and access assignments are only added.

    Args:
        session_factory: Creates the session for the transaction.
        dataset: The records to write.

    Returns:
        The usernames of the demo engineers that were granted access.

    Raises:
        SyntheticSeedRefusedError: If a customer or incident with a synthetic
            reference exists but was not created by this script.
    """
    with session_factory.begin() as session:
        _refuse_unowned_records(session, dataset)
        now = session.execute(select(func.now())).scalar_one()
        _upsert_customers(session, dataset, now)
        _upsert_api_authentication(session, dataset, now)
        _upsert_imports(session, dataset, now)
        for scoped in dataset.incidents:
            _upsert_incident(session, scoped, now)
        granted = _grant_engineer_access(session, dataset)
    logger.info(
        "Synthetic data seeded: customers=%d api_keys=%d failures=%d integrations=%d imports=%d "
        "incidents=%d engineers_granted=%s",
        len(dataset.customers),
        len(dataset.api_keys),
        len(dataset.failures),
        len(dataset.integrations),
        len(dataset.imports),
        len(dataset.incidents),
        ",".join(granted) or "none",
    )
    return granted


def main() -> int:
    """Seed the dataset and return the exit code: ``1`` if seeding was refused."""
    configure_logging()
    enforce_local_database(get_engine())
    try:
        granted = seed_synthetic_data(get_session_factory())
    except SyntheticSeedRefusedError as exc:
        logger.error("Synthetic data not seeded: %s", exc)
        return 1
    if not granted:
        logger.warning(
            "No demo engineer can access the synthetic customers yet: run "
            "scripts/seed_demo_engineers.py, then this script again."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
