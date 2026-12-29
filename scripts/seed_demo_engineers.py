"""Seed fictional demo engineers and their customer access for local sign-in.

Local demo only. This script lives outside the application package and is
never part of a deployment. It refuses to run unless every database destination is
on this machine; see ``local_database.py``.

The engineers match the users of the local Keycloak demo realm
(``demo/keycloak/ati-demo-realm.json``) by OIDC issuer and subject, so their
access is in place before their first sign-in; signing in then updates the same
engineer records. They can sign in only while the API's ``OIDC_ISSUER`` is the
demo realm. The script creates the demo customers if they do not exist, grants
each engineer the ``support_engineer`` role, and sets each engineer's customer
assignments, and whether they hold the ``demo_operator`` role, to exactly what
``data/seeds/demo_engineers.json`` lists.
It also stores the prepared investigations of the Customer Isolation
demonstration; see ``ISOLATION_INVESTIGATIONS``.
Customers, engineers, and investigations that are not part of the demo are
never changed.

The script is repeatable: running it again restores the demo access without
creating duplicates.

Usage::

    uv run --env-file .env python scripts/seed_demo_engineers.py
"""

import json
import logging
import os
import sys
import uuid
from dataclasses import dataclass, fields
from pathlib import Path

from local_database import enforce_local_database
from seed_records import check_fields, record_name, strings, value
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.database import get_engine, get_session_factory
from agentic_technical_intelligence.demo.data_origin import DEMO_OIDC_ISSUER
from agentic_technical_intelligence.identity.config import OIDC_ISSUER_ENV_VAR
from agentic_technical_intelligence.identity.models import (
    CustomerAccessAssignment,
    Engineer,
    EngineerRole,
    Role,
)
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
)
from agentic_technical_intelligence.logging_config import configure_logging

logger = logging.getLogger("agentic_technical_intelligence.seed_demo_engineers")

# The issuer of the Keycloak demo realm in compose.yaml.
DEMO_ISSUER = DEMO_OIDC_ISSUER


@dataclass(frozen=True)
class DemoCustomer:
    """A fictional customer that demo engineers can be assigned to."""

    reference: str
    name: str


@dataclass(frozen=True)
class DemoEngineer:
    """A fictional engineer; ``subject`` is the user's ID in the demo realm.

    ``demo_operator`` grants the role that allows Demo Mode where it is enabled.
    """

    subject: str
    username: str
    email: str
    display_name: str
    customer_references: tuple[str, ...]
    demo_operator: bool


@dataclass(frozen=True)
class PreparedInvestigation:
    """A completed investigation stored with a fixed ID, without a job, so it never runs."""

    id: uuid.UUID
    customer_reference: str
    created_by: str
    problem_description: str
    result: str


# The Customer Isolation demonstration requests both investigations as alice:
# the first is of a customer assigned to her, the second of one assigned only
# to ben. The frontend uses the same IDs (frontend/src/demo/scenarios.ts).
ISOLATION_AUTHORIZED_INVESTIGATION = PreparedInvestigation(
    id=uuid.UUID("28c82a97-fd13-4c2a-ac0e-288649c492ab"),
    customer_reference="CUST-1001",
    created_by="alice",
    problem_description=(
        "Prepared for the Customer Isolation demonstration: Example Analytics Ltd "
        "reports that scheduled report exports arrive late."
    ),
    result="Prepared demonstration record; it was not investigated.",
)
ISOLATION_RESTRICTED_INVESTIGATION = PreparedInvestigation(
    id=uuid.UUID("b1f08512-636b-4b59-88f1-cbc70e702dd6"),
    customer_reference="CUST-1003",
    created_by="ben",
    problem_description=(
        "Prepared for the Customer Isolation demonstration: Harbor Logistics Inc. "
        "reports that shipment webhooks are delivered twice."
    ),
    result="Prepared demonstration record; it was not investigated.",
)
ISOLATION_INVESTIGATIONS = (ISOLATION_AUTHORIZED_INVESTIGATION, ISOLATION_RESTRICTED_INVESTIGATION)

SEED_FILE = Path(__file__).resolve().parents[1] / "data" / "seeds" / "demo_engineers.json"


def _customer(record: object, index: int) -> DemoCustomer:
    name = record_name(record, "customer", "reference", index)
    record = check_fields(record, {f.name for f in fields(DemoCustomer)}, name)
    return DemoCustomer(
        reference=value(record, "reference", str, name),
        name=value(record, "name", str, name),
    )


def _engineer(record: object, index: int) -> DemoEngineer:
    name = record_name(record, "engineer", "username", index)
    record = check_fields(record, {f.name for f in fields(DemoEngineer)}, name)
    return DemoEngineer(
        subject=value(record, "subject", str, name),
        username=value(record, "username", str, name),
        email=value(record, "email", str, name),
        display_name=value(record, "display_name", str, name),
        customer_references=strings(record, "customer_references", name),
        demo_operator=value(record, "demo_operator", bool, name),
    )


def _check_unique_identities(engineers: tuple[DemoEngineer, ...]) -> None:
    for identity in ("subject", "username"):
        seen: set[str] = set()
        for engineer in engineers:
            identity_value = getattr(engineer, identity)
            if identity_value in seen:
                raise ValueError(f"Duplicate engineer {identity}: {identity_value!r}")
            seen.add(identity_value)


def load_seed_data(
    path: Path = SEED_FILE,
) -> tuple[tuple[DemoCustomer, ...], tuple[DemoEngineer, ...]]:
    """Load the demo customers and engineers from a seed file.

    Args:
        path: The JSON seed file.

    Returns:
        The demo customers and the demo engineers.

    Raises:
        ValueError: If a record has an unexpected or missing field or a value of
            the wrong type, two engineers share a subject or username, or an
            engineer is assigned to a customer the file does not define.
    """
    file_name = f"seed file {path}"
    data = check_fields(json.loads(path.read_text()), {"customers", "engineers"}, file_name)
    customers = tuple(
        _customer(record, index)
        for index, record in enumerate(value(data, "customers", list, file_name))
    )
    engineers = tuple(
        _engineer(record, index)
        for index, record in enumerate(value(data, "engineers", list, file_name))
    )
    _check_unique_identities(engineers)
    references = {customer.reference for customer in customers}
    for engineer in engineers:
        unknown = set(engineer.customer_references) - references
        if unknown:
            raise ValueError(
                f"Engineer {engineer.username} is assigned to unknown customers: {sorted(unknown)}"
            )
    return customers, engineers


CUSTOMERS, ENGINEERS = load_seed_data()


def _ensure_customers(session: Session) -> dict[str, uuid.UUID]:
    for customer in CUSTOMERS:
        # Existing customers keep their name, for example one created by following
        # docs/local-development.md.
        session.execute(
            insert(Customer)
            .values(id=uuid.uuid4(), reference=customer.reference, name=customer.name)
            .on_conflict_do_nothing(index_elements=[Customer.reference])
        )
    rows = session.execute(
        select(Customer.reference, Customer.id).where(
            Customer.reference.in_([customer.reference for customer in CUSTOMERS])
        )
    )
    return {row.reference: row.id for row in rows}


def _ensure_engineer(session: Session, engineer: DemoEngineer) -> uuid.UUID:
    # An engineer who already signed in keeps their record; sign-in refreshes email and name.
    session.execute(
        insert(Engineer)
        .values(
            id=uuid.uuid4(),
            oidc_issuer=DEMO_ISSUER,
            oidc_subject=engineer.subject,
            email=engineer.email,
            display_name=engineer.display_name,
        )
        .on_conflict_do_nothing(constraint="uq_engineers_oidc_identity")
    )
    return session.execute(
        select(Engineer.id).where(
            Engineer.oidc_issuer == DEMO_ISSUER, Engineer.oidc_subject == engineer.subject
        )
    ).scalar_one()


def _set_roles(session: Session, engineer_id: uuid.UUID, demo_operator: bool) -> None:
    roles = (
        [Role.SUPPORT_ENGINEER, Role.DEMO_OPERATOR] if demo_operator else [Role.SUPPORT_ENGINEER]
    )
    for role in roles:
        session.execute(
            insert(EngineerRole).values(engineer_id=engineer_id, role=role).on_conflict_do_nothing()
        )
    if not demo_operator:
        session.execute(
            delete(EngineerRole).where(
                EngineerRole.engineer_id == engineer_id, EngineerRole.role == Role.DEMO_OPERATOR
            )
        )


def _set_access(session: Session, engineer_id: uuid.UUID, customer_ids: list[uuid.UUID]) -> None:
    session.execute(
        delete(CustomerAccessAssignment).where(
            CustomerAccessAssignment.engineer_id == engineer_id,
            CustomerAccessAssignment.customer_id.not_in(customer_ids),
        )
    )
    for customer_id in customer_ids:
        session.execute(
            insert(CustomerAccessAssignment)
            .values(engineer_id=engineer_id, customer_id=customer_id)
            .on_conflict_do_nothing()
        )


def _ensure_prepared_investigation(
    session: Session,
    prepared: PreparedInvestigation,
    customer_id: uuid.UUID,
    engineer_id: uuid.UUID,
) -> None:
    """Store a prepared investigation unless it exists; an existing one is never changed.

    An existing investigation with the prepared ID is accepted only if every
    identifying field matches the prepared one and it has no job, so the seed
    never takes over another investigation or one that has been queued to run.

    Raises:
        ValueError: If an investigation with the prepared ID exists but is not
            the prepared one.
    """
    expected = {
        "customer_id": customer_id,
        "customer_reference": prepared.customer_reference,
        "created_by_engineer_id": engineer_id,
        "problem_description": prepared.problem_description,
        "status": InvestigationStatus.COMPLETED,
        "result": prepared.result,
    }
    session.execute(
        insert(Investigation)
        .values(id=prepared.id, **expected)
        .on_conflict_do_nothing(index_elements=[Investigation.id])
    )
    stored = session.get_one(Investigation, prepared.id)
    mismatched = sorted(
        field for field, value in expected.items() if getattr(stored, field) != value
    )
    has_job = session.execute(
        select(Job.id).where(Job.investigation_id == prepared.id).limit(1)
    ).first()
    if mismatched or has_job:
        reasons = [f"fields differ: {', '.join(mismatched)}"] if mismatched else []
        reasons += ["it has a job"] if has_job else []
        raise ValueError(
            f"Investigation {prepared.id} exists but is not the prepared demo investigation "
            f"({'; '.join(reasons)})."
        )


def seed_demo_engineers(session_factory: sessionmaker[Session]) -> dict[str, uuid.UUID]:
    """Create the demo customers, engineers, their access, and the prepared investigations.

    Everything is stored in one transaction, so a failure changes nothing.

    Args:
        session_factory: Creates the session for the transaction.

    Returns:
        The demo engineers' internal IDs by username.

    Raises:
        ValueError: If an investigation with a prepared ID exists but is not the
            prepared one.
    """
    engineer_ids: dict[str, uuid.UUID] = {}
    with session_factory.begin() as session:
        customer_ids = _ensure_customers(session)
        for engineer in ENGINEERS:
            engineer_id = _ensure_engineer(session, engineer)
            assigned = [customer_ids[reference] for reference in engineer.customer_references]
            _set_roles(session, engineer_id, engineer.demo_operator)
            _set_access(session, engineer_id, assigned)
            engineer_ids[engineer.username] = engineer_id
        for prepared in ISOLATION_INVESTIGATIONS:
            _ensure_prepared_investigation(
                session,
                prepared,
                customer_ids[prepared.customer_reference],
                engineer_ids[prepared.created_by],
            )
    for engineer in ENGINEERS:
        logger.info(
            "Demo engineer seeded: username=%s engineer_id=%s customer_references=%s "
            "demo_operator=%s",
            engineer.username,
            engineer_ids[engineer.username],
            ",".join(engineer.customer_references),
            engineer.demo_operator,
        )
    logger.info(
        "Prepared demo investigations seeded: investigation_ids=%s",
        ",".join(str(prepared.id) for prepared in ISOLATION_INVESTIGATIONS),
    )
    return engineer_ids


def main() -> int:
    """Seed the demo engineers and return the exit code."""
    configure_logging()
    enforce_local_database(get_engine())
    seed_demo_engineers(get_session_factory())
    if os.environ.get(OIDC_ISSUER_ENV_VAR) != DEMO_ISSUER:
        logger.warning(
            "Demo engineers can sign in only when %s is %s; see docs/local-development.md.",
            OIDC_ISSUER_ENV_VAR,
            DEMO_ISSUER,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
