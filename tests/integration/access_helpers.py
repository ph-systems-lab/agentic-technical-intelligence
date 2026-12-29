"""Helpers that set up customers, engineer roles, and customer access assignments."""

import uuid
from collections.abc import Iterable

from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.identity.models import (
    CustomerAccessAssignment,
    Engineer,
    EngineerRole,
    Role,
)

TEST_ISSUER = "https://idp.example.test/realms/test"

# The engineer who starts investigations created directly in the database by tests.
INITIATING_ENGINEER_ID = uuid.UUID("00000000-0000-0000-0000-0000000000e0")


def add_customer(session_factory: sessionmaker[Session], reference: str = "CUST-1001") -> uuid.UUID:
    """Create the customer with ``reference`` if it does not exist, and return its ID."""
    statement = insert(Customer).values(
        id=uuid.uuid4(), reference=reference, name=f"Customer {reference}"
    )
    statement = statement.on_conflict_do_update(
        index_elements=[Customer.reference], set_={"name": statement.excluded.name}
    ).returning(Customer.id)
    with session_factory.begin() as session:
        return session.execute(statement).scalar_one()


def grant_customer_access(
    session_factory: sessionmaker[Session],
    engineer_id: uuid.UUID,
    customer_reference: str = "CUST-1001",
    roles: Iterable[Role] = (Role.SUPPORT_ENGINEER,),
) -> uuid.UUID:
    """Assign a customer to an engineer and grant the engineer ``roles``.

    Creates the engineer and the customer if they do not exist.

    Returns:
        The customer's ID.
    """
    customer_id = add_customer(session_factory, customer_reference)
    with session_factory.begin() as session:
        session.execute(
            insert(Engineer)
            .values(id=engineer_id, oidc_issuer=TEST_ISSUER, oidc_subject=str(engineer_id))
            .on_conflict_do_nothing()
        )
        for role in roles:
            session.execute(
                insert(EngineerRole)
                .values(engineer_id=engineer_id, role=role)
                .on_conflict_do_nothing()
            )
        session.execute(
            insert(CustomerAccessAssignment)
            .values(engineer_id=engineer_id, customer_id=customer_id)
            .on_conflict_do_nothing()
        )
    return customer_id


def revoke_customer_access(
    session_factory: sessionmaker[Session], engineer_id: uuid.UUID, customer_id: uuid.UUID
) -> None:
    """Remove a customer access assignment."""
    with session_factory.begin() as session:
        session.execute(
            delete(CustomerAccessAssignment).where(
                CustomerAccessAssignment.engineer_id == engineer_id,
                CustomerAccessAssignment.customer_id == customer_id,
            )
        )


def set_roles(
    session_factory: sessionmaker[Session], engineer_id: uuid.UUID, roles: Iterable[Role]
) -> None:
    """Replace an engineer's roles."""
    with session_factory.begin() as session:
        session.execute(delete(EngineerRole).where(EngineerRole.engineer_id == engineer_id))
        for role in roles:
            session.add(EngineerRole(engineer_id=engineer_id, role=role))


def authorized_investigation_fields(
    session_factory: sessionmaker[Session], customer_reference: str = "CUST-1001"
) -> dict[str, uuid.UUID]:
    """Return the authorization fields of an investigation the worker may execute.

    The investigation's initiating engineer is assigned to its customer.
    """
    customer_id = grant_customer_access(session_factory, INITIATING_ENGINEER_ID, customer_reference)
    return {"customer_id": customer_id, "created_by_engineer_id": INITIATING_ENGINEER_ID}
