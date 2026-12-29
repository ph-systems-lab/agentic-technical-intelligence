"""Customer account lookup."""

import uuid
from datetime import datetime

from pydantic import BaseModel
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.identity.authorization import accessible_customer_ids


class CustomerAccount(BaseModel):
    """Non-sensitive customer account information for investigations.

    Attributes:
        customer_id: The customer's verified internal ID.
        reference: The customer's account reference, such as ``CUST-1001``.
        name: The customer's name.
        customer_since: When the customer account was created.
    """

    customer_id: uuid.UUID
    reference: str
    name: str
    customer_since: datetime


def find_customer_id(session: Session, reference: str) -> uuid.UUID | None:
    """Resolve a customer account reference to its verified internal ID.

    Finding a customer does not authorize access to it.

    Args:
        session: The database session.
        reference: The customer's account reference, such as ``CUST-1001``.

    Returns:
        The customer's internal ID, or ``None`` if no customer has this reference.
    """
    return session.scalar(select(Customer.id).where(Customer.reference == reference))


def get_customer_account(session: Session, customer_id: uuid.UUID) -> CustomerAccount | None:
    """Return a customer's account information.

    Finding a customer does not authorize access to it; callers check access first.

    Args:
        session: The database session.
        customer_id: The customer's verified internal ID.

    Returns:
        The account information, or ``None`` if no customer has this ID.
    """
    customer = session.get(Customer, customer_id)
    if customer is None:
        return None
    return CustomerAccount(
        customer_id=customer.id,
        reference=customer.reference,
        name=customer.name,
        customer_since=customer.created_at,
    )


class CustomerDirectoryEntry(BaseModel):
    """A customer an engineer may investigate, as listed in the customer directory.

    Attributes:
        customer_id: The customer's verified internal ID.
        reference: The customer's account reference, such as ``CUST-1001``.
        name: The customer's name.
    """

    customer_id: uuid.UUID
    reference: str
    name: str


def _contains_pattern(text: str) -> str:
    # Escape LIKE wildcards so the search matches the text literally.
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def search_accessible_customers(
    session: Session, engineer_id: uuid.UUID, query: str | None, limit: int
) -> list[CustomerDirectoryEntry]:
    """Return the customers an engineer may access, optionally matching a search text.

    Only customers the engineer is currently authorized to access are returned,
    so the directory never reveals other customers.

    Args:
        session: The database session.
        engineer_id: The authenticated engineer's ID.
        query: Text the customer's reference or name must contain, ignoring
            case, or ``None`` to list all accessible customers.
        limit: The maximum number of customers to return.

    Returns:
        The matching customers, ordered by reference.
    """
    statement = select(Customer).where(Customer.id.in_(accessible_customer_ids(engineer_id)))
    if query:
        pattern = _contains_pattern(query)
        statement = statement.where(
            or_(
                Customer.reference.ilike(pattern, escape="\\"),
                Customer.name.ilike(pattern, escape="\\"),
            )
        )
    customers = session.scalars(statement.order_by(Customer.reference).limit(limit)).all()
    return [
        CustomerDirectoryEntry(customer_id=item.id, reference=item.reference, name=item.name)
        for item in customers
    ]
