"""Role and customer-level authorization of engineers.

Decisions are read from PostgreSQL at every check, so removing an assignment or
changing an engineer's roles affects the next check. They depend only on the
authenticated engineer's ID and a verified internal customer ID, never on
identifiers supplied by the LLM.
"""

import logging
import uuid

from sqlalchemy import Select, exists, select
from sqlalchemy.orm import Session

from agentic_technical_intelligence.identity.models import (
    CustomerAccessAssignment,
    EngineerRole,
    Role,
)

logger = logging.getLogger(__name__)

# Roles that allow access to assigned customers. Admin alone grants no customer access.
CUSTOMER_ACCESS_ROLES = frozenset({Role.SUPPORT_ENGINEER})


class CustomerAccessDeniedError(Exception):
    """Raised when an engineer is not authorized to access a customer."""


def has_role(session: Session, engineer_id: uuid.UUID, role: Role) -> bool:
    """Return whether an engineer currently holds a role.

    Args:
        session: The database session.
        engineer_id: The authenticated engineer's ID.
        role: The role to check.

    Returns:
        ``True`` if the engineer holds the role.
    """
    held = exists().where(EngineerRole.engineer_id == engineer_id, EngineerRole.role == role)
    return bool(session.scalar(select(held)))


def has_customer_access(session: Session, engineer_id: uuid.UUID, customer_id: uuid.UUID) -> bool:
    """Return whether an engineer may access a customer's data.

    Access requires both an explicit assignment of the customer to the engineer
    and a role that allows customer access.

    Args:
        session: The database session.
        engineer_id: The authenticated engineer's ID.
        customer_id: The customer's verified internal ID.

    Returns:
        ``True`` if the engineer may access the customer.
    """
    assigned = exists().where(
        CustomerAccessAssignment.engineer_id == engineer_id,
        CustomerAccessAssignment.customer_id == customer_id,
    )
    has_role = exists().where(
        EngineerRole.engineer_id == engineer_id,
        EngineerRole.role.in_(CUSTOMER_ACCESS_ROLES),
    )
    return bool(session.scalar(select(assigned & has_role)))


def accessible_customer_ids(engineer_id: uuid.UUID) -> Select[uuid.UUID]:
    """Return a query of the IDs of the customers an engineer may access.

    Applies the same rule as ``has_customer_access``, for filtering lists in SQL.

    Args:
        engineer_id: The authenticated engineer's ID.

    Returns:
        A select of customer IDs, for use as a subquery.
    """
    has_role = exists().where(
        EngineerRole.engineer_id == engineer_id,
        EngineerRole.role.in_(CUSTOMER_ACCESS_ROLES),
    )
    return select(CustomerAccessAssignment.customer_id).where(
        CustomerAccessAssignment.engineer_id == engineer_id, has_role
    )


def require_customer_access(
    session: Session, engineer_id: uuid.UUID, customer_id: uuid.UUID | None
) -> None:
    """Ensure an engineer may access a customer's data, and log denials.

    Args:
        session: The database session.
        engineer_id: The authenticated engineer's ID.
        customer_id: The customer's verified internal ID, or ``None`` if the
            customer is unknown; an unknown customer is always denied.

    Raises:
        CustomerAccessDeniedError: If the engineer may not access the customer.
    """
    if customer_id is not None and has_customer_access(session, engineer_id, customer_id):
        return
    logger.warning(
        "Customer access denied: engineer_id=%s customer_id=%s", engineer_id, customer_id
    )
    raise CustomerAccessDeniedError
