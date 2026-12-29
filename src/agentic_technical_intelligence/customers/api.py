"""Customer directory REST endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.customers.accounts import (
    CustomerDirectoryEntry,
    search_accessible_customers,
)
from agentic_technical_intelligence.customers.models import CUSTOMER_REFERENCE_MAX_LENGTH
from agentic_technical_intelligence.identity.dependencies import CurrentEngineer, require_engineer

DIRECTORY_DEFAULT_LIMIT = 20
DIRECTORY_MAX_LIMIT = 100

router = APIRouter(
    prefix="/customers", tags=["customers"], dependencies=[Depends(require_engineer)]
)


@router.get("", response_model=list[CustomerDirectoryEntry])
def list_customers(
    session: Annotated[Session, Depends(get_session)],
    engineer: CurrentEngineer,
    q: Annotated[
        str | None, Query(max_length=CUSTOMER_REFERENCE_MAX_LENGTH, pattern=r"^[^\x00]*$")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=DIRECTORY_MAX_LIMIT)] = DIRECTORY_DEFAULT_LIMIT,
) -> list[CustomerDirectoryEntry]:
    """List the customers the engineer may investigate.

    Only customers currently assigned to the engineer, while they hold a role
    that allows customer access, are returned; other customers are never
    revealed.

    Args:
        session: The request's database session.
        engineer: The authenticated engineer.
        q: Text the customer's reference or name must contain, ignoring case.
        limit: The maximum number of customers to return.

    Returns:
        The matching customers, ordered by reference.
    """
    return search_accessible_customers(session, engineer.id, (q or "").strip() or None, limit)
