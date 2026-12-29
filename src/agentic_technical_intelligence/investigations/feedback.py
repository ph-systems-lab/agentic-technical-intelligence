"""Engineers' accuracy feedback on completed investigations.

An engineer rates a completed investigation's report as correct, partially
correct, or incorrect. Each engineer has one rating per investigation, which
they may change; saving is an upsert on the investigation and engineer, so
concurrent saves never create a duplicate. Callers check the engineer's
access to the investigation's customer first; this module checks that the
investigation is completed.

Feedback is an engineer's opinion: it is retained for curation, never treated
as ground truth or added to evaluation data automatically.
"""

import logging
import uuid

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.demo.data_origin import DataOrigin, data_origin
from agentic_technical_intelligence.identity.models import Engineer
from agentic_technical_intelligence.investigations.models import (
    FeedbackRating,
    FeedbackRecord,
    Investigation,
    InvestigationStatus,
)

logger = logging.getLogger(__name__)


class InvestigationNotCompletedError(Exception):
    """Raised when feedback is read or saved for an investigation that is not completed."""


def get_feedback(
    session: Session, investigation: Investigation, engineer_id: uuid.UUID
) -> FeedbackRecord | None:
    """Return an engineer's feedback on a completed investigation, if they gave any.

    Args:
        session: The database session.
        investigation: The investigation, which the engineer may access.
        engineer_id: The authenticated engineer.

    Returns:
        The engineer's feedback, or ``None`` if they have given none.

    Raises:
        InvestigationNotCompletedError: If the investigation is not completed.
    """
    _require_completed(investigation)
    return session.scalars(
        select(FeedbackRecord).where(
            FeedbackRecord.investigation_id == investigation.id,
            FeedbackRecord.engineer_id == engineer_id,
        )
    ).one_or_none()


def save_feedback(
    session: Session, investigation: Investigation, engineer_id: uuid.UUID, rating: FeedbackRating
) -> FeedbackRecord:
    """Create or update an engineer's rating of a completed investigation.

    Runs in the caller's transaction; the caller commits.

    Args:
        session: The database session.
        investigation: The investigation, which the engineer may access.
        engineer_id: The authenticated engineer.
        rating: The engineer's rating.

    Returns:
        The saved feedback.

    Raises:
        InvestigationNotCompletedError: If the investigation is not completed.
        ValueError: If the investigation has no customer.
    """
    _require_completed(investigation)
    if investigation.customer_id is None:
        # Never accessible, so never reached; checked so feedback always names a customer.
        raise ValueError(f"Investigation {investigation.id} has no customer.")
    origin = _origin(session, investigation.customer_id, engineer_id)
    values = {"rating": rating.value, "data_origin": origin.value}
    statement = insert(FeedbackRecord).values(
        id=uuid.uuid4(),
        investigation_id=investigation.id,
        customer_id=investigation.customer_id,
        engineer_id=engineer_id,
        **values,
    )
    statement = statement.on_conflict_do_update(
        index_elements=[FeedbackRecord.investigation_id, FeedbackRecord.engineer_id],
        set_={**values, "updated_at": func.now()},
    ).returning(FeedbackRecord)
    feedback = session.scalars(statement, execution_options={"populate_existing": True}).one()
    logger.info(
        "Investigation feedback saved: investigation_id=%s engineer_id=%s rating=%s data_origin=%s",
        investigation.id,
        engineer_id,
        feedback.rating,
        feedback.data_origin,
    )
    return feedback


def _require_completed(investigation: Investigation) -> None:
    if investigation.status != InvestigationStatus.COMPLETED:
        raise InvestigationNotCompletedError(f"Investigation {investigation.id} is not completed.")


def _origin(session: Session, customer_id: uuid.UUID, engineer_id: uuid.UUID) -> DataOrigin:
    reference = session.scalars(select(Customer.reference).where(Customer.id == customer_id)).one()
    issuer = session.scalars(select(Engineer.oidc_issuer).where(Engineer.id == engineer_id)).one()
    return data_origin(customer_id, reference, issuer)
