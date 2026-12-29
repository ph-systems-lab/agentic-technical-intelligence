"""Recording of authentication audit events."""

import logging
import uuid

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from agentic_technical_intelligence.audit.models import (
    EVENT_TYPES_WITHOUT_SUCCESS,
    FAILURE_REASONS_BY_EVENT_TYPE,
    AuthenticationEvent,
    AuthenticationEventType,
    AuthenticationFailureReason,
    AuthenticationOutcome,
)

logger = logging.getLogger(__name__)


def _validate(
    event_type: AuthenticationEventType,
    reason: AuthenticationFailureReason | None,
    engineer_id: uuid.UUID | None,
) -> None:
    if reason is not None and reason not in FAILURE_REASONS_BY_EVENT_TYPE[event_type]:
        raise ValueError(f"A {event_type} event cannot fail for the reason {reason}.")
    if reason is None and event_type in EVENT_TYPES_WITHOUT_SUCCESS:
        raise ValueError(f"A {event_type} event is audited only when it fails.")
    if reason is None and engineer_id is None:
        raise ValueError("A successful authentication event must identify its engineer.")


def record_authentication_event(
    session: Session,
    event_type: AuthenticationEventType,
    *,
    reason: AuthenticationFailureReason | None = None,
    engineer_id: uuid.UUID | None = None,
    session_id: uuid.UUID | None = None,
) -> None:
    """Add an authentication audit event to the caller's transaction.

    The event failed if a reason is given and succeeded otherwise. Only these
    typed values are stored, so no credentials or provider-supplied text can be.
    Use this when the event must be recorded together with the change it
    describes, so that both are committed or neither is.

    Args:
        session: The database session; the caller commits.
        event_type: What kind of event happened.
        reason: Why the event failed, or ``None`` if it succeeded.
        engineer_id: The internal ID of the engineer involved, if known;
            required for a successful event.
        session_id: The internal ID of the engineer session involved, if any.

    Raises:
        ValueError: If the event type cannot fail for the reason, or cannot
            succeed, or if a successful event has no engineer.
    """
    _validate(event_type, reason, engineer_id)
    outcome = AuthenticationOutcome.SUCCESS if reason is None else AuthenticationOutcome.FAILURE
    session.add(
        AuthenticationEvent(
            event_type=event_type,
            outcome=outcome,
            reason=reason,
            engineer_id=engineer_id,
            session_id=session_id,
        )
    )


def record_authentication_event_best_effort(
    session: Session,
    event_type: AuthenticationEventType,
    *,
    reason: AuthenticationFailureReason | None = None,
    engineer_id: uuid.UUID | None = None,
    session_id: uuid.UUID | None = None,
) -> None:
    """Record an authentication audit event in its own session, if possible.

    For events whose outcome must not depend on auditing, such as a rejected
    login. The event is written and committed through a new session on the
    same engine as ``session``, so the caller's transaction and pending work
    are left untouched, and the event is kept even if the caller rolls back.
    A database failure is logged and does not propagate; only its exception
    type is logged, because PostgreSQL error details can contain row values.

    Args:
        session: The caller's database session; only its engine is used.
        event_type: What kind of event happened.
        reason: Why the event failed, or ``None`` if it succeeded.
        engineer_id: The internal ID of the engineer involved, if known;
            required for a successful event.
        session_id: The internal ID of the engineer session involved, if any.

    Raises:
        ValueError: If the event type cannot fail for the reason, or cannot
            succeed, or if a successful event has no engineer.
    """
    _validate(event_type, reason, engineer_id)
    try:
        with Session(session.get_bind().engine) as audit_session:
            record_authentication_event(
                audit_session,
                event_type,
                reason=reason,
                engineer_id=engineer_id,
                session_id=session_id,
            )
            audit_session.commit()
    except SQLAlchemyError as exc:
        logger.error(
            "Authentication audit event not recorded: event_type=%s reason=%s error=%s",
            event_type,
            reason,
            type(exc).__name__,
        )
