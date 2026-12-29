"""Security audit persistence models.

Audit rows hold only fixed codes and internal IDs: no free text, provider
values, tokens, authorization codes, OAuth ``state``, nonces, PKCE verifiers,
CSRF tokens, or session tokens. The database rejects updates, deletes, and
truncation of audit tables (revision 0018). The application connects as the
role that owns these tables, so that protection stops accidental changes
through the application, not a deliberate change by a database user who can
disable or drop the trigger; it is not tamper-proof.
"""

import uuid
from collections.abc import Iterable
from datetime import datetime
from enum import StrEnum

from sqlalchemy import CheckConstraint, DateTime, Index, String, func
from sqlalchemy.orm import Mapped, mapped_column

from agentic_technical_intelligence.database import Base


class AuthenticationEventType(StrEnum):
    """What kind of authentication event happened."""

    LOGIN = "login"
    LOGOUT = "logout"
    CSRF_VALIDATION = "csrf_validation"


class AuthenticationOutcome(StrEnum):
    """Whether an authentication event succeeded."""

    SUCCESS = "success"
    FAILURE = "failure"


class AuthenticationFailureReason(StrEnum):
    """Why an authentication event failed."""

    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_ERROR = "provider_error"
    MISSING_CALLBACK_PARAMETERS = "missing_callback_parameters"
    STATE_MISMATCH = "state_mismatch"
    LOGIN_REQUEST_INVALID = "login_request_invalid"
    CODE_EXCHANGE_FAILED = "code_exchange_failed"
    STORAGE_UNAVAILABLE = "storage_unavailable"
    CSRF_TOKEN_INVALID = "csrf_token_invalid"


# The reasons each event type can fail for. CSRF validation is audited only when it fails.
FAILURE_REASONS_BY_EVENT_TYPE: dict[
    AuthenticationEventType, frozenset[AuthenticationFailureReason]
] = {
    AuthenticationEventType.LOGIN: frozenset(
        {
            AuthenticationFailureReason.PROVIDER_UNAVAILABLE,
            AuthenticationFailureReason.PROVIDER_ERROR,
            AuthenticationFailureReason.MISSING_CALLBACK_PARAMETERS,
            AuthenticationFailureReason.STATE_MISMATCH,
            AuthenticationFailureReason.LOGIN_REQUEST_INVALID,
            AuthenticationFailureReason.CODE_EXCHANGE_FAILED,
            AuthenticationFailureReason.STORAGE_UNAVAILABLE,
        }
    ),
    AuthenticationEventType.LOGOUT: frozenset({AuthenticationFailureReason.STORAGE_UNAVAILABLE}),
    AuthenticationEventType.CSRF_VALIDATION: frozenset(
        {AuthenticationFailureReason.CSRF_TOKEN_INVALID}
    ),
}
EVENT_TYPES_WITHOUT_SUCCESS = frozenset({AuthenticationEventType.CSRF_VALIDATION})


def _values(members: Iterable[StrEnum]) -> str:
    return ", ".join(f"'{member.value}'" for member in sorted(members))


def _event_reason_condition() -> str:
    # "reason IS NOT NULL" keeps a failure clause false rather than NULL, which a check accepts.
    succeeded = f"reason IS NULL AND event_type NOT IN ({_values(EVENT_TYPES_WITHOUT_SUCCESS)})"
    failed = [
        f"reason IS NOT NULL AND event_type = '{event_type.value}'"
        f" AND reason IN ({_values(reasons)})"
        for event_type, reasons in FAILURE_REASONS_BY_EVENT_TYPE.items()
    ]
    return " OR ".join(f"({condition})" for condition in [succeeded, *failed])


class AuthenticationEvent(Base):
    """A security-relevant authentication event, such as a login or logout.

    ``engineer_id`` and ``session_id`` are the internal IDs of the engineer and
    session involved, when known; ``session_id`` is never the session token.
    Neither is a foreign key, so audit history outlives deleted engineers and
    sessions. ``reason`` is set exactly when the event failed, it must be one
    of the reasons that event type can fail for, and a successful event always
    identifies its engineer.
    """

    __tablename__ = "authentication_events"
    __table_args__ = (
        CheckConstraint(f"event_type IN ({_values(AuthenticationEventType)})", name="event_type"),
        CheckConstraint(f"outcome IN ({_values(AuthenticationOutcome)})", name="outcome"),
        CheckConstraint(f"reason IN ({_values(AuthenticationFailureReason)})", name="reason"),
        CheckConstraint("(outcome = 'failure') = (reason IS NOT NULL)", name="failure_reason"),
        CheckConstraint("outcome = 'failure' OR engineer_id IS NOT NULL", name="success_actor"),
        CheckConstraint(_event_reason_condition(), name="event_reason"),
        Index(None, "occurred_at"),
        Index(None, "engineer_id", "occurred_at"),
        {"schema": "audit"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    event_type: Mapped[str] = mapped_column(String(32))
    outcome: Mapped[str] = mapped_column(String(16))
    reason: Mapped[str | None] = mapped_column(String(32))
    engineer_id: Mapped[uuid.UUID | None]
    session_id: Mapped[uuid.UUID | None]
