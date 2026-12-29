"""API authentication diagnostics for investigating customer ``401`` errors.

Diagnostics describe a customer's API keys and its recent authentication
failures. They contain no API key values or other credentials: keys are
identified only by their ID, name, and non-secret prefix.
"""

import logging
import uuid
from datetime import datetime, timedelta
from enum import StrEnum

from pydantic import BaseModel
from sqlalchemy import ColumnElement, and_, func, select
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api_management.models import (
    ApiKey,
    AuthenticationFailure,
    AuthenticationFailureReason,
)
from agentic_technical_intelligence.customers.models import Customer

logger = logging.getLogger(__name__)

# Authentication failures are summarized over this period before the diagnostics are taken.
FAILURE_LOOKBACK = timedelta(days=7)
# The most recent failures in the period that are listed individually.
RECENT_FAILURE_LIMIT = 20


class ApiKeyStatus(StrEnum):
    """Whether an API key can authenticate requests when the diagnostics are taken."""

    ACTIVE = "active"
    EXPIRED = "expired"
    REVOKED = "revoked"


class ApiKeyMetadata(BaseModel):
    """Non-secret information about one of the customer's API keys.

    Attributes:
        api_key_id: The key's internal ID.
        name: The name the customer gave the key.
        key_prefix: The key's non-secret leading characters, such as ``ak_live_3f9a``.
        status: Whether the key can authenticate requests.
        scopes: The permissions the key grants.
        created_at: When the key was created.
        expires_at: When the key expires, or ``None`` if it does not expire.
        revoked_at: When the key was revoked, or ``None`` if it was not.
        last_used_at: When the key last authenticated a request, or ``None`` if never.
    """

    api_key_id: uuid.UUID
    name: str
    key_prefix: str
    status: ApiKeyStatus
    scopes: list[str]
    created_at: datetime
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None


class FailureSummary(BaseModel):
    """The customer's authentication failures in the period for one reason.

    Attributes:
        reason: Why the requests failed authentication.
        count: How many requests failed for this reason.
        first_occurred_at: When the first of them failed.
        last_occurred_at: When the last of them failed.
    """

    reason: AuthenticationFailureReason
    count: int
    first_occurred_at: datetime
    last_occurred_at: datetime


class AuthenticationFailureEvent(BaseModel):
    """One API request that failed authentication.

    Attributes:
        occurred_at: When the request failed.
        reason: Why the request failed authentication.
        endpoint: The requested endpoint, such as ``GET /v1/reports``.
        api_key_id: The customer's key the request presented, or ``None`` if it
            presented no key or one that matches no key.
        key_prefix: That key's non-secret prefix, or ``None``.
    """

    occurred_at: datetime
    reason: AuthenticationFailureReason
    endpoint: str
    api_key_id: uuid.UUID | None
    key_prefix: str | None


class ApiAuthenticationDiagnostics(BaseModel):
    """API authentication diagnostics for one customer.

    Attributes:
        customer_id: The customer's verified internal ID.
        generated_at: When the diagnostics were taken.
        failures_since: The start of the period the failures cover, which ends at
            ``generated_at``; both bounds are inclusive.
        api_keys: All of the customer's API keys, oldest first.
        failure_summary: The failures in the period by reason, most frequent first.
        recent_failures: The most recent failures in the period, newest first.
    """

    customer_id: uuid.UUID
    generated_at: datetime
    failures_since: datetime
    api_keys: list[ApiKeyMetadata]
    failure_summary: list[FailureSummary]
    recent_failures: list[AuthenticationFailureEvent]


def _key_status(key: ApiKey, now: datetime) -> ApiKeyStatus:
    if key.revoked_at is not None:
        return ApiKeyStatus.REVOKED
    if key.expires_at is not None and key.expires_at <= now:
        return ApiKeyStatus.EXPIRED
    return ApiKeyStatus.ACTIVE


def _api_keys(session: Session, customer_id: uuid.UUID, now: datetime) -> list[ApiKeyMetadata]:
    keys = session.scalars(
        select(ApiKey)
        .where(ApiKey.customer_id == customer_id)
        .order_by(ApiKey.created_at, ApiKey.id)
    )
    return [
        ApiKeyMetadata(
            api_key_id=key.id,
            name=key.name,
            key_prefix=key.key_prefix,
            status=_key_status(key, now),
            scopes=key.scopes,
            created_at=key.created_at,
            expires_at=key.expires_at,
            revoked_at=key.revoked_at,
            last_used_at=key.last_used_at,
        )
        for key in keys
    ]


def _in_period(customer_id: uuid.UUID, since: datetime, now: datetime) -> ColumnElement[bool]:
    """Match the customer's failures from ``since`` to ``now``, excluding future-dated ones."""
    return and_(
        AuthenticationFailure.customer_id == customer_id,
        AuthenticationFailure.occurred_at.between(since, now),
    )


def _failure_summary(
    session: Session, customer_id: uuid.UUID, since: datetime, now: datetime
) -> list[FailureSummary]:
    count = func.count()
    rows = session.execute(
        select(
            AuthenticationFailure.reason,
            count,
            func.min(AuthenticationFailure.occurred_at),
            func.max(AuthenticationFailure.occurred_at),
        )
        .where(_in_period(customer_id, since, now))
        .group_by(AuthenticationFailure.reason)
        .order_by(count.desc(), AuthenticationFailure.reason)
    )
    return [
        FailureSummary(
            reason=AuthenticationFailureReason(reason),
            count=total,
            first_occurred_at=first,
            last_occurred_at=last,
        )
        for reason, total, first, last in rows
    ]


def _recent_failures(
    session: Session, customer_id: uuid.UUID, since: datetime, now: datetime
) -> list[AuthenticationFailureEvent]:
    rows = session.execute(
        select(AuthenticationFailure, ApiKey.key_prefix)
        .outerjoin(
            ApiKey,
            and_(
                ApiKey.id == AuthenticationFailure.api_key_id,
                ApiKey.customer_id == AuthenticationFailure.customer_id,
            ),
        )
        .where(_in_period(customer_id, since, now))
        .order_by(AuthenticationFailure.occurred_at.desc(), AuthenticationFailure.id.desc())
        .limit(RECENT_FAILURE_LIMIT)
    )
    return [
        AuthenticationFailureEvent(
            occurred_at=failure.occurred_at,
            reason=AuthenticationFailureReason(failure.reason),
            endpoint=failure.endpoint,
            api_key_id=failure.api_key_id,
            key_prefix=key_prefix,
        )
        for failure, key_prefix in rows
    ]


def get_api_authentication_diagnostics(
    session: Session, customer_id: uuid.UUID
) -> ApiAuthenticationDiagnostics | None:
    """Return a customer's API authentication diagnostics.

    Finding a customer does not authorize access to it; callers check access
    first. A customer without API keys or recent failures has empty lists.

    Args:
        session: The database session.
        customer_id: The customer's verified internal ID.

    Returns:
        The diagnostics, or ``None`` if no customer has this ID.
    """
    if session.get(Customer, customer_id) is None:
        return None
    # The database clock decides key expiry and the period, as it does for job leases.
    now = session.execute(select(func.now())).scalar_one()
    since = now - FAILURE_LOOKBACK
    diagnostics = ApiAuthenticationDiagnostics(
        customer_id=customer_id,
        generated_at=now,
        failures_since=since,
        api_keys=_api_keys(session, customer_id, now),
        failure_summary=_failure_summary(session, customer_id, since, now),
        recent_failures=_recent_failures(session, customer_id, since, now),
    )
    logger.info(
        "API authentication diagnostics retrieved: customer_id=%s api_keys=%d failures=%d",
        customer_id,
        len(diagnostics.api_keys),
        sum(summary.count for summary in diagnostics.failure_summary),
    )
    return diagnostics
