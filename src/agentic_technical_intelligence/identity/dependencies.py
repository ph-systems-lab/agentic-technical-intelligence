"""FastAPI dependencies that authenticate requests from their session cookie."""

import logging
import secrets
from collections.abc import Generator
from contextlib import contextmanager, suppress
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyCookie
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.audit.authentication_events import (
    record_authentication_event_best_effort,
)
from agentic_technical_intelligence.audit.models import (
    AuthenticationEventType,
    AuthenticationFailureReason,
)
from agentic_technical_intelligence.identity.sessions import (
    AuthenticatedEngineer,
    AuthenticatedSession,
    get_authenticated_session,
)

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "ati_session"
CSRF_HEADER_NAME = "X-CSRF-Token"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

session_cookie = APIKeyCookie(
    name=SESSION_COOKIE_NAME,
    auto_error=False,
    description="Session cookie set by the OIDC login callback.",
)

SessionTokenDependency = Annotated[str | None, Depends(session_cookie)]


@contextmanager
def auth_storage(session: Session, operation: str) -> Generator[None]:
    """Run authentication database work and fail safely if the database fails.

    Database error messages can contain row values, such as nonces, PKCE
    verifiers, and CSRF tokens in PostgreSQL's "Failing row contains" detail.
    Only the exception type is logged, the original exception is not chained,
    and the client receives a generic error.

    Args:
        session: The database session; rolled back on failure.
        operation: What the work does, for the log message.

    Yields:
        Nothing.

    Raises:
        HTTPException: 503 if the work raises a database error.
    """
    try:
        yield
    except SQLAlchemyError as exc:
        with suppress(SQLAlchemyError):
            session.rollback()
        logger.error(
            "Authentication storage failed: operation=%s error=%s", operation, type(exc).__name__
        )
        # "from None" keeps the database error out of any traceback of this exception.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is temporarily unavailable.",
        ) from None


def optional_session(
    request: Request,
    token: SessionTokenDependency,
    session: Annotated[Session, Depends(get_session)],
) -> AuthenticatedSession | None:
    """Authenticate a request from its session cookie, if it has a valid session.

    For endpoints that also serve requests without a session. A request with a
    valid session is checked exactly as by ``require_session``, including the
    CSRF token. A rejected CSRF token is audited on a best effort basis, after
    the request's transaction is ended; the request is rejected whether or not
    the audit succeeds.

    Args:
        request: The incoming request.
        token: The session token from the session cookie, if any.
        session: The request's database session.

    Returns:
        The request's valid session, or ``None`` if the session is missing,
        unknown, expired, or logged out.

    Raises:
        HTTPException: 403 if the session is valid but a required CSRF token is
            missing or wrong; 503 if the session cannot be read.
    """
    authenticated = None
    if token:
        with auth_storage(session, "session lookup"):
            authenticated = get_authenticated_session(session, token)
    if authenticated is None:
        return None
    if request.method not in SAFE_METHODS:
        csrf_token = request.headers.get(CSRF_HEADER_NAME, "")
        # Bytes, because compare_digest rejects non-ASCII strings.
        if not secrets.compare_digest(csrf_token.encode(), authenticated.csrf_token.encode()):
            logger.warning(
                "CSRF check failed: engineer_id=%s session_id=%s method=%s path=%s",
                authenticated.engineer.id,
                authenticated.id,
                request.method,
                request.url.path,
            )
            # The request is rejected, so end its read-only transaction. That returns the
            # connection to the pool before the audit write takes one, so concurrent rejections
            # cannot exhaust the pool waiting for each other.
            with suppress(SQLAlchemyError):
                session.rollback()
            record_authentication_event_best_effort(
                session,
                AuthenticationEventType.CSRF_VALIDATION,
                reason=AuthenticationFailureReason.CSRF_TOKEN_INVALID,
                engineer_id=authenticated.engineer.id,
                session_id=authenticated.id,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="Missing or invalid CSRF token."
            )
    return authenticated


OptionalSession = Annotated[AuthenticatedSession | None, Depends(optional_session)]


def require_session(authenticated: OptionalSession) -> AuthenticatedSession:
    """Authenticate a request from its session cookie.

    Requests with a method other than GET, HEAD, or OPTIONS must also send the
    session's CSRF token in the ``X-CSRF-Token`` header.

    Args:
        authenticated: The request's valid session, if any; CSRF is already checked.

    Returns:
        The request's valid session.

    Raises:
        HTTPException: 401 if the session is missing, unknown, expired, or logged
            out; 403 if a required CSRF token is missing or wrong; 503 if the
            session cannot be read.
    """
    if authenticated is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated.")
    return authenticated


CurrentSession = Annotated[AuthenticatedSession, Depends(require_session)]


def require_engineer(current: CurrentSession) -> AuthenticatedEngineer:
    """Return the authenticated engineer making the request.

    Args:
        current: The request's valid session.

    Returns:
        The trusted identity of the engineer.
    """
    return current.engineer


CurrentEngineer = Annotated[AuthenticatedEngineer, Depends(require_engineer)]
