"""Authentication endpoints: OIDC login and callback, current session, and logout.

The browser only ever holds an opaque, HttpOnly session cookie. Provider tokens
are validated on the server and are not stored or returned.
"""

import logging
import re
import secrets
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.audit.authentication_events import (
    record_authentication_event,
    record_authentication_event_best_effort,
)
from agentic_technical_intelligence.audit.models import (
    AuthenticationEventType,
    AuthenticationFailureReason,
)
from agentic_technical_intelligence.identity.config import SessionSettings, get_session_settings
from agentic_technical_intelligence.identity.dependencies import (
    SESSION_COOKIE_NAME,
    CurrentSession,
    OptionalSession,
    SessionTokenDependency,
    auth_storage,
)
from agentic_technical_intelligence.identity.oidc import (
    OidcClient,
    OidcError,
    OidcIdentity,
    generate_secret,
    get_oidc_client,
)
from agentic_technical_intelligence.identity.sessions import (
    LOGIN_REQUEST_LIFETIME,
    AuthenticatedSession,
    consume_login_request,
    create_session,
    delete_session,
    find_engineer_id,
    save_login_request,
    upsert_engineer,
)

logger = logging.getLogger(__name__)

LOGIN_STATE_COOKIE_NAME = "ati_login_state"
AUTH_COOKIE_PATH = "/auth"
_ERROR_CODE_PATTERN = re.compile(r"[a-z_]{1,64}")

router = APIRouter(prefix="/auth", tags=["auth"])

SessionDependency = Annotated[Session, Depends(get_session)]
OidcClientDependency = Annotated[OidcClient, Depends(get_oidc_client)]
SessionSettingsDependency = Annotated[SessionSettings, Depends(get_session_settings)]


class EngineerRead(BaseModel):
    """The authenticated engineer returned by the API."""

    id: uuid.UUID
    email: str | None
    display_name: str | None


class SessionRead(BaseModel):
    """The current session returned by the API."""

    engineer: EngineerRead
    csrf_token: str


class LogoutRead(BaseModel):
    """The result of a logout.

    ``provider_logout_url`` is where the browser goes next to end its session at
    the OIDC provider, or ``None`` if provider logout is not configured or not
    supported; the application session has ended either way.
    """

    provider_logout_url: str | None


@router.get("/login")
def login(
    session: SessionDependency, oidc: OidcClientDependency, settings: SessionSettingsDependency
) -> RedirectResponse:
    """Start a login by redirecting the browser to the OIDC provider.

    Args:
        session: The request's database session.
        oidc: The OIDC client.
        settings: The session settings.

    A login that cannot start is audited as a failed login on a best effort
    basis, and responds the same whether or not that succeeds.

    Returns:
        A redirect to the provider's authorization endpoint.

    Raises:
        HTTPException: 503 if the provider metadata cannot be retrieved or the
            login request cannot be stored.
    """
    state, nonce, code_verifier = generate_secret(), generate_secret(), generate_secret()
    try:
        url = oidc.authorization_url(state=state, nonce=nonce, code_verifier=code_verifier)
    except OidcError as exc:
        logger.error("Login could not start: reason=%s", exc)
        _audit_login_failure(session, AuthenticationFailureReason.PROVIDER_UNAVAILABLE)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Login is unavailable."
        ) from exc
    try:
        with auth_storage(session, "login request creation"):
            save_login_request(session, state=state, nonce=nonce, code_verifier=code_verifier)
            session.commit()
    except HTTPException:
        _audit_login_failure(session, AuthenticationFailureReason.STORAGE_UNAVAILABLE)
        raise

    response = RedirectResponse(url, status_code=status.HTTP_302_FOUND)
    # Binds the callback to this browser, so an attacker cannot complete their own login in it.
    response.set_cookie(
        LOGIN_STATE_COOKIE_NAME,
        state,
        max_age=int(LOGIN_REQUEST_LIFETIME.total_seconds()),
        path=AUTH_COOKIE_PATH,
        secure=settings.cookie_secure,
        httponly=True,
        samesite="lax",
    )
    return response


def _delete_cookie(response: Response, name: str, path: str, settings: SessionSettings) -> None:
    response.delete_cookie(
        name, path=path, secure=settings.cookie_secure, httponly=True, samesite="lax"
    )


def _login_failed(settings: SessionSettings, status_code: int, detail: str) -> Response:
    # The browser learns only that the login failed; the reason is logged on the server.
    if settings.login_error_redirect_path is not None:
        failure: Response = RedirectResponse(
            settings.login_error_redirect_path, status_code=status.HTTP_302_FOUND
        )
    else:
        failure = JSONResponse({"detail": detail}, status_code=status_code)
    _delete_cookie(failure, LOGIN_STATE_COOKIE_NAME, AUTH_COOKIE_PATH, settings)
    return failure


def _sanitize_error_code(error: str) -> str:
    return error if _ERROR_CODE_PATTERN.fullmatch(error) else "invalid"


class _LoginRejectedError(Exception):
    """A login callback was rejected; the message is for logs, the reason for the audit."""

    def __init__(self, message: str, reason: AuthenticationFailureReason) -> None:
        super().__init__(message)
        self.reason = reason


def _authenticate_callback(
    session: Session,
    oidc: OidcClient,
    *,
    code: str | None,
    state: str | None,
    expected_state: str | None,
    error: str | None,
) -> OidcIdentity:
    if error is not None:
        raise _LoginRejectedError(
            f"Provider returned an error: error={_sanitize_error_code(error)}.",
            AuthenticationFailureReason.PROVIDER_ERROR,
        )
    if not code or not state or not expected_state:
        raise _LoginRejectedError(
            "Callback is missing the code, state, or login state cookie.",
            AuthenticationFailureReason.MISSING_CALLBACK_PARAMETERS,
        )
    if not secrets.compare_digest(state.encode(), expected_state.encode()):
        raise _LoginRejectedError(
            "Callback state does not match the login state cookie.",
            AuthenticationFailureReason.STATE_MISMATCH,
        )
    with auth_storage(session, "login request consumption"):
        pending = consume_login_request(session, state)
        # Committed before the code exchange, so the login request cannot be reused.
        session.commit()
    if pending is None:
        raise _LoginRejectedError(
            "Login request is unknown, expired, or already used.",
            AuthenticationFailureReason.LOGIN_REQUEST_INVALID,
        )
    try:
        return oidc.exchange_code(
            code=code, code_verifier=pending.code_verifier, nonce=pending.nonce
        )
    except OidcError as exc:
        raise _LoginRejectedError(
            str(exc), AuthenticationFailureReason.CODE_EXCHANGE_FAILED
        ) from exc


def _audit_login_failure(
    session: Session,
    reason: AuthenticationFailureReason,
    engineer_id: uuid.UUID | None = None,
) -> None:
    record_authentication_event_best_effort(
        session, AuthenticationEventType.LOGIN, reason=reason, engineer_id=engineer_id
    )


@router.get("/callback", response_model=None)
def callback(
    request: Request,
    session: SessionDependency,
    oidc: OidcClientDependency,
    settings: SessionSettingsDependency,
    previous_token: SessionTokenDependency,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> Response:
    """Complete a login when the OIDC provider redirects the browser back.

    Validates the callback against the login request, exchanges the code, and
    validates the ID token. On success, creates or updates the engineer, replaces
    any previous session of this browser with a new one, and sets the session cookie.
    On failure, redirects to the configured login error path, or returns an error
    response if none is configured.

    A successful login is audited in the transaction that creates the session, so
    the login fails if it cannot be audited. A failed login is audited on a best
    effort basis and responds the same whether or not that succeeds. It names the
    engineer only if the engineer already existed, never one whose creation was
    rolled back.

    Args:
        request: The incoming request.
        session: The request's database session.
        oidc: The OIDC client.
        settings: The session settings.
        previous_token: The session token this browser already had, if any.
        code: The authorization code.
        state: The OAuth ``state`` value.
        error: The provider's error code, if the login failed there.

    Returns:
        A redirect to the configured post-login path on success. On failure, a
        redirect to the configured login error path, or else a 401 response, or a
        503 response if the login request or session cannot be stored.
    """
    # Set once the engineer is known to exist independently of this login's transaction.
    existing_engineer_id: uuid.UUID | None = None
    try:
        identity = _authenticate_callback(
            session,
            oidc,
            code=code,
            state=state,
            expected_state=request.cookies.get(LOGIN_STATE_COOKIE_NAME),
            error=error,
        )
        with auth_storage(session, "session creation"):
            existing_engineer_id = find_engineer_id(session, identity)
            engineer_id = upsert_engineer(session, identity)
            if previous_token:
                delete_session(session, previous_token)
            new_session = create_session(session, engineer_id, settings.lifetime)
            record_authentication_event(
                session,
                AuthenticationEventType.LOGIN,
                engineer_id=engineer_id,
                session_id=new_session.id,
            )
            session.commit()
    except _LoginRejectedError as exc:
        logger.warning("Login failed: reason=%s", exc)
        _audit_login_failure(session, exc.reason)
        return _login_failed(settings, status.HTTP_401_UNAUTHORIZED, "Authentication failed.")
    except HTTPException as exc:
        # Raised by auth_storage, which has already logged the failure.
        _audit_login_failure(
            session, AuthenticationFailureReason.STORAGE_UNAVAILABLE, existing_engineer_id
        )
        return _login_failed(settings, exc.status_code, str(exc.detail))
    logger.info("Engineer logged in: engineer_id=%s session_id=%s", engineer_id, new_session.id)

    response = RedirectResponse(
        settings.post_login_redirect_path, status_code=status.HTTP_302_FOUND
    )
    _delete_cookie(response, LOGIN_STATE_COOKIE_NAME, AUTH_COOKIE_PATH, settings)
    response.set_cookie(
        SESSION_COOKIE_NAME,
        new_session.token,
        max_age=int(settings.lifetime.total_seconds()),
        path="/",
        secure=settings.cookie_secure,
        httponly=True,
        samesite="lax",
    )
    return response


@router.get("/me", response_model=SessionRead)
def get_current_session(current: CurrentSession, response: Response) -> SessionRead:
    """Return the authenticated engineer and the session's CSRF token.

    Clients send the CSRF token in the ``X-CSRF-Token`` header of state-changing requests.

    Args:
        current: The request's valid session.
        response: The outgoing response, used to prevent caching.

    Returns:
        The current session.
    """
    response.headers["Cache-Control"] = "no-store"
    engineer = current.engineer
    return SessionRead(
        engineer=EngineerRead(
            id=engineer.id, email=engineer.email, display_name=engineer.display_name
        ),
        csrf_token=current.csrf_token,
    )


def _provider_logout_url(oidc: OidcClient) -> str | None:
    try:
        return oidc.end_session_url()
    except OidcError as exc:
        # The application session has already ended; only the provider session remains.
        logger.warning("Provider logout unavailable: reason=%s", exc)
        return None


def _audit_logout(
    session: Session,
    current: AuthenticatedSession,
    reason: AuthenticationFailureReason | None = None,
) -> None:
    record_authentication_event_best_effort(
        session,
        AuthenticationEventType.LOGOUT,
        reason=reason,
        engineer_id=current.engineer.id,
        session_id=current.id,
    )


@router.post("/logout", response_model=LogoutRead)
def logout(
    current: OptionalSession,
    token: SessionTokenDependency,
    session: SessionDependency,
    settings: SessionSettingsDependency,
    oidc: OidcClientDependency,
    response: Response,
) -> LogoutRead:
    """End the current session, and return where to end the provider session.

    The session is deleted on the server, so its cookie no longer authenticates
    requests even if a client keeps it. The provider session is ended only when
    the browser follows ``provider_logout_url`` (OIDC RP-initiated logout); if
    that URL cannot be determined, logout still succeeds without it.

    Requests without a valid session, for example after it expired, also get the
    provider logout URL, so the provider session can still be ended. The URL is
    built from configuration and provider metadata only, so it reveals nothing
    about the requester. Such requests change no state and no cookies, so a
    forged request cannot log anyone out; a valid session still requires the
    CSRF token.

    Ending a valid session is audited after the session is deleted, on a best
    effort basis, so a failure to audit never keeps a session alive. A failure
    to delete the session is audited the same way. Requests without a valid
    session are not audited, because they change nothing.

    Args:
        current: The request's valid session, if any; requires the CSRF token.
        token: The session token from the session cookie.
        session: The request's database session.
        settings: The session settings.
        oidc: The OIDC client.
        response: The outgoing response, used to clear the cookie and prevent caching.

    Returns:
        The provider logout URL, or ``None``.

    Raises:
        HTTPException: 503 if the session cannot be deleted.
    """
    response.headers["Cache-Control"] = "no-store"
    if current is None:
        provider_logout_url = _provider_logout_url(oidc)
        logger.info(
            "Logout without an application session: provider_logout=%s",
            provider_logout_url is not None,
        )
        return LogoutRead(provider_logout_url=provider_logout_url)

    if token:
        try:
            with auth_storage(session, "session deletion"):
                delete_session(session, token)
                session.commit()
        except HTTPException:
            _audit_logout(session, current, AuthenticationFailureReason.STORAGE_UNAVAILABLE)
            raise
        _audit_logout(session, current)
    provider_logout_url = _provider_logout_url(oidc)
    logger.info(
        "Engineer logged out: engineer_id=%s session_id=%s provider_logout=%s",
        current.engineer.id,
        current.id,
        provider_logout_url is not None,
    )
    _delete_cookie(response, SESSION_COOKIE_NAME, "/", settings)
    return LogoutRead(provider_logout_url=provider_logout_url)
