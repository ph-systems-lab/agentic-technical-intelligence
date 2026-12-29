"""Login requests, engineer records, and server-side sessions."""

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import timedelta

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_technical_intelligence.identity.models import Engineer, EngineerSession, LoginRequest
from agentic_technical_intelligence.identity.oidc import OidcIdentity, generate_secret

LOGIN_REQUEST_LIFETIME = timedelta(minutes=10)


@dataclass(frozen=True)
class AuthenticatedEngineer:
    """The trusted identity of the engineer making a request.

    Derived only from a valid server-side session, never from client-supplied claims.

    Attributes:
        id: The engineer's internal ID.
        email: The engineer's email address, if the provider supplied one.
        display_name: The engineer's display name, if the provider supplied one.
    """

    id: uuid.UUID
    email: str | None
    display_name: str | None


@dataclass(frozen=True)
class AuthenticatedSession:
    """A valid session and the engineer it belongs to.

    Attributes:
        id: The session's ID; not the session token.
        engineer: The authenticated engineer.
        csrf_token: The token that state-changing requests in this session must present.
    """

    id: uuid.UUID
    engineer: AuthenticatedEngineer
    csrf_token: str = field(repr=False)


@dataclass(frozen=True)
class PendingLogin:
    """The secrets of a login in progress, read back at the callback."""

    nonce: str = field(repr=False)
    code_verifier: str = field(repr=False)


@dataclass(frozen=True)
class NewSession:
    """A session just created at login.

    Attributes:
        id: The session's ID.
        token: The session token for the browser cookie; it is not stored.
    """

    id: uuid.UUID
    token: str = field(repr=False)


def hash_token(token: str) -> str:
    """Return the hex-encoded SHA-256 digest under which a token is stored.

    Args:
        token: A session token or OAuth ``state`` value.

    Returns:
        The token's digest.
    """
    return hashlib.sha256(token.encode()).hexdigest()


def save_login_request(session: Session, *, state: str, nonce: str, code_verifier: str) -> None:
    """Store a new login request and delete expired ones.

    Args:
        session: The database session; the caller commits.
        state: The login's OAuth ``state`` value; only its hash is stored.
        nonce: The login's nonce.
        code_verifier: The login's PKCE code verifier.
    """
    session.execute(delete(LoginRequest).where(LoginRequest.expires_at <= func.now()))
    session.add(
        LoginRequest(
            state_hash=hash_token(state),
            nonce=nonce,
            code_verifier=code_verifier,
            expires_at=func.now() + LOGIN_REQUEST_LIFETIME,
        )
    )


def consume_login_request(session: Session, state: str) -> PendingLogin | None:
    """Delete an unexpired login request and return its secrets.

    Concurrent callers cannot both consume the same request.

    Args:
        session: The database session; the caller commits.
        state: The OAuth ``state`` value from the callback.

    Returns:
        The login's secrets, or ``None`` if no unexpired login request has this state.
    """
    row = session.execute(
        delete(LoginRequest)
        .where(LoginRequest.state_hash == hash_token(state), LoginRequest.expires_at > func.now())
        .returning(LoginRequest.nonce, LoginRequest.code_verifier)
    ).one_or_none()
    return None if row is None else PendingLogin(nonce=row.nonce, code_verifier=row.code_verifier)


def find_engineer_id(session: Session, identity: OidcIdentity) -> uuid.UUID | None:
    """Return the ID of the existing engineer with an OIDC identity.

    Args:
        session: The database session.
        identity: The identity from a validated ID token.

    Returns:
        The engineer's internal ID, or ``None`` if no engineer has this identity.
    """
    return session.scalar(
        select(Engineer.id).where(
            Engineer.oidc_issuer == identity.issuer, Engineer.oidc_subject == identity.subject
        )
    )


def upsert_engineer(session: Session, identity: OidcIdentity) -> uuid.UUID:
    """Create or update the engineer with a validated OIDC identity.

    Args:
        session: The database session; the caller commits.
        identity: The identity from a validated ID token.

    Returns:
        The engineer's internal ID.
    """
    statement = insert(Engineer).values(
        id=uuid.uuid4(),
        oidc_issuer=identity.issuer,
        oidc_subject=identity.subject,
        email=identity.email,
        display_name=identity.display_name,
    )
    statement = statement.on_conflict_do_update(
        constraint="uq_engineers_oidc_identity",
        set_={
            "email": statement.excluded.email,
            "display_name": statement.excluded.display_name,
            "last_login_at": func.now(),
        },
    ).returning(Engineer.id)
    return session.execute(statement).scalar_one()


def create_session(session: Session, engineer_id: uuid.UUID, lifetime: timedelta) -> NewSession:
    """Create a session for an engineer and delete expired sessions.

    Args:
        session: The database session; the caller commits.
        engineer_id: The authenticated engineer's ID.
        lifetime: How long the session stays valid.

    Returns:
        The new session, including the token for the browser cookie.
    """
    session.execute(delete(EngineerSession).where(EngineerSession.expires_at <= func.now()))
    token = generate_secret()
    engineer_session = EngineerSession(
        token_hash=hash_token(token),
        engineer_id=engineer_id,
        csrf_token=generate_secret(),
        expires_at=func.now() + lifetime,
    )
    session.add(engineer_session)
    session.flush()
    return NewSession(id=engineer_session.id, token=token)


def get_authenticated_session(session: Session, token: str) -> AuthenticatedSession | None:
    """Return the unexpired session for a session token.

    Args:
        session: The database session.
        token: The session token from the browser cookie.

    Returns:
        The session, or ``None`` if the token is unknown, expired, or logged out.
    """
    row = session.execute(
        select(EngineerSession.id, EngineerSession.csrf_token, Engineer)
        .join(Engineer, Engineer.id == EngineerSession.engineer_id)
        .where(
            EngineerSession.token_hash == hash_token(token),
            EngineerSession.expires_at > func.now(),
        )
    ).one_or_none()
    if row is None:
        return None
    engineer = AuthenticatedEngineer(
        id=row.Engineer.id, email=row.Engineer.email, display_name=row.Engineer.display_name
    )
    return AuthenticatedSession(id=row.id, engineer=engineer, csrf_token=row.csrf_token)


def is_session_active(session: Session, session_id: uuid.UUID) -> bool:
    """Return whether a session still exists and has not expired.

    Long-lived responses, such as event streams, use this to stop when their
    session expires or is logged out.

    Args:
        session: The database session.
        session_id: The engineer session's ID.

    Returns:
        ``True`` if the session is still valid.
    """
    found = session.scalar(
        select(EngineerSession.id).where(
            EngineerSession.id == session_id, EngineerSession.expires_at > func.now()
        )
    )
    return found is not None


def delete_session(session: Session, token: str) -> None:
    """Delete the session for a session token, if it exists.

    Args:
        session: The database session; the caller commits.
        token: The session token from the browser cookie.
    """
    session.execute(delete(EngineerSession).where(EngineerSession.token_hash == hash_token(token)))
