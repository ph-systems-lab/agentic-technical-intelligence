"""Shared FastAPI dependencies."""

from collections.abc import Generator

from sqlalchemy.orm import Session

from agentic_technical_intelligence.database import get_session_factory


def get_session() -> Generator[Session]:
    """Provide a database session for one request.

    Handlers must commit explicitly; uncommitted changes are rolled back when
    the session closes.

    Yields:
        A database session.
    """
    with get_session_factory()() as session:
        yield session
