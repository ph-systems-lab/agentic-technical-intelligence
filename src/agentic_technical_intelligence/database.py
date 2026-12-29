"""Database engine and session management."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from functools import cache

from sqlalchemy import Engine, MetaData, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DATABASE_URL_ENV_VAR = "DATABASE_URL"

# Upper bound for establishing a connection, so an unresponsive server cannot block callers.
CONNECT_TIMEOUT_SECONDS = 5

# Deterministic constraint names keep models and Alembic migrations in agreement.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base class for ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def get_database_url() -> str:
    """Return the database URL configured in the environment.

    Returns:
        The SQLAlchemy database URL, for example
        ``postgresql+psycopg://user:password@localhost:5432/dbname``.

    Raises:
        RuntimeError: If ``DATABASE_URL`` is not set or is empty.
    """
    url = os.environ.get(DATABASE_URL_ENV_VAR)
    if not url:
        raise RuntimeError(f"The {DATABASE_URL_ENV_VAR} environment variable is not set.")
    return url


@cache
def get_engine() -> Engine:
    """Return the process-wide SQLAlchemy engine, creating it on first use.

    Connection attempts fail after ``CONNECT_TIMEOUT_SECONDS``. SQL parameters are
    left out of exception messages and logs, because they can contain
    authentication secrets and customer data.

    Returns:
        The SQLAlchemy engine for the configured database.

    Raises:
        RuntimeError: If ``DATABASE_URL`` is not set or is empty.
    """
    return create_engine(
        get_database_url(),
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args={"connect_timeout": CONNECT_TIMEOUT_SECONDS},
    )


@cache
def get_session_factory() -> sessionmaker[Session]:
    """Return the process-wide session factory bound to ``get_engine()``.

    Returns:
        A session factory whose sessions keep loaded attributes after commit.

    Raises:
        RuntimeError: If ``DATABASE_URL`` is not set or is empty.
    """
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


@contextmanager
def session_scope() -> Generator[Session]:
    """Provide a transactional session.

    Commits when the block exits normally, rolls back if it raises, and
    always closes the session.

    Yields:
        A database session.

    Raises:
        RuntimeError: If ``DATABASE_URL`` is not set or is empty.
    """
    with get_session_factory().begin() as session:
        yield session
