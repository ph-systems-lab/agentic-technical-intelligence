"""Alembic migration environment."""

from collections.abc import Mapping
from logging.config import fileConfig
from typing import Any

from alembic import context
from sqlalchemy import Connection, create_engine, pool

# Model modules are imported so their tables are registered on Base.metadata.
from agentic_technical_intelligence.api_management import models as _api_management_models  # noqa: F401
from agentic_technical_intelligence.audit import models as _audit_models  # noqa: F401
from agentic_technical_intelligence.customers import models as _customer_models  # noqa: F401
from agentic_technical_intelligence.database import Base, get_database_url
from agentic_technical_intelligence.demo import models as _demo_models  # noqa: F401
from agentic_technical_intelligence.identity import models as _identity_models  # noqa: F401
from agentic_technical_intelligence.incidents import models as _incident_models  # noqa: F401
from agentic_technical_intelligence.investigations import models as _investigation_models  # noqa: F401
from agentic_technical_intelligence.investigations.checkpoints import (
    CHECKPOINT_SCHEMA,
    CHECKPOINT_TABLES,
)

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def include_name(name: str | None, type_: str, parent_names: Mapping[Any, str | None]) -> bool:
    """Leave the LangGraph checkpoint saver's tables out of autogenerate comparisons.

    The saver's own setup() owns their structure; see revision 0008.
    """
    return not (
        type_ == "table"
        and name in CHECKPOINT_TABLES
        and parent_names.get("schema_name") == CHECKPOINT_SCHEMA
    )


def run_migrations_offline() -> None:
    """Emit migration SQL to the script output without connecting to the database."""
    context.configure(
        url=get_database_url(),
        target_metadata=target_metadata,
        include_schemas=True,
        include_name=include_name,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def _run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_schemas=True,
        include_name=include_name,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against the database.

    Uses a connection passed in ``config.attributes["connection"]`` when one is
    provided (for example by tests); otherwise connects using ``DATABASE_URL``.
    """
    connection = config.attributes.get("connection")
    if connection is not None:
        _run_migrations(connection)
        return

    engine = create_engine(get_database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        _run_migrations(connection)


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
