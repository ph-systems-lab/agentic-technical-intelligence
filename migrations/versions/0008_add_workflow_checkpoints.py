"""Add LangGraph workflow checkpoint tables.

Creates the tables of LangGraph's official PostgreSQL checkpoint saver in the
``investigations`` schema by running the saver's own ``setup()``, so their
structure stays exactly what the installed library expects. Each
investigation's workflow is one checkpoint thread, identified by the
investigation's ID. Job ownership, leases, and retries stay in the jobs table.

``setup()`` creates indexes concurrently, which PostgreSQL does not allow in a
transaction, so it runs in an autocommit block. Offline SQL generation
(``alembic upgrade --sql``) emits the same official statements instead. It records the library's own
schema versions and is safe to run again: a later revision can call it again
to apply schema changes from a newer library version.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-07 12:00:00.000000

"""

from collections.abc import Sequence

import psycopg
from alembic import op
from langgraph.checkpoint.postgres import PostgresSaver

from agentic_technical_intelligence.investigations.checkpoints import (
    CHECKPOINT_SCHEMA,
    CHECKPOINT_TABLES,
)

# revision identifiers, used by Alembic.
revision: str = "0008"
down_revision: str | Sequence[str] | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    if op.get_context().as_sql:
        _emit_official_schema_sql()
        return
    with op.get_context().autocommit_block():
        driver_connection = op.get_bind().connection.driver_connection
        if not isinstance(driver_connection, psycopg.Connection):
            raise RuntimeError("Checkpoint tables require a psycopg connection.")
        [original] = driver_connection.execute("SHOW search_path").fetchone() or [""]
        # The saver creates its tables in the first schema of the search path.
        driver_connection.execute(
            "SELECT set_config('search_path', %s, false)", (CHECKPOINT_SCHEMA,)
        )
        try:
            PostgresSaver(driver_connection).setup()
        finally:
            driver_connection.execute("SELECT set_config('search_path', %s, false)", (original,))


def _emit_official_schema_sql() -> None:
    """Emit, for ``alembic upgrade --sql``, the statements ``setup()`` runs on a new database.

    These are the official saver's own schema statements, recorded with their
    versions as ``setup()`` records them, so a later ``setup()`` recognizes the
    schema as current.
    """
    op.execute(f"SET search_path TO {CHECKPOINT_SCHEMA}")
    with op.get_context().autocommit_block():
        for version, statement in enumerate(PostgresSaver.MIGRATIONS):
            # Alembic terminates each statement itself.
            op.execute(statement.strip().removesuffix(";"))
            op.execute(f"INSERT INTO checkpoint_migrations (v) VALUES ({version})")
    op.execute("RESET search_path")


def downgrade() -> None:
    """Downgrade schema.

    Deletes all workflow checkpoints; interrupted workflows restart from the
    beginning on their next execution.
    """
    for table in CHECKPOINT_TABLES:
        op.drop_table(table, schema=CHECKPOINT_SCHEMA)
