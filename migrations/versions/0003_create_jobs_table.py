"""Create jobs table.

Adds the job queue and allows investigations to enter the ``running`` status
when their job is claimed.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-05 09:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _replace_investigation_status_check(condition: str) -> None:
    op.drop_constraint(
        "ck_investigations_status", "investigations", schema="investigations", type_="check"
    )
    op.create_check_constraint(
        "ck_investigations_status", "investigations", condition, schema="investigations"
    )


def upgrade() -> None:
    """Upgrade schema."""
    _replace_investigation_status_check("status IN ('pending', 'running')")
    op.create_table(
        "jobs",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("investigation_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("status IN ('queued', 'running', 'completed')", name="ck_jobs_status"),
        sa.ForeignKeyConstraint(
            ["investigation_id"],
            ["investigations.investigations.id"],
            name="fk_jobs_investigation_id_investigations",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_jobs"),
        schema="investigations",
    )
    op.create_index(
        "ix_jobs_queued",
        "jobs",
        ["id"],
        schema="investigations",
        postgresql_where=sa.text("status = 'queued'"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_jobs_queued", table_name="jobs", schema="investigations")
    op.drop_table("jobs", schema="investigations")
    # Fails, rather than rewriting data, if any investigation is still running.
    _replace_investigation_status_check("status IN ('pending')")
