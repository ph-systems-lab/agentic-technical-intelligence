"""Create the demo schema and its worker interruption table.

Records Demo Mode requests to interrupt the worker executing an investigation,
and when that worker stopped. Demo Mode is local-only, so the table stays empty
elsewhere.

Revision ID: 0015
Revises: 0014
Create Date: 2026-11-25 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.schema import CreateSchema, DropSchema

# revision identifiers, used by Alembic.
revision: str = "0015"
down_revision: str | Sequence[str] | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute(CreateSchema("demo"))
    op.create_table(
        "worker_interruptions",
        sa.Column("investigation_id", sa.Uuid(), nullable=False),
        sa.Column("job_id", sa.BigInteger(), nullable=False),
        sa.Column("requested_by_engineer_id", sa.Uuid(), nullable=False),
        sa.Column("requested_attempt", sa.Integer(), nullable=False),
        sa.Column(
            "requested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("interrupted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("interrupted_attempt", sa.Integer(), nullable=True),
        sa.CheckConstraint(
            "(interrupted_at IS NULL) = (interrupted_attempt IS NULL)",
            name="ck_worker_interruptions_interrupted",
        ),
        sa.ForeignKeyConstraint(
            ["investigation_id"],
            ["investigations.investigations.id"],
            name="fk_worker_interruptions_investigation_id_investigations",
        ),
        sa.ForeignKeyConstraint(
            ["job_id"], ["investigations.jobs.id"], name="fk_worker_interruptions_job_id_jobs"
        ),
        sa.ForeignKeyConstraint(
            ["requested_by_engineer_id"],
            ["identity.engineers.id"],
            name="fk_worker_interruptions_requested_by_engineer_id_engineers",
        ),
        sa.PrimaryKeyConstraint("investigation_id", name="pk_worker_interruptions"),
        schema="demo",
    )
    op.create_index(
        "ix_worker_interruptions_pending_job_id",
        "worker_interruptions",
        ["job_id"],
        schema="demo",
        postgresql_where=sa.text("interrupted_at IS NULL"),
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes the record of demo worker interruptions.
    """
    op.drop_index("ix_worker_interruptions_pending_job_id", "worker_interruptions", schema="demo")
    op.drop_table("worker_interruptions", schema="demo")
    op.execute(DropSchema("demo"))
