"""Add job leases.

Adds lease ownership, expiry, and attempt counts to jobs. Jobs left running
before leases existed are given an already-expired lease so a worker recovers
them.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-06 09:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "jobs", sa.Column("lease_token", sa.Uuid(), nullable=True), schema="investigations"
    )
    op.add_column(
        "jobs",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        schema="investigations",
    )
    op.add_column(
        "jobs",
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        schema="investigations",
    )
    op.execute(
        "UPDATE investigations.jobs "
        "SET lease_token = gen_random_uuid(), lease_expires_at = now(), attempts = 1 "
        "WHERE status = 'running'"
    )
    op.execute("UPDATE investigations.jobs SET attempts = 1 WHERE status = 'completed'")
    op.create_check_constraint(
        "ck_jobs_lease",
        "jobs",
        "(status = 'running' AND lease_token IS NOT NULL AND lease_expires_at IS NOT NULL)"
        " OR (status <> 'running' AND lease_token IS NULL AND lease_expires_at IS NULL)",
        schema="investigations",
    )
    op.create_index(
        "ix_jobs_running_lease_expires_at",
        "jobs",
        ["lease_expires_at"],
        schema="investigations",
        postgresql_where=sa.text("status = 'running'"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_jobs_running_lease_expires_at", table_name="jobs", schema="investigations")
    op.drop_constraint("ck_jobs_lease", "jobs", schema="investigations", type_="check")
    op.drop_column("jobs", "attempts", schema="investigations")
    op.drop_column("jobs", "lease_expires_at", schema="investigations")
    op.drop_column("jobs", "lease_token", schema="investigations")
