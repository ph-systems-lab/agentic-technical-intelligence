"""Create the investigation evidence table.

Stores the original evidence gathered by investigations, independently of
workflow checkpoints and model context. Each row names its investigation and
that investigation's verified customer. Evidence of investigations already in
progress is stored from their next checkpoint write on; evidence recorded
earlier remains only in their checkpoints.

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-09 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0009"
down_revision: str | Sequence[str] | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "evidence",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("investigation_id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("outcome", sa.String(length=32), nullable=True),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("data", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "outcome IS NULL OR outcome IN ('observed', 'unavailable')",
            name="ck_evidence_outcome",
        ),
        sa.ForeignKeyConstraint(
            ["investigation_id"],
            ["investigations.investigations.id"],
            name="fk_evidence_investigation_id_investigations",
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customers.id"],
            name="fk_evidence_customer_id_customers",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_evidence"),
        schema="investigations",
    )
    op.create_index(
        "ix_investigations_evidence_investigation_id",
        "evidence",
        ["investigation_id"],
        schema="investigations",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes all stored evidence; evidence recorded in workflow checkpoints remains there.
    """
    op.drop_index(
        "ix_investigations_evidence_investigation_id", "evidence", schema="investigations"
    )
    op.drop_table("evidence", schema="investigations")
