"""Create the investigation diagnoses table.

Stores the accepted, evidence-backed diagnosis of each completed
investigation. Investigations completed earlier keep their text result and
have no diagnosis.

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-10 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0010"
down_revision: str | Sequence[str] | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "diagnoses",
        sa.Column("investigation_id", sa.Uuid(), nullable=False),
        sa.Column("confidence", sa.String(length=32), nullable=False),
        sa.Column("content", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "confidence IN ('high', 'moderate', 'low', 'insufficient_evidence')",
            name="ck_diagnoses_confidence",
        ),
        sa.ForeignKeyConstraint(
            ["investigation_id"],
            ["investigations.investigations.id"],
            name="fk_diagnoses_investigation_id_investigations",
        ),
        sa.PrimaryKeyConstraint("investigation_id", name="pk_diagnoses"),
        schema="investigations",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes all stored diagnoses; investigations keep their text results.
    """
    op.drop_table("diagnoses", schema="investigations")
