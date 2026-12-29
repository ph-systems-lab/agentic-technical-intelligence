"""Create the investigation activity table.

Stores the activity events of investigations' workflows: progress that engineers
see but that is not evidence, such as starting a phase. Each row names its
investigation, that investigation's verified customer, and the event's kind, a
stable identifier the workflow defines; rows carry no content.
``sequence_number`` orders events stored in the same transaction. Existing
investigations have no activity: nothing is reconstructed.

Revision ID: 0021
Revises: 0020
Create Date: 2026-12-09 18:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0021"
down_revision: str | Sequence[str] | None = "0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "activity_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("investigation_id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("sequence_number", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("kind ~ '^[a-z][a-z0-9_]*$'", name="ck_activity_events_kind"),
        sa.ForeignKeyConstraint(
            ["investigation_id"],
            ["investigations.investigations.id"],
            name="fk_activity_events_investigation_id_investigations",
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customers.id"],
            name="fk_activity_events_customer_id_customers",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_activity_events"),
        schema="investigations",
    )
    op.create_index(
        "ix_investigations_activity_events_investigation_id",
        "activity_events",
        ["investigation_id"],
        schema="investigations",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes all stored activity; activity recorded in workflow checkpoints remains there.
    """
    op.drop_index(
        "ix_investigations_activity_events_investigation_id",
        "activity_events",
        schema="investigations",
    )
    op.drop_table("activity_events", schema="investigations")
