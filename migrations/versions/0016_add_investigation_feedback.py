"""Record diagnosis run metadata and create the investigation feedback table.

Adds nullable columns describing the execution attempt that completed each
investigation. Existing diagnoses keep ``NULL`` values: their run metadata was
never recorded and is not reconstructed. Creates the table of engineers'
accuracy feedback, which starts empty.

Revision ID: 0016
Revises: 0015
Create Date: 2026-11-26 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0016"
down_revision: str | Sequence[str] | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

DIAGNOSIS_COLUMNS = (
    sa.Column("trace_id", sa.String(length=32), nullable=True),
    sa.Column("span_id", sa.String(length=16), nullable=True),
    sa.Column("workflow_version", sa.Integer(), nullable=True),
    sa.Column("application_version", sa.String(length=64), nullable=True),
    sa.Column("configured_inference_provider", sa.String(length=64), nullable=True),
    sa.Column("configured_inference_model", sa.Text(), nullable=True),
)


def upgrade() -> None:
    """Upgrade schema."""
    for column in DIAGNOSIS_COLUMNS:
        op.add_column("diagnoses", column, schema="investigations")
    op.create_table(
        "feedback",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("investigation_id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        sa.Column("engineer_id", sa.Uuid(), nullable=False),
        sa.Column("rating", sa.String(length=32), nullable=False),
        sa.Column("data_origin", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "rating IN ('correct', 'partially_correct', 'incorrect')",
            name="ck_feedback_rating",
        ),
        sa.CheckConstraint(
            "data_origin IN ('synthetic', 'demo', 'unknown')",
            name="ck_feedback_data_origin",
        ),
        sa.ForeignKeyConstraint(
            ["investigation_id"],
            ["investigations.investigations.id"],
            name="fk_feedback_investigation_id_investigations",
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"], ["customers.customers.id"], name="fk_feedback_customer_id_customers"
        ),
        sa.ForeignKeyConstraint(
            ["engineer_id"], ["identity.engineers.id"], name="fk_feedback_engineer_id_engineers"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_feedback"),
        sa.UniqueConstraint("investigation_id", "engineer_id", name="uq_feedback_investigation_id"),
        schema="investigations",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes all feedback and the recorded run metadata of diagnoses.
    """
    op.drop_table("feedback", schema="investigations")
    for column in reversed(DIAGNOSIS_COLUMNS):
        op.drop_column("diagnoses", column.name, schema="investigations")
