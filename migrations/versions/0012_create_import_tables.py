"""Create integration and import job tables.

Creates customer integrations with external systems and customer data import
jobs in the ``api_management`` schema. No integration connection settings,
credentials, or tokens are stored. Existing databases get empty tables.

Revision ID: 0012
Revises: 0011
Create Date: 2026-11-11 15:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0012"
down_revision: str | Sequence[str] | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INTEGRATION_STATUSES = "'active', 'paused', 'disconnected'"
IMPORT_STATUSES = "'queued', 'running', 'succeeded', 'partially_succeeded', 'failed'"
FAILED_IMPORT_STATUSES = "'failed', 'partially_succeeded'"
FINISHED_IMPORT_STATUSES = "'succeeded', 'failed', 'partially_succeeded'"
FAILURE_REASONS = (
    "'invalid_file', 'schema_mismatch', 'validation_errors', 'source_authentication_failed', "
    "'source_unavailable', 'timeout', 'internal_error'"
)


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "integrations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(f"status IN ({INTEGRATION_STATUSES})", name="ck_integrations_status"),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customers.id"],
            name="fk_integrations_customer_id_customers",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_integrations"),
        sa.UniqueConstraint("id", "customer_id", name="uq_integrations_id"),
        schema="api_management",
    )
    op.create_index(
        "ix_api_management_integrations_customer_id",
        "integrations",
        ["customer_id"],
        schema="api_management",
    )
    op.create_table(
        "import_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        sa.Column("integration_id", sa.Uuid(), nullable=True),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("failure_reason", sa.String(length=64), nullable=True),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.Column("rows_total", sa.Integer(), nullable=True),
        sa.Column("rows_imported", sa.Integer(), nullable=True),
        sa.Column("rows_rejected", sa.Integer(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(f"status IN ({IMPORT_STATUSES})", name="ck_import_jobs_status"),
        sa.CheckConstraint(
            f"failure_reason IN ({FAILURE_REASONS})", name="ck_import_jobs_failure_reason"
        ),
        sa.CheckConstraint(
            f"(failure_reason IS NOT NULL) = (status IN ({FAILED_IMPORT_STATUSES}))",
            name="ck_import_jobs_failure_reason_status",
        ),
        sa.CheckConstraint(
            f"(finished_at IS NOT NULL) = (status IN ({FINISHED_IMPORT_STATUSES}))",
            name="ck_import_jobs_finished_at_status",
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customers.id"],
            name="fk_import_jobs_customer_id_customers",
        ),
        # An import can only reference an integration of its own customer.
        sa.ForeignKeyConstraint(
            ["integration_id", "customer_id"],
            ["api_management.integrations.id", "api_management.integrations.customer_id"],
            name="fk_import_jobs_integration_id_integrations",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_import_jobs"),
        schema="api_management",
    )
    op.create_index(
        "ix_api_management_import_jobs_customer_id",
        "import_jobs",
        ["customer_id", "created_at"],
        schema="api_management",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes all integrations and import jobs.
    """
    op.drop_table("import_jobs", schema="api_management")
    op.drop_table("integrations", schema="api_management")
