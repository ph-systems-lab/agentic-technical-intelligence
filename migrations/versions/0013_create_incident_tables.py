"""Create service incident tables.

Creates service incidents, the services they affect, the customers affected by
incidents that do not affect all customers, and incident status updates in the
``incidents`` schema. Existing databases get empty tables; synthetic data is
seeded separately for local development.

Revision ID: 0013
Revises: 0012
Create Date: 2026-11-11 22:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0013"
down_revision: str | Sequence[str] | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INCIDENT_STATUSES = "'investigating', 'identified', 'monitoring', 'resolved'"
INCIDENT_IMPACTS = "'minor', 'major', 'critical'"
SERVICES = "'api', 'authentication', 'data_imports', 'integrations', 'dashboards', 'reporting'"


def _incident_foreign_key(table: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        ["incident_id"], ["incidents.incidents.id"], name=f"fk_{table}_incident_id_incidents"
    )


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "incidents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("reference", sa.String(length=32), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("impact", sa.String(length=32), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("affects_all_customers", sa.Boolean(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(f"status IN ({INCIDENT_STATUSES})", name="ck_incidents_status"),
        sa.CheckConstraint(f"impact IN ({INCIDENT_IMPACTS})", name="ck_incidents_impact"),
        sa.CheckConstraint(
            "(resolved_at IS NOT NULL) = (status = 'resolved')",
            name="ck_incidents_resolved_at_status",
        ),
        sa.CheckConstraint("resolved_at >= started_at", name="ck_incidents_resolved_after_start"),
        sa.PrimaryKeyConstraint("id", name="pk_incidents"),
        sa.UniqueConstraint("reference", name="uq_incidents_reference"),
        schema="incidents",
    )
    op.create_table(
        "incident_services",
        sa.Column("incident_id", sa.Uuid(), nullable=False),
        sa.Column("service", sa.String(length=32), nullable=False),
        sa.CheckConstraint(f"service IN ({SERVICES})", name="ck_incident_services_service"),
        _incident_foreign_key("incident_services"),
        sa.PrimaryKeyConstraint("incident_id", "service", name="pk_incident_services"),
        schema="incidents",
    )
    op.create_table(
        "incident_customers",
        sa.Column("incident_id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        _incident_foreign_key("incident_customers"),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customers.id"],
            name="fk_incident_customers_customer_id_customers",
        ),
        sa.PrimaryKeyConstraint("incident_id", "customer_id", name="pk_incident_customers"),
        schema="incidents",
    )
    op.create_index(
        "ix_incidents_incident_customers_customer_id",
        "incident_customers",
        ["customer_id"],
        schema="incidents",
    )
    op.create_table(
        "incident_updates",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("incident_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("posted_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(f"status IN ({INCIDENT_STATUSES})", name="ck_incident_updates_status"),
        _incident_foreign_key("incident_updates"),
        sa.PrimaryKeyConstraint("id", name="pk_incident_updates"),
        schema="incidents",
    )
    op.create_index(
        "ix_incidents_incident_updates_incident_id",
        "incident_updates",
        ["incident_id", "posted_at"],
        schema="incidents",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes all incidents, their affected services and customers, and updates.
    """
    op.drop_table("incident_updates", schema="incidents")
    op.drop_table("incident_customers", schema="incidents")
    op.drop_table("incident_services", schema="incidents")
    op.drop_table("incidents", schema="incidents")
