"""Add customers, engineer roles, and customer access assignments.

Creates customer accounts in the ``customers`` schema, engineer roles and
engineer-to-customer access assignments in the ``identity`` schema, and links
each investigation to its verified customer and the engineer who started it.
Investigations and jobs that the worker refuses to execute because their
initiating engineer is not authorized become ``failed``.

Existing engineers get no roles and no assignments, so they cannot access any
customer until access is granted explicitly. Existing investigations only have
an unverified ``customer_reference`` and keep a ``NULL`` ``customer_id`` and
``created_by_engineer_id``; no engineer may access them, and the worker fails
their jobs instead of executing them.

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-06 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: str | Sequence[str] | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _created_at_column() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def _replace_status_checks(investigation_statuses: str, job_statuses: str) -> None:
    for table, statuses in (("investigations", investigation_statuses), ("jobs", job_statuses)):
        name = f"ck_{table}_status"
        op.drop_constraint(name, table, schema="investigations", type_="check")
        op.create_check_constraint(name, table, f"status IN ({statuses})", schema="investigations")


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "customers",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("reference", sa.String(length=100), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        _created_at_column(),
        sa.PrimaryKeyConstraint("id", name="pk_customers"),
        sa.UniqueConstraint("reference", name="uq_customers_reference"),
        schema="customers",
    )
    op.create_table(
        "engineer_roles",
        sa.Column("engineer_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["engineer_id"],
            ["identity.engineers.id"],
            name="fk_engineer_roles_engineer_id_engineers",
            ondelete="CASCADE",
        ),
        sa.Column("role", sa.String(length=32), nullable=False),
        _created_at_column(),
        sa.CheckConstraint("role IN ('support_engineer', 'admin')", name="ck_engineer_roles_role"),
        sa.PrimaryKeyConstraint("engineer_id", "role", name="pk_engineer_roles"),
        schema="identity",
    )
    op.create_table(
        "customer_access_assignments",
        sa.Column("engineer_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["engineer_id"],
            ["identity.engineers.id"],
            name="fk_customer_access_assignments_engineer_id_engineers",
            ondelete="CASCADE",
        ),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        _created_at_column(),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customers.id"],
            name="fk_customer_access_assignments_customer_id_customers",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "engineer_id", "customer_id", name="pk_customer_access_assignments"
        ),
        schema="identity",
    )
    op.create_index(
        "ix_identity_customer_access_assignments_customer_id",
        "customer_access_assignments",
        ["customer_id"],
        schema="identity",
    )
    op.add_column(
        "investigations",
        sa.Column("customer_id", sa.Uuid(), nullable=True),
        schema="investigations",
    )
    op.create_foreign_key(
        "fk_investigations_customer_id_customers",
        "investigations",
        "customers",
        ["customer_id"],
        ["id"],
        source_schema="investigations",
        referent_schema="customers",
    )
    op.create_index(
        "ix_investigations_investigations_customer_id",
        "investigations",
        ["customer_id"],
        schema="investigations",
    )
    op.add_column(
        "investigations",
        sa.Column("created_by_engineer_id", sa.Uuid(), nullable=True),
        schema="investigations",
    )
    op.create_foreign_key(
        "fk_investigations_created_by_engineer_id_engineers",
        "investigations",
        "engineers",
        ["created_by_engineer_id"],
        ["id"],
        source_schema="investigations",
        referent_schema="identity",
    )
    _replace_status_checks(
        "'pending', 'running', 'completed', 'failed'", "'queued', 'running', 'completed', 'failed'"
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes all customers, roles, and access assignments, and unlinks
    investigations from their customers and initiating engineers;
    ``customer_reference`` is kept. Fails, rather than rewriting data, if any
    investigation or job is ``failed``.
    """
    _replace_status_checks("'pending', 'running', 'completed'", "'queued', 'running', 'completed'")
    # Dropping the columns also drops their index and foreign keys.
    op.drop_column("investigations", "created_by_engineer_id", schema="investigations")
    op.drop_column("investigations", "customer_id", schema="investigations")
    op.drop_table("customer_access_assignments", schema="identity")
    op.drop_table("engineer_roles", schema="identity")
    op.drop_table("customers", schema="customers")
