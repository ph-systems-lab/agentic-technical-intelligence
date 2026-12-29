"""Create API key and API authentication failure tables.

Creates customer API keys and the API requests that failed authentication in
the ``api_management`` schema. No API key values or other credentials are
stored. Existing databases get empty tables.

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-11 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0011"
down_revision: str | Sequence[str] | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FAILURE_REASONS = (
    "'missing_credentials', 'unknown_key', 'revoked_key', 'expired_key', 'insufficient_scope'"
)


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "api_keys",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("key_prefix", sa.String(length=32), nullable=False),
        sa.Column("scopes", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customers.id"],
            name="fk_api_keys_customer_id_customers",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_api_keys"),
        sa.UniqueConstraint("id", "customer_id", name="uq_api_keys_id"),
        schema="api_management",
    )
    op.create_index(
        "ix_api_management_api_keys_customer_id",
        "api_keys",
        ["customer_id"],
        schema="api_management",
    )
    op.create_table(
        "authentication_failures",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        sa.Column("api_key_id", sa.Uuid(), nullable=True),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reason", sa.String(length=32), nullable=False),
        sa.Column("endpoint", sa.Text(), nullable=False),
        sa.CheckConstraint(
            f"reason IN ({FAILURE_REASONS})", name="ck_authentication_failures_reason"
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customers.id"],
            name="fk_authentication_failures_customer_id_customers",
        ),
        # A failure can only reference a key of its own customer.
        sa.ForeignKeyConstraint(
            ["api_key_id", "customer_id"],
            ["api_management.api_keys.id", "api_management.api_keys.customer_id"],
            name="fk_authentication_failures_api_key_id_api_keys",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_authentication_failures"),
        schema="api_management",
    )
    op.create_index(
        "ix_api_management_authentication_failures_customer_id",
        "authentication_failures",
        ["customer_id", "occurred_at"],
        schema="api_management",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes all API keys and authentication failures.
    """
    op.drop_table("authentication_failures", schema="api_management")
    op.drop_table("api_keys", schema="api_management")
