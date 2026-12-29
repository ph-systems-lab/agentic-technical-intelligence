"""Create identity tables.

Adds engineers identified by their OIDC issuer and subject, server-side browser
sessions, and OIDC login requests in progress.

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-05 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0006"
down_revision: str | Sequence[str] | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _timestamp_column(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "engineers",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("oidc_issuer", sa.Text(), nullable=False),
        sa.Column("oidc_subject", sa.Text(), nullable=False),
        sa.Column("email", sa.Text(), nullable=True),
        sa.Column("display_name", sa.Text(), nullable=True),
        _timestamp_column("created_at"),
        _timestamp_column("last_login_at"),
        sa.PrimaryKeyConstraint("id", name="pk_engineers"),
        sa.UniqueConstraint("oidc_issuer", "oidc_subject", name="uq_engineers_oidc_identity"),
        schema="identity",
    )
    op.create_table(
        "sessions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("engineer_id", sa.Uuid(), nullable=False),
        sa.Column("csrf_token", sa.Text(), nullable=False),
        _timestamp_column("created_at"),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["engineer_id"],
            ["identity.engineers.id"],
            name="fk_sessions_engineer_id_engineers",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_sessions"),
        sa.UniqueConstraint("token_hash", name="uq_sessions_token_hash"),
        schema="identity",
    )
    op.create_index(
        "ix_identity_sessions_engineer_id", "sessions", ["engineer_id"], schema="identity"
    )
    op.create_index(
        "ix_identity_sessions_expires_at", "sessions", ["expires_at"], schema="identity"
    )
    op.create_table(
        "login_requests",
        sa.Column("state_hash", sa.String(length=64), nullable=False),
        sa.Column("nonce", sa.Text(), nullable=False),
        sa.Column("code_verifier", sa.Text(), nullable=False),
        _timestamp_column("created_at"),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("state_hash", name="pk_login_requests"),
        schema="identity",
    )
    op.create_index(
        "ix_identity_login_requests_expires_at",
        "login_requests",
        ["expires_at"],
        schema="identity",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes all engineers and sessions, so every engineer must log in again.
    """
    op.drop_table("login_requests", schema="identity")
    op.drop_table("sessions", schema="identity")
    op.drop_table("engineers", schema="identity")
