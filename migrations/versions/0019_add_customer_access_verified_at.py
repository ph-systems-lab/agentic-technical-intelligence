"""Record when a worker first verified the engineer's access to an investigation's customer.

Adds a nullable timestamp to ``investigations.investigations``. Existing
investigations keep ``NULL``: their verification is recorded only as evidence,
which is not changed.

Revision ID: 0019
Revises: 0018
Create Date: 2026-12-08 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0019"
down_revision: str | Sequence[str] | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "investigations",
        sa.Column("customer_access_verified_at", sa.DateTime(timezone=True), nullable=True),
        schema="investigations",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes the recorded verification times; the investigations are kept.
    """
    op.drop_column("investigations", "customer_access_verified_at", schema="investigations")
