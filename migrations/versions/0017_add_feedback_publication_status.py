"""Record the Phoenix publication status of investigation feedback.

Adds nullable columns describing the last attempt to publish each rating to
Phoenix, for operational troubleshooting. Existing feedback has never been
published, so its columns stay ``NULL``.

Revision ID: 0017
Revises: 0016
Create Date: 2026-11-27 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0017"
down_revision: str | Sequence[str] | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

PUBLICATION_COLUMNS = (
    sa.Column("publication_status", sa.String(length=32), nullable=True),
    sa.Column("publication_error", sa.String(length=64), nullable=True),
    sa.Column("published_rating", sa.String(length=32), nullable=True),
    sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
)


def upgrade() -> None:
    """Upgrade schema."""
    for column in PUBLICATION_COLUMNS:
        op.add_column("feedback", column, schema="investigations")
    op.create_check_constraint(
        "ck_feedback_publication_status",
        "feedback",
        "publication_status IN ('published', 'failed', 'no_trace', 'disabled')",
        schema="investigations",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes the recorded publication status of all feedback; the ratings are kept.
    """
    op.drop_constraint(
        "ck_feedback_publication_status", "feedback", schema="investigations", type_="check"
    )
    for column in reversed(PUBLICATION_COLUMNS):
        op.drop_column("feedback", column.name, schema="investigations")
