"""Record the outcome of an investigation's semantic diagnosis validation.

Adds a nullable ``validation_outcome`` to ``investigations.investigations``
and a check that it matches the final status: ``unsuccessful`` only on a failed
investigation, ``accepted``, ``unavailable``, or ``not_required`` only on a
completed one. Existing investigations keep ``NULL``: they finished without
semantic validation, and nothing is reconstructed.

Revision ID: 0020
Revises: 0019
Create Date: 2026-12-09 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0020"
down_revision: str | Sequence[str] | None = "0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# The final name; op.f() keeps the naming convention from prefixing it again.
CONSTRAINT = "ck_investigations_validation_outcome"


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "investigations",
        sa.Column("validation_outcome", sa.String(length=32), nullable=True),
        schema="investigations",
    )
    op.create_check_constraint(
        op.f(CONSTRAINT),
        "investigations",
        "validation_outcome IS NULL"
        " OR (validation_outcome = 'unsuccessful' AND status = 'failed')"
        " OR (validation_outcome IN ('accepted', 'unavailable', 'not_required')"
        " AND status = 'completed')",
        schema="investigations",
    )


def downgrade() -> None:
    """Downgrade schema.

    Deletes the recorded validation outcomes; the investigations, their results, and
    their diagnoses are kept.
    """
    op.drop_constraint(op.f(CONSTRAINT), "investigations", schema="investigations", type_="check")
    op.drop_column("investigations", "validation_outcome", schema="investigations")
