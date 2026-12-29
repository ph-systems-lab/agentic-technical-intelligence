"""Create domain schemas.

Creates the logical domain schemas defined in ARCHITECTURE.md and ADR-005.

Revision ID: 0001
Revises:
Create Date: 2026-11-03 14:20:42.701293

"""

from collections.abc import Sequence

from alembic import op
from sqlalchemy.schema import CreateSchema, DropSchema

# revision identifiers, used by Alembic.
revision: str = "0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMAS = (
    "customers",
    "api_management",
    "documentation",
    "incidents",
    "investigations",
    "identity",
    "audit",
)


def upgrade() -> None:
    """Upgrade schema."""
    for schema in SCHEMAS:
        op.execute(CreateSchema(schema))


def downgrade() -> None:
    """Downgrade schema."""
    # DROP SCHEMA defaults to RESTRICT, so this fails rather than deleting data
    # if a later migration's tables still exist in a schema.
    for schema in reversed(SCHEMAS):
        op.execute(DropSchema(schema))
