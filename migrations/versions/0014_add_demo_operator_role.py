"""Add the demo operator role.

Allows the ``demo_operator`` engineer role, which lets an engineer use Demo Mode
where it is enabled. Existing engineers do not get the role.

Revision ID: 0014
Revises: 0013
Create Date: 2026-11-23 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0014"
down_revision: str | Sequence[str] | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _replace_role_check(roles: str) -> None:
    name = "ck_engineer_roles_role"
    op.drop_constraint(name, "engineer_roles", schema="identity", type_="check")
    op.create_check_constraint(name, "engineer_roles", f"role IN ({roles})", schema="identity")


def upgrade() -> None:
    """Upgrade schema."""
    _replace_role_check("'support_engineer', 'admin', 'demo_operator'")


def downgrade() -> None:
    """Downgrade schema.

    Revokes the demo operator role from every engineer.
    """
    op.execute(sa.text("DELETE FROM identity.engineer_roles WHERE role = 'demo_operator'"))
    _replace_role_check("'support_engineer', 'admin'")
