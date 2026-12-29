"""Create the append-only authentication audit event table.

Adds ``audit.authentication_events`` for logins, logouts, and CSRF
validation failures. Rows hold only fixed codes and internal IDs, and each
event type can fail only for its own reasons. A trigger
rejects updating, deleting, or truncating audit rows. It guards against
changes through the application, but the owning database role can disable or
drop it, so it is not tamper-proof. Existing databases get an empty table.

Revision ID: 0018
Revises: 0017
Create Date: 2026-12-04 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0018"
down_revision: str | Sequence[str] | None = "0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EVENT_TYPES = "'login', 'logout', 'csrf_validation'"
OUTCOMES = "'success', 'failure'"
LOGIN_REASONS = (
    "'provider_unavailable', 'provider_error', 'missing_callback_parameters', "
    "'state_mismatch', 'login_request_invalid', 'code_exchange_failed', 'storage_unavailable'"
)
REASONS = f"{LOGIN_REASONS}, 'csrf_token_invalid'"
# Each event type fails only for its own reasons, and CSRF validation is audited only on failure.
# "reason IS NOT NULL" keeps a failure clause false rather than NULL, which a check accepts.
EVENT_REASON_CONDITION = (
    "(reason IS NULL AND event_type <> 'csrf_validation')"
    f" OR (reason IS NOT NULL AND event_type = 'login' AND reason IN ({LOGIN_REASONS}))"
    " OR (reason IS NOT NULL AND event_type = 'logout' AND reason = 'storage_unavailable')"
    " OR (reason IS NOT NULL AND event_type = 'csrf_validation'"
    " AND reason = 'csrf_token_invalid')"
)

CREATE_REJECT_CHANGE_FUNCTION = """
CREATE FUNCTION audit.reject_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Audit records are append-only: % on %.% is not allowed.',
        TG_OP, TG_TABLE_SCHEMA, TG_TABLE_NAME
        USING ERRCODE = 'insufficient_privilege';
END;
$$
"""
CREATE_ROW_TRIGGER = """
CREATE TRIGGER authentication_events_reject_change
BEFORE UPDATE OR DELETE ON audit.authentication_events
FOR EACH ROW EXECUTE FUNCTION audit.reject_change()
"""
CREATE_TRUNCATE_TRIGGER = """
CREATE TRIGGER authentication_events_reject_truncate
BEFORE TRUNCATE ON audit.authentication_events
FOR EACH STATEMENT EXECUTE FUNCTION audit.reject_change()
"""


def upgrade() -> None:
    """Upgrade schema."""
    # op.f stops the naming convention from prefixing these complete check names again.
    op.create_table(
        "authentication_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("event_type", sa.String(length=32), nullable=False),
        sa.Column("outcome", sa.String(length=16), nullable=False),
        sa.Column("reason", sa.String(length=32), nullable=True),
        sa.Column("engineer_id", sa.Uuid(), nullable=True),
        sa.Column("session_id", sa.Uuid(), nullable=True),
        sa.CheckConstraint(
            f"event_type IN ({EVENT_TYPES})", name=op.f("ck_authentication_events_event_type")
        ),
        sa.CheckConstraint(
            f"outcome IN ({OUTCOMES})", name=op.f("ck_authentication_events_outcome")
        ),
        sa.CheckConstraint(f"reason IN ({REASONS})", name=op.f("ck_authentication_events_reason")),
        sa.CheckConstraint(
            "(outcome = 'failure') = (reason IS NOT NULL)",
            name=op.f("ck_authentication_events_failure_reason"),
        ),
        sa.CheckConstraint(
            "outcome = 'failure' OR engineer_id IS NOT NULL",
            name=op.f("ck_authentication_events_success_actor"),
        ),
        sa.CheckConstraint(
            EVENT_REASON_CONDITION, name=op.f("ck_authentication_events_event_reason")
        ),
        sa.PrimaryKeyConstraint("id", name="pk_authentication_events"),
        schema="audit",
    )
    op.create_index(
        "ix_audit_authentication_events_occurred_at",
        "authentication_events",
        ["occurred_at"],
        schema="audit",
    )
    op.create_index(
        "ix_audit_authentication_events_engineer_id",
        "authentication_events",
        ["engineer_id", "occurred_at"],
        schema="audit",
    )
    op.execute(CREATE_REJECT_CHANGE_FUNCTION)
    op.execute(CREATE_ROW_TRIGGER)
    op.execute(CREATE_TRUNCATE_TRIGGER)


def downgrade() -> None:
    """Downgrade schema.

    Deletes all authentication audit events.
    """
    op.drop_table("authentication_events", schema="audit")
    op.execute("DROP FUNCTION audit.reject_change()")
