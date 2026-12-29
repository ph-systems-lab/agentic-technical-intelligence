"""Add investigation results.

Allows investigations to be ``completed`` with a persisted result.

Before this revision, completing a job did not complete its investigation, so an
investigation can be ``running`` with completed jobs and no ``running`` job.
Its ``queued`` sibling jobs, if any, can never be claimed because claiming
requires a ``pending`` investigation, so no worker could ever pick it up again.
For each such investigation, its most recent completed job is reopened as
``running`` with an already-expired lease, so a worker recovers it, executes
it, and completes the investigation with a real result. No job is created,
queued siblings are not modified, and investigations with a ``running`` job are
left to normal lease recovery.

Investigations created before jobs were enqueued on creation can be
``pending`` without any job. Each one gets exactly one ``queued`` job, in
creation order. Investigations that already have jobs are left unchanged, so
running this again creates no duplicates.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-06 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: str | Sequence[str] | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _replace_investigation_status_check(condition: str) -> None:
    op.drop_constraint(
        "ck_investigations_status", "investigations", schema="investigations", type_="check"
    )
    op.create_check_constraint(
        "ck_investigations_status", "investigations", condition, schema="investigations"
    )


# The most recent completed job of each running investigation that has no running job.
REOPEN_JOBS_OF_STRANDED_INVESTIGATIONS = """
UPDATE investigations.jobs
SET status = 'running', lease_token = gen_random_uuid(), lease_expires_at = now(),
    completed_at = NULL
WHERE id IN (
    SELECT max(job.id)
    FROM investigations.jobs AS job
    JOIN investigations.investigations AS investigation
        ON investigation.id = job.investigation_id
    WHERE investigation.status = 'running'
      AND job.status = 'completed'
      AND NOT EXISTS (
          SELECT 1 FROM investigations.jobs AS active
          WHERE active.investigation_id = investigation.id AND active.status = 'running'
      )
    GROUP BY job.investigation_id
)
"""


# One queued job for each pending investigation that has none, oldest investigation first.
ENQUEUE_JOBS_FOR_PENDING_INVESTIGATIONS_WITHOUT_JOBS = """
INSERT INTO investigations.jobs (investigation_id, status)
SELECT investigation.id, 'queued'
FROM investigations.investigations AS investigation
WHERE investigation.status = 'pending'
  AND NOT EXISTS (
      SELECT 1 FROM investigations.jobs AS job WHERE job.investigation_id = investigation.id
  )
ORDER BY investigation.created_at, investigation.id
"""


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "investigations", sa.Column("result", sa.Text(), nullable=True), schema="investigations"
    )
    _replace_investigation_status_check("status IN ('pending', 'running', 'completed')")
    op.create_check_constraint(
        "ck_investigations_result",
        "investigations",
        "status <> 'completed' OR result IS NOT NULL",
        schema="investigations",
    )
    op.execute(REOPEN_JOBS_OF_STRANDED_INVESTIGATIONS)
    op.execute(ENQUEUE_JOBS_FOR_PENDING_INVESTIGATIONS_WITHOUT_JOBS)


def downgrade() -> None:
    """Downgrade schema.

    Reopened jobs are not restored to ``completed``, and jobs created for
    pending investigations are kept; both remain processable.
    """
    op.drop_constraint(
        "ck_investigations_result", "investigations", schema="investigations", type_="check"
    )
    # Fails, rather than rewriting data, if any investigation is completed.
    _replace_investigation_status_check("status IN ('pending', 'running')")
    op.drop_column("investigations", "result", schema="investigations")
