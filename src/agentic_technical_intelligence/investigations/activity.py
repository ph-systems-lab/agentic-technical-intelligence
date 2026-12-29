"""Investigation activity: workflow progress shown to engineers, and its durable storage.

An activity event records that the workflow reached a point engineers should
see, such as starting a phase that produces no evidence. It carries only its
kind, a stable identifier the workflow defines, never content: no model
output, evidence, or reasoning. What the kinds mean is the workflow's
business; this module stores and orders them.

Activity is recorded like evidence: a step adds events to the ``activity``
channel of its checkpointed state, and the lease-fenced checkpoint saver stores
the events the official saver retains in the ``investigations.activity_events``
table, in the same transaction as the step's writes; see ``checkpoints``. A step
that adds an event when it finishes announces the phase that follows it. Task
writes are saved in the background, so the event may be stored just after that
phase starts. Steps must not write to the database, because an interrupted
step runs again and records new events; only the writes the saver retains are
stored, so an interrupted step's events never are. Each event has an ID
assigned when it is recorded, so storing it again is a no-op.

Each row's customer is read from the investigation itself when it is stored,
never from workflow state.
"""

import re
import uuid
from collections.abc import Iterable
from typing import Any, TypedDict

import psycopg

# The workflow state channel that accumulates activity.
ACTIVITY_CHANNEL = "activity"

# Activity kinds are stable identifiers, not text; the table enforces the same pattern.
ACTIVITY_KIND_PATTERN = "^[a-z][a-z0-9_]*$"
ACTIVITY_KIND_MAX_LENGTH = 64


class Activity(TypedDict):
    """An activity event recorded by the workflow.

    Attributes:
        id: The event's unique ID, assigned when it is recorded.
        kind: What happened, as an identifier the workflow defines.
    """

    id: str
    kind: str


def new_activity(kind: str) -> Activity:
    """Return a new activity event of a kind.

    Args:
        kind: What happened, as an identifier the workflow defines.

    Returns:
        The event, with a new, unique ID.

    Raises:
        ValueError: If the kind is not a lowercase identifier of at most
            ``ACTIVITY_KIND_MAX_LENGTH`` characters.
    """
    if len(kind) > ACTIVITY_KIND_MAX_LENGTH or not re.fullmatch(ACTIVITY_KIND_PATTERN, kind):
        raise ValueError(f"Invalid activity kind: {kind!r}")
    # A plain string, so checkpoints never reference an enum class of the workflow.
    return Activity(id=str(uuid.uuid4()), kind=str(kind))


# The customer is read from the investigation, so a row cannot name another customer.
_STORE_ACTIVITY_SQL = """
INSERT INTO investigations.activity_events (id, investigation_id, customer_id, kind)
SELECT %(id)s, investigation.id, investigation.customer_id, %(kind)s
FROM investigations.investigations AS investigation
WHERE investigation.id = %(investigation_id)s AND investigation.customer_id IS NOT NULL
ON CONFLICT (id) DO NOTHING
"""


class ActivityStorageError(Exception):
    """Raised when activity cannot be stored for its investigation."""


def store_activity(
    connection: psycopg.Connection[Any],
    investigation_id: uuid.UUID,
    records: Iterable[Activity],
) -> int:
    """Store activity events of an investigation in order, skipping events already stored.

    Runs in the caller's transaction; the caller commits.

    Args:
        connection: The connection whose transaction stores the events.
        investigation_id: The investigation the events belong to.
        records: The events, as recorded in workflow state, in the order they happened.

    Returns:
        The number of events newly stored.

    Raises:
        ActivityStorageError: If the investigation does not exist or has no
            verified customer.
    """
    stored = 0
    for record in records:
        row = {"id": uuid.UUID(record["id"]), "investigation_id": investigation_id}
        cursor = connection.execute(_STORE_ACTIVITY_SQL, {**row, "kind": record["kind"]})
        if cursor.rowcount == 0 and not _is_stored(connection, investigation_id, row["id"]):
            raise ActivityStorageError(
                f"Investigation {investigation_id} has no verified customer to store activity for."
            )
        stored += cursor.rowcount
    return stored


def _is_stored(
    connection: psycopg.Connection[Any], investigation_id: uuid.UUID, activity_id: uuid.UUID
) -> bool:
    row = connection.execute(
        "SELECT 1 FROM investigations.activity_events WHERE id = %s AND investigation_id = %s",
        (activity_id, investigation_id),
    ).fetchone()
    return row is not None
