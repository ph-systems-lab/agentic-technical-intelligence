"""Structured evidence gathered by investigations, and its durable storage.

Workflow steps record evidence in the investigation's checkpointed state, where
it is available to build the model's context, including after recovery. Every
evidence record is also stored in the ``investigations.evidence`` table, the
durable, queryable source of original evidence. Model context may summarize
evidence, but never changes the stored records.

Steps must not write to the database, because an interrupted step runs again.
Evidence rows are therefore written by the lease-fenced checkpoint saver, in
the same transaction as the checkpoint write that records the step's evidence;
see ``checkpoints``. A stale worker cannot store evidence, and the stored
evidence is exactly the evidence writes the checkpoint saver retains. Each
record has an ID assigned when it is recorded, so storing it again is a no-op.

Each row's customer is read from the investigation itself when it is stored,
never from workflow state, so evidence cannot be attributed to another
customer. Tool results are redacted when recorded, with
``redaction.redact_secrets``: values of keys with known secret names, such as
``password`` or ``api_key``, and recognized secrets in free text are never
stored or shown to the model. Redaction is best effort and a second line of
defense; tools must not return secrets.
"""

import logging
import uuid
from collections.abc import Iterable
from datetime import datetime
from typing import Any, Literal, NotRequired, TypedDict

import psycopg
from psycopg.types.json import Jsonb

logger = logging.getLogger(__name__)

# The workflow state channel that accumulates evidence.
EVIDENCE_CHANNEL = "evidence"

# Source used by workflow version 1 for customer verification records.
CUSTOMER_VERIFICATION_SOURCE = "investigation"


class Evidence(TypedDict):
    """A piece of evidence gathered by the workflow.

    Attributes:
        id: The evidence's unique ID, assigned when it is recorded; summaries
            and model context reference evidence by it.
        source: Where the evidence came from, such as ``mcp:get_customer`` for a tool.
        summary: What it shows. Must not contain secrets or unnecessary customer data.
        outcome: For tool evidence, whether the tool returned a result or was
            unavailable; an unavailable tool is a limitation, not a negative finding.
            A lookup that completed without a match is observed.
        observed_at: For tool evidence, when the tool was called, in ISO 8601 format.
        data: For an observed tool result, the tool's structured result, redacted.
    """

    id: str
    source: str
    summary: str
    outcome: NotRequired[Literal["observed", "unavailable"]]
    observed_at: NotRequired[str]
    data: NotRequired[dict[str, Any]]


def new_evidence_id() -> str:
    """Return a new, unique evidence ID."""
    return str(uuid.uuid4())


# The customer is read from the investigation, so a row cannot name another customer.
_STORE_EVIDENCE_SQL = """
INSERT INTO investigations.evidence
    (id, investigation_id, customer_id, source, outcome, summary, observed_at, data)
SELECT %(id)s, investigation.id, investigation.customer_id, %(source)s, %(outcome)s,
    %(summary)s, %(observed_at)s, %(data)s
FROM investigations.investigations AS investigation
WHERE investigation.id = %(investigation_id)s AND investigation.customer_id IS NOT NULL
ON CONFLICT (id) DO NOTHING
"""


class EvidenceStorageError(Exception):
    """Raised when evidence cannot be stored for its investigation."""


def store_evidence(
    connection: psycopg.Connection[Any],
    investigation_id: uuid.UUID,
    records: Iterable[Evidence],
) -> int:
    """Store evidence records of an investigation, skipping records already stored.

    Runs in the caller's transaction; the caller commits.

    Args:
        connection: The connection whose transaction stores the records.
        investigation_id: The investigation the evidence belongs to.
        records: The evidence records, as recorded in workflow state.

    Returns:
        The number of records newly stored.

    Raises:
        EvidenceStorageError: If the investigation does not exist or has no
            verified customer.
    """
    stored = 0
    for record in records:
        cursor = connection.execute(_STORE_EVIDENCE_SQL, _row(investigation_id, record))
        if cursor.rowcount == 0 and not _is_stored(connection, investigation_id, record["id"]):
            raise EvidenceStorageError(
                f"Investigation {investigation_id} has no verified customer to store evidence for."
            )
        stored += cursor.rowcount
    return stored


def _is_stored(
    connection: psycopg.Connection[Any], investigation_id: uuid.UUID, evidence_id: str
) -> bool:
    row = connection.execute(
        "SELECT 1 FROM investigations.evidence WHERE id = %s AND investigation_id = %s",
        (evidence_id, investigation_id),
    ).fetchone()
    return row is not None


def _row(investigation_id: uuid.UUID, record: Evidence) -> dict[str, Any]:
    observed_at = record.get("observed_at")
    data = record.get("data")
    return {
        "id": uuid.UUID(record["id"]),
        "investigation_id": investigation_id,
        "source": record["source"],
        "outcome": record.get("outcome"),
        "summary": record["summary"],
        "observed_at": datetime.fromisoformat(observed_at) if observed_at else None,
        "data": Jsonb(data) if data is not None else None,
    }
