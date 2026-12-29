"""Persisted investigation progress, read for live progress streams.

Progress is derived from state the investigation already persists, so a
client that reconnects recovers everything it missed:

- The investigation's status, ``pending``, ``running``, ``completed``, or
  ``failed``, when it last changed, and when its customer access was verified.
- Its stored evidence, in the order it was stored: by ``created_at``, the
  start time of the storing transaction, then by ID. Evidence of one
  investigation is stored only by the worker holding its job's lease, one
  checkpoint transaction at a time, and a recovering worker can claim the job
  only after a stale owner's checkpoint transaction ends. So evidence becomes
  visible in this order, and a cursor at the last evidence a client received
  never skips evidence committed later.
- Its stored activity, all of it on every read, in the order it was stored: by
  ``created_at``, then ``sequence_number``. Activity is replayed in full rather
  than after a cursor, so the evidence cursor keeps its meaning, and clients
  recognize activity they already have by its ID.

Every row read is filtered by the investigation's verified customer, as the
retrieval API does.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select, tuple_
from sqlalchemy.orm import Session

from agentic_technical_intelligence.investigations.models import (
    ActivityRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
)

TERMINAL_STATUSES = frozenset({InvestigationStatus.COMPLETED, InvestigationStatus.FAILED})


@dataclass(frozen=True)
class Progress:
    """An investigation's persisted progress after a cursor.

    Attributes:
        status: The investigation's current status.
        updated_at: When the investigation last changed.
        customer_access_verified_at: When a worker first verified the
            initiating engineer's customer access, if recorded.
        evidence: Evidence stored after the cursor, in storage order. When
            ``status`` is terminal, this is all remaining evidence.
        activity: All stored activity, in storage order. When ``status`` is
            terminal, this is all the investigation's activity.
    """

    status: InvestigationStatus
    updated_at: datetime
    customer_access_verified_at: datetime | None
    evidence: list[EvidenceRecord]
    activity: list[ActivityRecord]

    @property
    def is_terminal(self) -> bool:
        """Whether the investigation has finished and will not progress further."""
        return self.status in TERMINAL_STATUSES


def read_progress(
    session: Session, investigation: Investigation, after_evidence_id: uuid.UUID | None
) -> Progress | None:
    """Read an investigation's status, the evidence stored after a cursor, and all activity.

    The status is read before the evidence and activity. Both are stored
    before their investigation finishes, so when the status read is terminal,
    the rows read include everything the investigation stored.

    The caller must have checked that the engineer may access the investigation's customer.

    Args:
        session: The database session.
        investigation: The investigation; only its ID and customer are used.
        after_evidence_id: The last evidence the client received, or ``None``
            to read from the beginning. An ID that is not this investigation's
            evidence for its customer is treated as ``None``.

    Returns:
        The progress, or ``None`` if the investigation no longer exists.
    """
    current = session.execute(
        select(
            Investigation.status,
            Investigation.updated_at,
            Investigation.customer_access_verified_at,
        ).where(
            Investigation.id == investigation.id,
            Investigation.customer_id == investigation.customer_id,
        )
    ).one_or_none()
    if current is None:
        return None
    statement = select(EvidenceRecord).where(
        EvidenceRecord.investigation_id == investigation.id,
        EvidenceRecord.customer_id == investigation.customer_id,
    )
    cursor = _evidence_position(session, investigation, after_evidence_id)
    if cursor is not None:
        statement = statement.where(
            tuple_(EvidenceRecord.created_at, EvidenceRecord.id) > tuple_(*cursor)
        )
    evidence = session.scalars(
        statement.order_by(EvidenceRecord.created_at, EvidenceRecord.id)
    ).all()
    activity = session.scalars(
        select(ActivityRecord)
        .where(
            ActivityRecord.investigation_id == investigation.id,
            ActivityRecord.customer_id == investigation.customer_id,
        )
        .order_by(ActivityRecord.created_at, ActivityRecord.sequence_number)
    ).all()
    return Progress(
        status=current.status,
        updated_at=current.updated_at,
        customer_access_verified_at=current.customer_access_verified_at,
        evidence=list(evidence),
        activity=list(activity),
    )


def count_evidence_after(
    session: Session, investigation: Investigation, after_evidence_id: uuid.UUID
) -> int | None:
    """Count an investigation's evidence stored after a cursor, without reading it.

    Unlike ``read_progress``, an unrecognized cursor is reported instead of
    being treated as the beginning, so a caller never mistakes a full count for
    the evidence after the cursor.

    The caller must have checked that the engineer may access the investigation's customer.

    Args:
        session: The database session.
        investigation: The investigation; only its ID and customer are used.
        after_evidence_id: The last evidence the client received.

    Returns:
        The number of evidence records stored after the cursor, in the order
        ``read_progress`` uses, or ``None`` if the cursor is not this
        investigation's evidence.
    """
    cursor = _evidence_position(session, investigation, after_evidence_id)
    if cursor is None:
        return None
    count = session.scalar(
        select(func.count())
        .select_from(EvidenceRecord)
        .where(
            EvidenceRecord.investigation_id == investigation.id,
            EvidenceRecord.customer_id == investigation.customer_id,
            tuple_(EvidenceRecord.created_at, EvidenceRecord.id) > tuple_(*cursor),
        )
    )
    return count or 0


def _evidence_position(
    session: Session, investigation: Investigation, evidence_id: uuid.UUID | None
) -> tuple[datetime, uuid.UUID] | None:
    """Return the storage position of the cursor, if it is the investigation's own evidence.

    The cursor is filtered by the investigation's verified customer, like every
    evidence row read, so a row recorded for another customer is never a cursor.
    """
    if evidence_id is None:
        return None
    created_at = session.scalar(
        select(EvidenceRecord.created_at).where(
            EvidenceRecord.id == evidence_id,
            EvidenceRecord.investigation_id == investigation.id,
            EvidenceRecord.customer_id == investigation.customer_id,
        )
    )
    return None if created_at is None else (created_at, evidence_id)
