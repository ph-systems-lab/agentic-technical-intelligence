"""Export engineers' accuracy feedback for evaluation curation, as JSON Lines.

Operator only. This script lives outside the application package and is never
part of a deployment. It reads the database at ``DATABASE_URL`` directly,
bypassing the API's per-engineer customer authorization, so only operators
allowed to read every customer's investigations may run it. It writes nothing
to the database.

Each line is one engineer's rating of one investigation, with what a curator
needs to judge it: the investigation's problem description, result, semantic
validation outcome (``null`` for investigations finished without one), and
diagnosis; the run metadata stored with the diagnosis, whose missing values
stay ``null``; and the stored evidence the investigation gathered, as
references and display summaries. Raw tool results are not exported; they
stay in the database under their evidence IDs. Engineers are identified by
ID only.

Free text, such as the problem description, result, diagnosis, and evidence
summaries, passes through the application's secret redaction before it is
written, as a defense against credentials pasted into a request; record IDs
are kept, so authorized operators can look up the originals. Redaction is
best effort; see ``redaction``.

The output still contains customer data. Keep it where the investigations
themselves may be kept. ``--output`` creates a new file that only its owner
may read or write, and refuses a path that already exists, including a
symbolic link, so it never overwrites a file or inherits its permissions;
prefer it to redirecting standard output, which a shell creates with the
default permissions. Feedback is an engineer's opinion, not ground truth:
curate it before it becomes evaluation data, and never add it to the
held-out evaluation dataset automatically. Use ``--data-origin`` to separate
feedback on known synthetic or demo data from feedback whose origin is
``unknown``.

Usage::

    uv run --env-file .env python scripts/export_feedback.py [--data-origin ORIGIN ...]
        [--output PATH]
"""

import argparse
import json
import logging
import os
import sys
import uuid
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, TextIO

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.database import get_session_factory
from agentic_technical_intelligence.demo.data_origin import DataOrigin
from agentic_technical_intelligence.investigations.evidence_display import display_summary
from agentic_technical_intelligence.investigations.models import (
    DiagnosisRecord,
    EvidenceRecord,
    FeedbackRecord,
    Investigation,
)
from agentic_technical_intelligence.logging_config import configure_logging
from agentic_technical_intelligence.redaction import redact_secret_text, redact_secrets

logger = logging.getLogger("agentic_technical_intelligence.export_feedback")

# Owner read and write only.
OUTPUT_FILE_MODE = 0o600


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


def _evidence(record: EvidenceRecord) -> dict[str, Any]:
    return {
        "id": str(record.id),
        "source": record.source,
        "outcome": record.outcome,
        "summary": redact_secret_text(
            display_summary(record.source, record.outcome, record.summary, record.data)
        ),
        "observed_at": _iso(record.observed_at),
    }


def _diagnosis(record: DiagnosisRecord | None) -> dict[str, Any] | None:
    if record is None:
        return None
    return {
        "content": redact_secrets(record.content),
        "created_at": _iso(record.created_at),
        "run": {
            "trace_id": record.trace_id,
            "span_id": record.span_id,
            "workflow_version": record.workflow_version,
            "application_version": record.application_version,
            "configured_inference_provider": record.configured_inference_provider,
            "configured_inference_model": record.configured_inference_model,
        },
    }


def feedback_record(
    feedback: FeedbackRecord,
    investigation: Investigation,
    diagnosis: DiagnosisRecord | None,
    evidence: Sequence[EvidenceRecord],
) -> dict[str, Any]:
    """Return one exported line: a rating with its investigation, diagnosis, and evidence.

    Free text is redacted of recognizable secrets; IDs are kept.
    """
    return {
        "feedback": {
            "id": str(feedback.id),
            "engineer_id": str(feedback.engineer_id),
            "rating": feedback.rating,
            "data_origin": feedback.data_origin,
            "created_at": _iso(feedback.created_at),
            "updated_at": _iso(feedback.updated_at),
        },
        "investigation": {
            "id": str(investigation.id),
            "customer_id": str(investigation.customer_id),
            "customer_reference": investigation.customer_reference,
            "problem_description": redact_secret_text(investigation.problem_description),
            "status": investigation.status.value,
            "validation_outcome": investigation.validation_outcome,
            "result": None
            if investigation.result is None
            else redact_secret_text(investigation.result),
            "created_at": _iso(investigation.created_at),
        },
        "diagnosis": _diagnosis(diagnosis),
        "evidence": [_evidence(record) for record in evidence],
    }


def export_feedback(
    session_factory: sessionmaker[Session], out: TextIO, origins: Iterable[DataOrigin] = ()
) -> int:
    """Write feedback as JSON Lines, oldest first.

    Args:
        session_factory: Creates the session that reads the feedback.
        out: Receives one JSON object per line.
        origins: Only export feedback with these data origins; all if empty.

    Returns:
        The number of exported feedback records.
    """
    statement = (
        select(FeedbackRecord, Investigation, DiagnosisRecord)
        .join(Investigation, Investigation.id == FeedbackRecord.investigation_id)
        .outerjoin(DiagnosisRecord, DiagnosisRecord.investigation_id == Investigation.id)
        .order_by(FeedbackRecord.created_at, FeedbackRecord.id)
    )
    selected = [origin.value for origin in origins]
    if selected:
        statement = statement.where(FeedbackRecord.data_origin.in_(selected))
    with session_factory() as session:
        rows = session.execute(statement).all()
        evidence = _evidence_by_investigation(session, {row[1].id for row in rows})
        for feedback, investigation, diagnosis in rows:
            line = feedback_record(feedback, investigation, diagnosis, evidence[investigation.id])
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
    return len(rows)


def _evidence_by_investigation(
    session: Session, investigation_ids: set[uuid.UUID]
) -> dict[uuid.UUID, list[EvidenceRecord]]:
    # Evidence of the investigation's own customer only, as the API shows it.
    records = session.scalars(
        select(EvidenceRecord)
        .join(Investigation, Investigation.id == EvidenceRecord.investigation_id)
        .where(
            EvidenceRecord.investigation_id.in_(investigation_ids),
            EvidenceRecord.customer_id == Investigation.customer_id,
        )
        .order_by(EvidenceRecord.created_at, EvidenceRecord.id)
    )
    grouped: dict[uuid.UUID, list[EvidenceRecord]] = defaultdict(list)
    for record in records:
        grouped[record.investigation_id].append(record)
    return grouped


def open_private_output(path: Path) -> TextIO:
    """Create a new file that only its owner may read or write, and open it for writing.

    Args:
        path: The file to create.

    Returns:
        The open file.

    Raises:
        FileExistsError: If anything, including a symbolic link, exists at ``path``.
    """
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, OUTPUT_FILE_MODE)
    return os.fdopen(descriptor, "w", encoding="utf-8")


def _export_to_file(
    session_factory: sessionmaker[Session], path: Path, origins: Sequence[DataOrigin]
) -> int:
    """Export to a new private file, removing it if the export fails.

    A path that already exists is refused before anything is written, so
    only the file this export created is ever removed. Closing the file, which
    writes its last buffered lines, counts as part of the export.
    """
    out = open_private_output(path)
    try:
        with out:
            return export_feedback(session_factory, out, origins)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main() -> int:
    """Export feedback to standard output or ``--output``.

    Returns:
        The exit code: ``1`` if the output path already exists, otherwise ``0``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-origin",
        action="append",
        choices=[origin.value for origin in DataOrigin],
        default=[],
        help="Only export feedback with this data origin; repeatable. Default: all.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Create this new, owner-only file instead of writing to stdout.",
    )
    args = parser.parse_args()

    configure_logging()
    origins = [DataOrigin(origin) for origin in args.data_origin]
    session_factory = get_session_factory()
    if args.output is None:
        count = export_feedback(session_factory, sys.stdout, origins)
    else:
        try:
            count = _export_to_file(session_factory, args.output, origins)
        except FileExistsError:
            logger.error("Feedback export refused: the output path already exists.")
            return 1
    logger.info("Feedback exported: records=%d data_origins=%s", count, args.data_origin or "all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
