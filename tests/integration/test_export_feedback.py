import io
import json
import os
import resource
import signal
import stat
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from export_feedback import _export_to_file, export_feedback
from sqlalchemy import URL, create_engine, pool, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.demo.data_origin import DataOrigin
from agentic_technical_intelligence.investigations.models import (
    DiagnosisRecord,
    FeedbackRecord,
    Investigation,
    InvestigationStatus,
)

from .access_helpers import add_customer, grant_customer_access
from .api_helpers import add_evidence, add_investigation, at

pytestmark = pytest.mark.integration

EXPORT_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "export_feedback.py"
SECRET = "hunter2-secret"
ALICE = uuid.UUID("00000000-0000-0000-0000-00000000f001")
BEN = uuid.UUID("00000000-0000-0000-0000-00000000f002")


def _feedback(
    session_factory: sessionmaker[Session],
    investigation_id: uuid.UUID,
    customer_id: uuid.UUID,
    engineer_id: uuid.UUID,
    origin: DataOrigin,
    rating: str = "correct",
) -> None:
    with session_factory.begin() as session:
        session.add(
            FeedbackRecord(
                investigation_id=investigation_id,
                customer_id=customer_id,
                engineer_id=engineer_id,
                data_origin=origin.value,
                rating=rating,
            )
        )


def _export(session_factory: sessionmaker[Session], *origins: DataOrigin) -> list[dict[str, Any]]:
    out = io.StringIO()
    count = export_feedback(session_factory, out, origins)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert count == len(lines)
    return lines


def test_export_joins_feedback_with_its_investigation_diagnosis_and_evidence(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = grant_customer_access(session_factory, ALICE)
    other_customer_id = add_customer(session_factory, "CUST-1002")
    investigation_id = add_investigation(
        session_factory, customer_id, ALICE, InvestigationStatus.COMPLETED
    )
    evidence_id = add_evidence(
        session_factory, investigation_id, customer_id, at(1), data={"token": "raw-result"}
    )
    # Evidence of another customer is never exported with this investigation.
    add_evidence(session_factory, investigation_id, other_customer_id, at(2))
    with session_factory.begin() as session:
        session.add(
            DiagnosisRecord(
                investigation_id=investigation_id,
                confidence="low",
                content={"confidence": "low"},
                trace_id="0123456789abcdef0123456789abcdef",
                span_id="0123456789abcdef",
                workflow_version=1,
            )
        )
    _feedback(
        session_factory,
        investigation_id,
        customer_id,
        ALICE,
        DataOrigin.UNKNOWN,
        rating="incorrect",
    )

    [line] = _export(session_factory)

    feedback = line["feedback"]
    assert set(feedback) == {
        "id",
        "engineer_id",
        "rating",
        "data_origin",
        "created_at",
        "updated_at",
    }
    assert (feedback["engineer_id"], feedback["rating"]) == (str(ALICE), "incorrect")
    assert feedback["data_origin"] == "unknown"
    assert line["investigation"]["id"] == str(investigation_id)
    assert line["investigation"]["problem_description"] == "API requests return 401."
    # Finished before semantic validation, like a historical investigation.
    assert line["investigation"]["validation_outcome"] is None
    assert line["diagnosis"]["content"] == {"confidence": "low"}
    # Unrecorded run metadata stays null.
    assert line["diagnosis"]["run"] == {
        "trace_id": "0123456789abcdef0123456789abcdef",
        "span_id": "0123456789abcdef",
        "workflow_version": 1,
        "application_version": None,
        "configured_inference_provider": None,
        "configured_inference_model": None,
    }
    [evidence] = line["evidence"]
    assert evidence["id"] == str(evidence_id)
    assert "data" not in evidence
    assert "raw-result" not in json.dumps(line)


def test_export_keeps_each_engineers_feedback_and_filters_by_data_origin(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = grant_customer_access(session_factory, ALICE)
    grant_customer_access(session_factory, BEN)
    investigation_id = add_investigation(
        session_factory, customer_id, ALICE, InvestigationStatus.COMPLETED
    )
    _feedback(session_factory, investigation_id, customer_id, ALICE, DataOrigin.DEMO)
    _feedback(session_factory, investigation_id, customer_id, BEN, DataOrigin.UNKNOWN)

    everything = _export(session_factory)
    demo = _export(session_factory, DataOrigin.DEMO)
    synthetic = _export(session_factory, DataOrigin.SYNTHETIC)

    assert {line["feedback"]["engineer_id"] for line in everything} == {str(ALICE), str(BEN)}
    # Feedback without a diagnosis is exported with a null diagnosis.
    assert all(line["diagnosis"] is None for line in everything)
    assert [line["feedback"]["engineer_id"] for line in demo] == [str(ALICE)]
    assert synthetic == []


def test_export_shows_whether_a_rated_diagnosis_was_semantically_validated(
    session_factory: sessionmaker[Session],
) -> None:
    customer_id = grant_customer_access(session_factory, ALICE)
    investigation_id = add_investigation(
        session_factory, customer_id, ALICE, InvestigationStatus.COMPLETED
    )
    with session_factory.begin() as session:
        session.execute(
            update(Investigation)
            .where(Investigation.id == investigation_id)
            .values(validation_outcome="unavailable")
        )
    _feedback(session_factory, investigation_id, customer_id, ALICE, DataOrigin.DEMO)

    [line] = _export(session_factory)

    assert line["investigation"]["validation_outcome"] == "unavailable"


def _run_export(
    database_url: URL, *args: str, preexec_fn: Callable[[], None] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the export script as an operator would, with the common 022 umask."""
    return subprocess.run(
        [sys.executable, str(EXPORT_SCRIPT), *args],
        env={
            **os.environ,
            "DATABASE_URL": database_url.render_as_string(hide_password=False),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
        umask=0o022,
        preexec_fn=preexec_fn,
        check=False,
    )


def _limit_file_size_to_four_bytes() -> None:
    # Writing past the limit then fails with EFBIG instead of stopping the process.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4, 4))


def _feedback_with_secrets(session_factory: sessionmaker[Session]) -> dict[str, uuid.UUID]:
    """Store feedback on an investigation whose request, result, and diagnosis contain a secret."""
    customer_id = grant_customer_access(session_factory, ALICE)
    investigation_id = add_investigation(
        session_factory, customer_id, ALICE, InvestigationStatus.COMPLETED
    )
    pasted = f"Login fails with password={SECRET}"
    with session_factory.begin() as session:
        session.execute(
            update(Investigation)
            .where(Investigation.id == investigation_id)
            .values(problem_description=pasted, result=pasted)
        )
        session.add(
            DiagnosisRecord(
                investigation_id=investigation_id,
                confidence="low",
                content={"root_cause": {"statement": pasted}, "token": SECRET},
            )
        )
    _feedback(session_factory, investigation_id, customer_id, ALICE, DataOrigin.UNKNOWN)
    return {"investigation": investigation_id, "customer": customer_id}


def test_cli_writes_an_owner_only_file_with_secrets_redacted_and_ids_kept(
    session_factory: sessionmaker[Session], migrated_database_url: URL, tmp_path: Path
) -> None:
    ids = _feedback_with_secrets(session_factory)
    output = tmp_path / "feedback.jsonl"

    result = _run_export(migrated_database_url, "--output", str(output))

    assert result.returncode == 0, result.stderr
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    text = output.read_text()
    assert SECRET not in text
    assert result.stdout == ""
    [line] = [json.loads(row) for row in text.splitlines()]
    assert line["investigation"]["id"] == str(ids["investigation"])
    assert line["investigation"]["customer_id"] == str(ids["customer"])
    assert line["investigation"]["problem_description"].startswith("Login fails with password=")
    assert "[redacted]" in line["investigation"]["problem_description"]
    assert line["diagnosis"]["content"]["token"] == "[redacted]"
    assert "[redacted]" in line["investigation"]["result"]


def test_cli_redacts_secrets_written_to_standard_output(
    session_factory: sessionmaker[Session], migrated_database_url: URL
) -> None:
    _feedback_with_secrets(session_factory)

    result = _run_export(migrated_database_url)

    assert result.returncode == 0, result.stderr
    assert len(result.stdout.splitlines()) == 1
    assert SECRET not in result.stdout


def test_cli_refuses_an_existing_output_file_and_leaves_it_unchanged(
    session_factory: sessionmaker[Session], migrated_database_url: URL, tmp_path: Path
) -> None:
    _feedback_with_secrets(session_factory)
    output = tmp_path / "feedback.jsonl"
    output.write_text("keep me")
    output.chmod(0o644)

    result = _run_export(migrated_database_url, "--output", str(output))

    assert result.returncode == 1
    assert "output path already exists" in result.stderr
    assert output.read_text() == "keep me"
    assert stat.S_IMODE(output.stat().st_mode) == 0o644


def test_cli_refuses_a_symbolic_link_and_creates_nothing_through_it(
    session_factory: sessionmaker[Session], migrated_database_url: URL, tmp_path: Path
) -> None:
    _feedback_with_secrets(session_factory)
    target = tmp_path / "elsewhere.jsonl"
    link = tmp_path / "feedback.jsonl"
    link.symlink_to(target)

    result = _run_export(migrated_database_url, "--output", str(link))

    assert result.returncode == 1
    assert not target.exists()


def test_failed_export_removes_the_partial_file(tmp_path: Path) -> None:
    output = tmp_path / "feedback.jsonl"
    # Nothing listens on port 9, so the export fails after creating its file.
    engine = create_engine("postgresql+psycopg://export@127.0.0.1:9/none", poolclass=pool.NullPool)

    with pytest.raises(OperationalError):
        _export_to_file(sessionmaker(bind=engine), output, [])

    assert not output.exists()


def test_cli_removes_its_file_when_writing_the_last_buffered_lines_fails(
    session_factory: sessionmaker[Session], migrated_database_url: URL, tmp_path: Path
) -> None:
    _feedback_with_secrets(session_factory)
    output = tmp_path / "feedback.jsonl"

    # The export fits the write buffer, so it first reaches the disk when the file is closed.
    result = _run_export(
        migrated_database_url, "--output", str(output), preexec_fn=_limit_file_size_to_four_bytes
    )

    assert result.returncode != 0
    assert "File too large" in result.stderr
    assert not output.exists()
