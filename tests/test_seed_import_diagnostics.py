import json
import uuid
from datetime import timedelta
from pathlib import Path

import pytest
from seed_import_diagnostics import (
    IMPORTS,
    INTEGRATIONS,
    SEED_FILE,
    load_seed_data,
    seeded_import_id,
    seeded_integration_id,
)

from agentic_technical_intelligence.api_management.import_diagnostics import FAILURE_LOOKBACK
from agentic_technical_intelligence.api_management.models import (
    FAILED_IMPORT_STATUSES,
    FINISHED_IMPORT_STATUSES,
    ImportStatus,
    IntegrationStatus,
)
from agentic_technical_intelligence.redaction import redact_secret_text


def test_imports_reference_seeded_integrations() -> None:
    slugs = {integration.slug for integration in INTEGRATIONS}

    assert len(slugs) == len(INTEGRATIONS)
    assert {job.integration_slug for job in IMPORTS} - {None} <= slugs


def test_seeded_records_have_distinct_fixed_ids() -> None:
    customer_id = uuid.UUID("00000000-0000-0000-0000-00000000c001")
    integration_ids = {seeded_integration_id(customer_id, i.slug) for i in INTEGRATIONS}
    import_ids = {seeded_import_id(customer_id, job.slug) for job in IMPORTS}

    assert len(import_ids) == len(IMPORTS)
    assert len(integration_ids | import_ids) == len(INTEGRATIONS) + len(IMPORTS)
    assert seeded_import_id(uuid.uuid4(), IMPORTS[0].slug) not in import_ids


def test_imports_satisfy_the_status_constraints() -> None:
    for job in IMPORTS:
        assert (job.failure_reason is not None) == (job.status in FAILED_IMPORT_STATUSES), job.slug
        assert (job.duration is not None) == (job.status in FINISHED_IMPORT_STATUSES), job.slug


def test_data_covers_the_diagnostic_scenarios() -> None:
    recent = [job for job in IMPORTS if job.created_ago < FAILURE_LOOKBACK]

    assert {job.status for job in IMPORTS} >= set(ImportStatus) - {ImportStatus.QUEUED}
    assert {integration.status for integration in INTEGRATIONS} == set(IntegrationStatus)
    assert any(job.integration_slug is None for job in recent if job.failure_reason)
    assert len(recent) < len(IMPORTS), "One import should fall before the period."


def test_seeded_text_follows_the_ingestion_contract() -> None:
    # Seed data is written by the application, so it must contain nothing redaction would catch.
    texts = [text for i in INTEGRATIONS for text in (i.name, i.provider)]
    texts += [text for job in IMPORTS for text in (job.source, job.error_summary) if text]

    assert [text for text in texts if redact_secret_text(text) != text] == []


def _write_seed(tmp_path: Path, change: str) -> Path:
    data = json.loads(SEED_FILE.read_text())
    if change == "unknown integration":
        data["import_jobs"][0]["integration_slug"] = "missing"
    elif change == "duplicate slug":
        data["import_jobs"].append(data["import_jobs"][0])
    else:
        data["integrations"][0]["status"] = "not_a_status"
    path = tmp_path / "import_diagnostics.json"
    path.write_text(json.dumps(data))
    return path


def test_seed_file_loads_independently_of_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert load_seed_data() == (INTEGRATIONS, IMPORTS)


def test_seed_file_records_preserve_rows_and_durations() -> None:
    imports = {job.slug: job for job in IMPORTS}

    assert imports["upload-customers"].rows == (1200, 1150, 50)
    assert imports["orders-0"].duration == timedelta(seconds=30)
    assert imports["upload-products"].duration is None
    assert imports["upload-products"].created_ago == timedelta(minutes=12)


@pytest.mark.parametrize("change", ["unknown integration", "duplicate slug", "invalid status"])
def test_load_rejects_invalid_seed_files(tmp_path: Path, change: str) -> None:
    with pytest.raises(ValueError):
        load_seed_data(_write_seed(tmp_path, change))


def _with_unexpected_field(data: dict, target: str) -> None:
    records = {
        "seed file": data,
        "integration": data["integrations"][0],
        "import job": data["import_jobs"][0],
        "rows": data["import_jobs"][0]["rows"],
    }
    records[target]["typo_field"] = "x"


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("seed file", "seed file"),
        ("integration", "integration 'sftp-orders'"),
        ("import job", "import job 'orders-3'"),
        ("rows", "rows of import job 'orders-3'"),
    ],
)
def test_load_rejects_unexpected_fields(tmp_path: Path, target: str, message: str) -> None:
    data = json.loads(SEED_FILE.read_text())
    _with_unexpected_field(data, target)
    path = tmp_path / "import_diagnostics.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=f"Unexpected fields in {message}.*typo_field"):
        load_seed_data(path)


@pytest.mark.parametrize(
    ("row_field", "row_value", "message"),
    [
        ("total", "48210", "must be int, not str"),
        ("rejected", False, "must be int, not bool"),
        ("imported", 48210.0, "must be int, not float"),
        ("imported", None, "must be int, not null"),
    ],
)
def test_load_rejects_row_counts_of_the_wrong_type(
    tmp_path: Path, row_field: str, row_value: object, message: str
) -> None:
    data = json.loads(SEED_FILE.read_text())
    data["import_jobs"][0]["rows"][row_field] = row_value
    path = tmp_path / "import_diagnostics.json"
    path.write_text(json.dumps(data))

    expected = f"Field '{row_field}' in rows of import job 'orders-3' {message}"
    with pytest.raises(ValueError, match=expected):
        load_seed_data(path)


@pytest.mark.parametrize(
    ("field", "field_value", "message"),
    [
        ("rows", [48210, 48210, 0], "must be dict, not list"),
        ("duration", "10 minutes", "must be dict, not str"),
        ("integration_slug", False, "must be str, not bool"),
        ("status", None, "must be str, not null"),
    ],
)
def test_load_rejects_import_values_of_the_wrong_type(
    tmp_path: Path, field: str, field_value: object, message: str
) -> None:
    data = json.loads(SEED_FILE.read_text())
    data["import_jobs"][0][field] = field_value
    path = tmp_path / "import_diagnostics.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=f"Field '{field}' in import job 'orders-3' {message}"):
        load_seed_data(path)
