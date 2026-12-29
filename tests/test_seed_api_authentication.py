import json
import uuid
from datetime import timedelta
from pathlib import Path

import pytest
from seed_api_authentication import (
    FAILURES,
    KEYS,
    SEED_FILE,
    load_seed_data,
    seeded_failure_id,
    seeded_key_id,
)

from agentic_technical_intelligence.api_management.diagnostics import FAILURE_LOOKBACK
from agentic_technical_intelligence.api_management.models import AuthenticationFailureReason
from agentic_technical_intelligence.redaction import redact_secret_text


def test_failures_reference_seeded_keys() -> None:
    slugs = {key.slug for key in KEYS}

    assert len(slugs) == len(KEYS)
    assert {failure.key_slug for failure in FAILURES} - {None} <= slugs


def test_seeded_records_have_distinct_fixed_ids() -> None:
    customer_id = uuid.UUID("00000000-0000-0000-0000-00000000c001")
    key_ids = {seeded_key_id(customer_id, key.slug) for key in KEYS}
    failure_ids = {seeded_failure_id(customer_id, failure.slug) for failure in FAILURES}

    assert len(failure_ids) == len(FAILURES)
    assert len(key_ids | failure_ids) == len(KEYS) + len(FAILURES)
    assert seeded_failure_id(uuid.uuid4(), FAILURES[0].slug) not in failure_ids


def test_failures_cover_every_reason_within_the_diagnostics_period() -> None:
    recent = [failure for failure in FAILURES if failure.occurred_ago < FAILURE_LOOKBACK]

    assert {failure.reason for failure in recent} == set(AuthenticationFailureReason)
    assert len(recent) < len(FAILURES), "One failure should fall before the period."


def test_seeded_text_follows_the_ingestion_contract() -> None:
    # Seed data is written by the application, so it must contain nothing redaction would catch.
    texts = [key.name for key in KEYS] + [failure.endpoint for failure in FAILURES]

    assert [text for text in texts if redact_secret_text(text) != text] == []


def _write_seed(tmp_path: Path, change: str) -> Path:
    data = json.loads(SEED_FILE.read_text())
    if change == "unknown key":
        data["authentication_failures"][0]["key_slug"] = "missing"
    elif change == "duplicate slug":
        data["api_keys"].append(data["api_keys"][0])
    else:
        data["authentication_failures"][0]["reason"] = "not_a_reason"
    path = tmp_path / "api_authentication.json"
    path.write_text(json.dumps(data))
    return path


def test_seed_file_loads_independently_of_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert load_seed_data() == (KEYS, FAILURES)


def test_seed_file_records_preserve_the_scenario_times() -> None:
    keys = {key.slug: key for key in KEYS}
    failures = {failure.slug: failure for failure in FAILURES}

    assert keys["nightly-etl"].revoked_ago == timedelta(days=2)
    assert keys["trial-connector"].expires_ago == timedelta(days=3)
    assert failures["etl-revoked-1"].occurred_ago == timedelta(hours=1)
    assert failures["old-unknown-key"].occurred_ago == timedelta(days=10)


@pytest.mark.parametrize("change", ["unknown key", "duplicate slug", "invalid reason"])
def test_load_rejects_invalid_seed_files(tmp_path: Path, change: str) -> None:
    with pytest.raises(ValueError):
        load_seed_data(_write_seed(tmp_path, change))


@pytest.mark.parametrize(
    ("section", "message"),
    [
        (None, "seed file"),
        ("api_keys", "API key 'reporting'"),
        ("authentication_failures", "authentication failure 'etl-revoked-1'"),
    ],
)
def test_load_rejects_unexpected_fields(tmp_path: Path, section: str | None, message: str) -> None:
    data = json.loads(SEED_FILE.read_text())
    (data if section is None else data[section][0])["typo_field"] = "x"
    path = tmp_path / "api_authentication.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=f"Unexpected fields in {message}.*typo_field"):
        load_seed_data(path)


@pytest.mark.parametrize(
    ("section", "field", "field_value", "message"),
    [
        ("api_keys", "scopes", "reports:read", "API key 'reporting'.*must be list, not str"),
        ("api_keys", "created_ago", 180, "API key 'reporting'.*must be dict, not int"),
        ("api_keys", "last_used_ago", {"minutes": "10"}, "must be int or float, not str"),
        ("authentication_failures", "key_slug", 1, "failure 'etl-revoked-1'.*must be str, not int"),
        ("authentication_failures", "endpoint", None, "must be str, not null"),
    ],
)
def test_load_rejects_values_of_the_wrong_type(
    tmp_path: Path, section: str, field: str, field_value: object, message: str
) -> None:
    data = json.loads(SEED_FILE.read_text())
    data[section][0][field] = field_value
    path = tmp_path / "api_authentication.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=message):
        load_seed_data(path)


def test_load_rejects_a_section_that_is_not_a_list(tmp_path: Path) -> None:
    data = json.loads(SEED_FILE.read_text())
    data["api_keys"] = data["api_keys"][0]
    path = tmp_path / "api_authentication.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="Field 'api_keys' in seed file .* must be list, not dict"):
        load_seed_data(path)
