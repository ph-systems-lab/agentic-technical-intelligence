import json
from datetime import timedelta
from pathlib import Path

import pytest
from seed_service_incidents import (
    INCIDENTS,
    SEED_FILE,
    load_seed_data,
    seeded_incident_id,
    seeded_update_id,
)

from agentic_technical_intelligence.incidents.models import IncidentStatus, Service
from agentic_technical_intelligence.incidents.service_incidents import RESOLVED_LOOKBACK
from agentic_technical_intelligence.redaction import redact_secret_text


def test_seeded_records_have_distinct_fixed_ids_and_references() -> None:
    incident_ids = {seeded_incident_id(incident.slug) for incident in INCIDENTS}
    update_ids = {
        seeded_update_id(incident.slug, index)
        for incident in INCIDENTS
        for index in range(len(incident.updates))
    }

    assert len(incident_ids) == len(INCIDENTS)
    assert len(incident_ids | update_ids) == len(INCIDENTS) + sum(
        len(incident.updates) for incident in INCIDENTS
    )
    assert len({incident.reference for incident in INCIDENTS}) == len(INCIDENTS)


def test_incidents_satisfy_the_status_constraints() -> None:
    for incident in INCIDENTS:
        resolved = incident.status is IncidentStatus.RESOLVED
        assert (incident.resolved_ago is not None) == resolved, incident.slug
        if incident.resolved_ago is not None:
            assert incident.resolved_ago <= incident.started_ago, incident.slug
        assert incident.services, incident.slug
        # The latest update reports the incident's current status.
        assert incident.updates[-1].status is incident.status, incident.slug


def test_data_covers_the_incident_scenarios() -> None:
    listed = [
        incident
        for incident in INCIDENTS
        if incident.resolved_ago is None or incident.resolved_ago < RESOLVED_LOOKBACK
    ]

    assert {incident.affects_all_customers for incident in listed} == {True, False}
    assert {incident.status for incident in listed} >= {
        IncidentStatus.IDENTIFIED,
        IncidentStatus.MONITORING,
        IncidentStatus.RESOLVED,
    }
    assert len(listed) < len(INCIDENTS), "One incident should be resolved before the period."
    assert {service for incident in INCIDENTS for service in incident.services} >= {
        Service.API,
        Service.AUTHENTICATION,
        Service.DATA_IMPORTS,
    }


def test_seeded_text_follows_the_ingestion_contract() -> None:
    # Seed data is written by the application, so it must contain nothing redaction would catch.
    texts = [text for i in INCIDENTS for text in (i.reference, i.title, i.summary)]
    texts += [update.message for incident in INCIDENTS for update in incident.updates]

    assert [text for text in texts if redact_secret_text(text) != text] == []


def _write_seed(tmp_path: Path, change: str) -> Path:
    data = json.loads(SEED_FILE.read_text())
    if change == "duplicate reference":
        data["incidents"][1]["reference"] = data["incidents"][0]["reference"]
    else:
        data["incidents"][0]["services"] = ["not_a_service"]
    path = tmp_path / "service_incidents.json"
    path.write_text(json.dumps(data))
    return path


def test_seed_file_loads_independently_of_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert load_seed_data() == INCIDENTS


def test_seed_file_records_preserve_the_incident_timeline() -> None:
    incidents = {incident.slug: incident for incident in INCIDENTS}

    assert incidents["api-authentication-errors"].started_ago == timedelta(days=3, hours=1.5)
    assert incidents["import-outage"].resolved_ago == timedelta(days=20) - timedelta(hours=3)
    assert [incident.reference for incident in INCIDENTS] == [
        "INC-9001",
        "INC-9002",
        "INC-9003",
        "INC-9004",
    ]


@pytest.mark.parametrize("change", ["duplicate reference", "invalid service"])
def test_load_rejects_invalid_seed_files(tmp_path: Path, change: str) -> None:
    with pytest.raises(ValueError):
        load_seed_data(_write_seed(tmp_path, change))


def _with_unexpected_field(data: dict, target: str) -> None:
    records = {
        "seed file": data,
        "incident": data["incidents"][0],
        "update": data["incidents"][0]["updates"][1],
    }
    records[target]["typo_field"] = "x"


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("seed file", "seed file"),
        ("incident", "incident 'dashboard-timeouts'"),
        ("update", "update 1 of incident 'dashboard-timeouts'"),
    ],
)
def test_load_rejects_unexpected_fields(tmp_path: Path, target: str, message: str) -> None:
    data = json.loads(SEED_FILE.read_text())
    _with_unexpected_field(data, target)
    path = tmp_path / "service_incidents.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=f"Unexpected fields in {message}.*typo_field"):
        load_seed_data(path)


@pytest.mark.parametrize(
    ("field", "field_value", "message"),
    [
        ("affects_all_customers", "false", "must be bool, not str"),
        ("affects_all_customers", 0, "must be bool, not int"),
        ("services", "dashboards", "must be list, not str"),
        ("updates", {"status": "identified"}, "must be list, not dict"),
        ("resolved_ago", "4 hours", "must be dict, not str"),
    ],
)
def test_load_rejects_incident_values_of_the_wrong_type(
    tmp_path: Path, field: str, field_value: object, message: str
) -> None:
    data = json.loads(SEED_FILE.read_text())
    data["incidents"][0][field] = field_value
    path = tmp_path / "service_incidents.json"
    path.write_text(json.dumps(data))

    with pytest.raises(
        ValueError, match=f"Field '{field}' in incident 'dashboard-timeouts' {message}"
    ):
        load_seed_data(path)


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ("identified", "update 0 of incident 'dashboard-timeouts' must be an object, not str"),
        (
            {"status": "identified", "posted_ago": {"hours": 1}, "message": ["text"]},
            "Field 'message' in update 0 of incident 'dashboard-timeouts' must be str, not list",
        ),
    ],
)
def test_load_rejects_malformed_nested_updates(
    tmp_path: Path, update: object, message: str
) -> None:
    data = json.loads(SEED_FILE.read_text())
    data["incidents"][0]["updates"][0] = update
    path = tmp_path / "service_incidents.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=message):
        load_seed_data(path)
