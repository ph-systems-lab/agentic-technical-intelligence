import json
import shutil
from datetime import timedelta
from pathlib import Path

import pytest
import seed_api_authentication
import seed_import_diagnostics
import seed_service_incidents
from seed_synthetic import (
    DATA_DIR,
    DATASET,
    SEED_ID_NAMESPACE,
    load_dataset,
    synthetic_customer_id,
    synthetic_incident_id,
    synthetic_record_id,
    synthetic_update_id,
)

from agentic_technical_intelligence.api_management import diagnostics, import_diagnostics
from agentic_technical_intelligence.api_management.models import (
    FAILED_IMPORT_STATUSES,
    FINISHED_IMPORT_STATUSES,
    AuthenticationFailureReason,
    ImportStatus,
)
from agentic_technical_intelligence.incidents.models import IncidentStatus
from agentic_technical_intelligence.incidents.service_incidents import RESOLVED_LOOKBACK
from agentic_technical_intelligence.redaction import redact_secret_text

GROUND_TRUTH = json.loads((DATA_DIR / "ground_truth" / "scenarios.json").read_text())
CUSTOMERS = {customer.reference: customer for customer in DATASET.customers}
KEYS = {(ref, key.slug): key for ref, key in DATASET.api_keys}
INTEGRATIONS = {(ref, integration.slug): integration for ref, integration in DATASET.integrations}
INCIDENTS = {scoped.incident.reference: scoped for scoped in DATASET.incidents}
SCENARIO_IDS = [
    "SYN-AUTH-001",
    "SYN-IMPORT-001",
    "SYN-INCIDENT-001",
    "SYN-AUTH-002",
    "SYN-AUTH-003",
    "SYN-AUTH-004",
    "SYN-IMPORT-002",
    "SYN-IMPORT-003",
    "SYN-INCIDENT-002",
    "SYN-INCIDENT-003",
    "SYN-IMPORT-004",
]


def _record_ids() -> list:
    ids = [synthetic_customer_id(reference) for reference in CUSTOMERS]
    for kind, records in (
        ("key", DATASET.api_keys),
        ("failure", DATASET.failures),
        ("integration", DATASET.integrations),
        ("import", DATASET.imports),
    ):
        ids += [synthetic_record_id(ref, kind, record.slug) for ref, record in records]
    for scoped in DATASET.incidents:
        slug = scoped.incident.slug
        ids.append(synthetic_incident_id(slug))
        ids += [synthetic_update_id(slug, index) for index in range(len(scoped.incident.updates))]
    return ids


def test_dataset_has_eleven_customers_and_the_scenario_customers() -> None:
    assert sorted(CUSTOMERS) == [f"CUST-{n}" for n in range(2001, 2012)]
    scenarios = GROUND_TRUTH["scenarios"]
    assert GROUND_TRUTH["dataset_version"] == "2.1.0"
    assert [scenario["id"] for scenario in scenarios] == SCENARIO_IDS
    # One suite of the three investigation categories; every customer has a scenario.
    assert {scenario["category"] for scenario in scenarios} == {
        "api_authentication",
        "import_failure",
        "service_incident",
    }
    assert {scenario["customer_reference"] for scenario in scenarios} == set(CUSTOMERS)


def test_fixed_ids_are_distinct_and_apart_from_the_demo_seed_namespaces() -> None:
    ids = _record_ids()

    assert len(set(ids)) == len(ids)
    assert SEED_ID_NAMESPACE not in {
        seed_api_authentication.SEED_ID_NAMESPACE,
        seed_import_diagnostics.SEED_ID_NAMESPACE,
        seed_service_incidents.SEED_ID_NAMESPACE,
    }
    assert load_dataset() == DATASET


def test_customer_records_start_after_their_customer_and_parent_records() -> None:
    for ref, key in DATASET.api_keys:
        assert key.created_ago < CUSTOMERS[ref].created_ago, key.slug
    for ref, failure in DATASET.failures:
        assert failure.occurred_ago < CUSTOMERS[ref].created_ago, failure.slug
        if failure.key_slug is not None:
            assert failure.occurred_ago < KEYS[ref, failure.key_slug].created_ago, failure.slug
    for ref, integration in DATASET.integrations:
        assert integration.created_ago < CUSTOMERS[ref].created_ago, integration.slug
    for ref, job in DATASET.imports:
        assert job.integration_slug is not None, job.slug
        assert job.created_ago < INTEGRATIONS[ref, job.integration_slug].created_ago, job.slug
    for scoped in DATASET.incidents:
        for ref in scoped.affected_customer_references:
            assert scoped.incident.started_ago < CUSTOMERS[ref].created_ago, ref


def test_key_timelines_match_the_failure_reasons() -> None:
    for key in KEYS.values():
        for ended_ago in (key.revoked_ago, key.expires_ago):
            if ended_ago is not None and key.last_used_ago is not None:
                # A key is last used before it stops authenticating.
                assert key.last_used_ago > ended_ago, key.slug
    for ref, failure in DATASET.failures:
        if failure.key_slug is None:
            assert failure.reason in {
                AuthenticationFailureReason.UNKNOWN_KEY,
                AuthenticationFailureReason.MISSING_CREDENTIALS,
            }, failure.slug
            continue
        key = KEYS[ref, failure.key_slug]
        if failure.reason is AuthenticationFailureReason.REVOKED_KEY:
            assert key.revoked_ago is not None and failure.occurred_ago < key.revoked_ago
        if failure.reason is AuthenticationFailureReason.EXPIRED_KEY:
            assert key.expires_ago is not None and failure.occurred_ago < key.expires_ago


def test_imports_satisfy_the_status_constraints_and_row_totals() -> None:
    for _, job in DATASET.imports:
        assert (job.failure_reason is not None) == (job.status in FAILED_IMPORT_STATUSES), job.slug
        # All imports are finished, and before the seeding time.
        assert job.status in FINISHED_IMPORT_STATUSES, job.slug
        assert job.duration is not None
        assert job.created_ago - timedelta(seconds=5) - job.duration > timedelta(0), job.slug
        if job.rows is not None:
            total, imported, rejected = job.rows
            assert total == imported + rejected, job.slug
            assert (rejected == 0) == (job.status is ImportStatus.SUCCEEDED), job.slug


def test_incident_timelines_and_scoping_are_consistent() -> None:
    for scoped in DATASET.incidents:
        incident = scoped.incident
        resolved = incident.status is IncidentStatus.RESOLVED
        assert (incident.resolved_ago is not None) == resolved, incident.slug
        assert incident.affects_all_customers == (not scoped.affected_customer_references)
        posted = [update.posted_ago for update in incident.updates]
        assert posted == sorted(posted, reverse=True) and posted[0] <= incident.started_ago
        assert incident.updates[-1].status is incident.status, incident.slug
        if incident.resolved_ago is not None:
            assert posted[-1] == incident.resolved_ago <= incident.started_ago, incident.slug
    # The ongoing scoped incidents leave some customers unaffected.
    assert set(INCIDENTS["INC-9201"].affected_customer_references) == {"CUST-2003", "CUST-2005"}
    assert INCIDENTS["INC-9301"].affected_customer_references == ("CUST-2006",)


def test_history_extends_beyond_the_current_diagnostic_lookbacks() -> None:
    failure_ages = [failure.occurred_ago for _, failure in DATASET.failures]
    import_ages = [job.created_ago for _, job in DATASET.imports]
    resolved_ages = [s.incident.resolved_ago for s in DATASET.incidents if s.incident.resolved_ago]

    for ages, lookback in (
        (failure_ages, diagnostics.FAILURE_LOOKBACK),
        (import_ages, import_diagnostics.FAILURE_LOOKBACK),
        (resolved_ages, RESOLVED_LOOKBACK),
    ):
        assert min(ages) < lookback < max(ages)
        assert max(ages) > timedelta(days=90)


def test_fixture_text_follows_the_ingestion_contracts() -> None:
    texts = [key.name for key in KEYS.values()]
    texts += [failure.endpoint for _, failure in DATASET.failures]
    texts += [text for i in INTEGRATIONS.values() for text in (i.name, i.provider)]
    texts += [
        text for _, job in DATASET.imports for text in (job.source, job.error_summary) if text
    ]
    incident_texts = [
        text
        for scoped in DATASET.incidents
        for text in (
            scoped.incident.title,
            scoped.incident.summary,
            *(update.message for update in scoped.incident.updates),
        )
    ]

    assert [text for text in texts + incident_texts if redact_secret_text(text) != text] == []
    # Incident text never names customers.
    customer_words = {word for c in CUSTOMERS.values() for word in (c.reference, c.name)}
    assert [t for t in incident_texts if any(word in t for word in customer_words)] == []


def _fixture_record_ids() -> set[str]:
    ids = {f"api_key:{ref}/{slug}" for ref, slug in KEYS}
    ids |= {f"authentication_failure:{ref}/{f.slug}" for ref, f in DATASET.failures}
    ids |= {f"integration:{ref}/{slug}" for ref, slug in INTEGRATIONS}
    ids |= {f"import_job:{ref}/{job.slug}" for ref, job in DATASET.imports}
    for reference, scoped in INCIDENTS.items():
        ids.add(f"incident:{reference}")
        ids |= {f"incident_update:{reference}/{n}" for n in range(len(scoped.incident.updates))}
    return ids


def test_ground_truth_references_resolve_to_fixture_records() -> None:
    record_ids = _fixture_record_ids()

    for scenario in GROUND_TRUTH["scenarios"]:
        references = (
            scenario["supporting_records"] + scenario["contradicting_or_distracting_records"]
        )
        assert set(references) <= record_ids, scenario["id"]
        customer_records = [ref for ref in references if not ref.startswith("incident")]
        # A scenario's customer records are all its own customer's.
        assert all(f":{scenario['customer_reference']}/" in ref for ref in customer_records)


def test_seeding_does_not_need_and_fixtures_do_not_contain_ground_truth(tmp_path: Path) -> None:
    for path in DATA_DIR.glob("*.json"):
        shutil.copy(path, tmp_path)

    assert load_dataset(tmp_path) == DATASET
    operational_text = "".join(path.read_text() for path in DATA_DIR.glob("*.json"))
    for scenario in GROUND_TRUTH["scenarios"]:
        assert scenario["id"] not in operational_text
        assert scenario["expected_outcome"]["root_cause"] not in operational_text


def _change(data: dict[str, dict], change: str) -> None:
    if change == "unknown customer":
        data["api_authentication.json"]["api_keys"][0]["customer_reference"] = "CUST-9999"
    elif change == "key of another customer":
        # ns-export-401-1 is CUST-2001's; lf-import-prod is CUST-2002's.
        data["api_authentication.json"]["authentication_failures"][0]["key_slug"] = "lf-import-prod"
    elif change == "integration of another customer":
        data["import_diagnostics.json"]["import_jobs"][0]["integration_slug"] = "lf-orders"
    elif change == "unknown demo engineer":
        data["customers.json"]["additive_engineer_access"][0]["engineer_username"] = "mallory"
    elif change == "scoped incident without customers":
        data["service_incidents.json"]["incidents"][0]["affected_customer_references"] = []
    elif change == "duplicate slug":
        jobs = data["import_diagnostics.json"]["import_jobs"]
        jobs.append(jobs[0])
    else:
        data["customers.json"]["customers"][0]["typo_field"] = "x"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("unknown customer", "Unknown customers of API keys"),
        ("key of another customer", "Unknown API keys of the same customer"),
        ("integration of another customer", "Unknown integrations of the same customer"),
        ("unknown demo engineer", "Unknown demo engineers"),
        ("scoped incident without customers", "must list affected customers"),
        ("duplicate slug", "Duplicate import job slugs"),
        ("unexpected field", "Unexpected fields in customer 'CUST-2001'"),
    ],
)
def test_load_rejects_inconsistent_fixtures(tmp_path: Path, change: str, message: str) -> None:
    data = {path.name: json.loads(path.read_text()) for path in DATA_DIR.glob("*.json")}
    _change(data, change)
    for name, content in data.items():
        (tmp_path / name).write_text(json.dumps(content))

    with pytest.raises(ValueError, match=message):
        load_dataset(tmp_path)
