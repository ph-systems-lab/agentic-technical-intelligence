import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from evaluation_datasets import (
    SPLITS,
    DatasetExistsError,
    DatasetMismatchError,
    DatasetValidationError,
    GroundTruth,
    PhoenixDatasetStore,
    SplitAssignments,
    StoredDataset,
    assign_new_customers,
    dataset_examples,
    dataset_name,
    examples_sha256,
    hashed_split,
    load_ground_truth,
    load_splits,
    save_splits,
    upload_datasets,
    validate_ground_truth,
)
from phoenix.client.resources.datasets import DatasetUploadError

GROUND_TRUTH = load_ground_truth()
HELD_OUT_CUSTOMERS = {"CUST-2004", "CUST-2005", "CUST-2006", "CUST-2008", "CUST-2009"}
NAMES = [dataset_name(split, GROUND_TRUTH.version) for split in SPLITS]


def _ground_truth(change: Any = None, **customers: str) -> GroundTruth:
    """Return a copy of the ground truth, with scenarios changed and customers reassigned."""
    scenarios = copy.deepcopy(list(GROUND_TRUTH.scenarios))
    if change is not None:
        change(scenarios)
    assignments = {**GROUND_TRUTH.splits.customers, **customers}
    return replace(
        GROUND_TRUTH,
        scenarios=scenarios,
        splits=replace(GROUND_TRUTH.splits, customers=assignments),
    )


def _scenario(scenarios: list[dict[str, Any]], scenario_id: str) -> dict[str, Any]:
    return next(s for s in scenarios if s["id"] == scenario_id)


def _errors(ground_truth: GroundTruth) -> list[str]:
    with pytest.raises(DatasetValidationError) as caught:
        validate_ground_truth(ground_truth)
    return caught.value.errors


# Split assignments


def test_the_stored_split_keeps_the_original_six_and_five_cases() -> None:
    held_out = {s["id"] for s in GROUND_TRUTH.scenarios if GROUND_TRUTH.split_of(s) == "held_out"}

    assert held_out == {
        "SYN-AUTH-002",
        "SYN-AUTH-004",
        "SYN-IMPORT-002",
        "SYN-IMPORT-004",
        "SYN-INCIDENT-003",
    }
    assert {c for c, s in GROUND_TRUTH.splits.customers.items() if s == "held_out"} == (
        HELD_OUT_CUSTOMERS
    )
    assert len(GROUND_TRUTH.scenarios) - len(held_out) == 6


def test_the_demonstrations_investigate_no_held_out_customer() -> None:
    demo_scenarios = (Path(__file__).parents[1] / "frontend/src/demo/scenarios.ts").read_text()

    for customer in HELD_OUT_CUSTOMERS:
        assert f'"{customer}"' not in demo_scenarios


def test_hashed_split_is_deterministic_and_follows_the_seed_and_ratio() -> None:
    references = [f"CUST-{n}" for n in range(3000, 3400)]

    first = [hashed_split(r, "seed-a", 0.3) for r in references]
    assert first == [hashed_split(r, "seed-a", 0.3) for r in references]
    assert first != [hashed_split(r, "seed-b", 0.3) for r in references]
    assert 0.2 < first.count("held_out") / len(references) < 0.4
    assert {hashed_split(r, "seed-a", 0.000001) for r in references} == {"development"}
    assert {hashed_split(r, "seed-a", 0.999999) for r in references} == {"held_out"}


def test_new_customers_are_hashed_and_stored_assignments_never_move() -> None:
    stored = SplitAssignments("seed-a", 0.5, {"CUST-1": "held_out", "CUST-2": "development"})
    new = [f"CUST-{n}" for n in range(3, 40)]

    for seed, ratio in (("seed-a", 0.5), ("seed-b", 0.01), ("seed-c", 0.99)):
        assigned = assign_new_customers(replace(stored, seed=seed, held_out_ratio=ratio), new)
        assert assigned.customers["CUST-1"] == "held_out"
        assert assigned.customers["CUST-2"] == "development"
        assert all(assigned.customers[c] == hashed_split(c, seed, ratio) for c in new)
    # Adding customers in another order or later gives each the same split.
    once = assign_new_customers(stored, new)
    later = assign_new_customers(assign_new_customers(stored, new[:5]), reversed(new))
    assert once == later


@pytest.mark.parametrize("ratio", [0, 1, 1.5])
def test_new_customers_need_a_ratio_between_zero_and_one(ratio: float) -> None:
    with pytest.raises(ValueError, match="held_out_ratio"):
        assign_new_customers(SplitAssignments("seed", ratio, {}), ["CUST-1"])


def test_split_assignments_round_trip_through_the_file(tmp_path: Path) -> None:
    path = tmp_path / "splits.json"

    save_splits(GROUND_TRUTH.splits, path)

    assert load_splits(path) == GROUND_TRUTH.splits


# Validation


def test_the_dataset_is_valid_and_reports_overlaps_and_balance() -> None:
    report = validate_ground_truth(GROUND_TRUTH)

    assert report.shared_distractors == {
        "incident:INC-9201": ["SYN-IMPORT-004", "SYN-INCIDENT-002"],
        "incident:INC-9202": [
            "SYN-AUTH-001",
            "SYN-AUTH-002",
            "SYN-IMPORT-001",
            "SYN-IMPORT-003",
            "SYN-INCIDENT-001",
            "SYN-INCIDENT-002",
            "SYN-INCIDENT-003",
        ],
        "incident:INC-9206": ["SYN-INCIDENT-001", "SYN-INCIDENT-003"],
        "incident:INC-9301": ["SYN-AUTH-002", "SYN-INCIDENT-002"],
    }
    # Its updates support SYN-INCIDENT-001; the incident distracts in SYN-IMPORT-004.
    assert report.mixed_roles == {
        "incident:INC-9201": ["SYN-IMPORT-004 (distractor)", "SYN-INCIDENT-001 (supporting)"]
    }
    assert report.balance["held_out"] == {
        "category": {"api_authentication": 2, "import_failure": 2, "service_incident": 1},
        "expected_confidence": {"moderate": 3, "low": 2},
    }


def test_duplicate_ids_unknown_customers_and_records_are_all_reported() -> None:
    def change(scenarios: list[dict[str, Any]]) -> None:
        scenarios.append(copy.deepcopy(scenarios[0]))
        _scenario(scenarios, "SYN-INCIDENT-001")["supporting_records"].append(
            "api_key:CUST-2003/missing"
        )
        # This scenario has no supporting records, which would also belong to another customer.
        _scenario(scenarios, "SYN-INCIDENT-002")["customer_reference"] = "CUST-9999"

    errors = _errors(_ground_truth(change))

    assert errors == [
        "Duplicate scenario ID SYN-AUTH-001.",
        "Scenario SYN-INCIDENT-001 references unknown record api_key:CUST-2003/missing.",
        "Scenario SYN-INCIDENT-002 has unknown customer CUST-9999.",
    ]


def test_inconsistent_assignments_are_rejected() -> None:
    ground_truth = _ground_truth(**{"CUST-2001": "test", "CUST-9999": "held_out"})

    assert _errors(ground_truth) == [
        "Customer CUST-2001 has unknown split 'test'.",
        "Split assigned to unknown customer CUST-9999.",
    ]


def test_a_customer_without_a_split_is_rejected() -> None:
    customers = dict(GROUND_TRUTH.splits.customers)
    del customers["CUST-2001"]
    ground_truth = replace(GROUND_TRUTH, splits=replace(GROUND_TRUTH.splits, customers=customers))

    assert _errors(ground_truth) == ["Scenario SYN-AUTH-001's customer CUST-2001 has no split."]


def test_an_empty_split_is_rejected() -> None:
    ground_truth = _ground_truth(**dict.fromkeys(HELD_OUT_CUSTOMERS, "development"))

    assert _errors(ground_truth) == ["Split held_out has no scenarios."]


def test_supporting_records_shared_across_splits_are_rejected() -> None:
    def change(scenarios: list[dict[str, Any]]) -> None:
        # An update of INC-9201, which supports SYN-INCIDENT-001, counts as the incident.
        _scenario(scenarios, "SYN-IMPORT-004")["supporting_records"].append("incident:INC-9201")

    assert _errors(_ground_truth(change)) == [
        "Supporting record incident:INC-9201 is shared across splits by SYN-IMPORT-004, "
        "SYN-INCIDENT-001."
    ]


def test_causal_events_shared_across_splits_are_rejected() -> None:
    def change(scenarios: list[dict[str, Any]]) -> None:
        _scenario(scenarios, "SYN-AUTH-001")["causal_events"] = ["event:key-rotation"]
        _scenario(scenarios, "SYN-AUTH-002")["causal_events"] = ["event:key-rotation"]

    assert _errors(_ground_truth(change)) == [
        "Causal event event:key-rotation is shared across splits by SYN-AUTH-001, SYN-AUTH-002."
    ]


@pytest.mark.parametrize(
    "events",
    [
        # A string is not a list of events, even though each of its characters is text.
        "event:key-rotation",
        ["event:key-rotation", ""],
        ["event:key-rotation", "  "],
        ["event:key-rotation", 7],
        {"event": "event:key-rotation"},
        None,
    ],
)
def test_causal_events_must_be_a_list_of_nonblank_strings(events: object) -> None:
    def change(scenarios: list[dict[str, Any]]) -> None:
        # Development lists the event; the held-out case's malformed field must not hide it.
        _scenario(scenarios, "SYN-AUTH-001")["causal_events"] = ["event:key-rotation"]
        _scenario(scenarios, "SYN-AUTH-002")["causal_events"] = events

    assert _errors(_ground_truth(change)) == [
        "Scenario SYN-AUTH-002's causal_events must be a list of nonblank strings."
    ]


def test_supporting_records_of_another_customer_are_rejected() -> None:
    def change(scenarios: list[dict[str, Any]]) -> None:
        # A real CUST-2006 failure, cited by no other scenario, supporting a CUST-2001 case.
        _scenario(scenarios, "SYN-AUTH-001")["supporting_records"].append(
            "authentication_failure:CUST-2006/hl-missing-noise"
        )

    assert _errors(_ground_truth(change)) == [
        "Scenario SYN-AUTH-001's supporting record "
        "authentication_failure:CUST-2006/hl-missing-noise does not apply to its customer "
        "CUST-2001."
    ]


def test_an_incident_scoped_to_another_customer_cannot_support_a_scenario() -> None:
    def change(scenarios: list[dict[str, Any]]) -> None:
        # INC-9301 affects only CUST-2006; move it from distractor to supporting for CUST-2011.
        scenario = _scenario(scenarios, "SYN-INCIDENT-002")
        scenario["contradicting_or_distracting_records"].remove("incident:INC-9301")
        scenario["supporting_records"].append("incident:INC-9301")

    assert _errors(_ground_truth(change)) == [
        "Scenario SYN-INCIDENT-002's supporting record incident:INC-9301 does not apply to its "
        "customer CUST-2011."
    ]


def test_an_update_of_an_incident_scoped_to_another_customer_cannot_support_a_scenario() -> None:
    def change(scenarios: list[dict[str, Any]]) -> None:
        _scenario(scenarios, "SYN-INCIDENT-002")["supporting_records"].append(
            "incident_update:INC-9301/0"
        )

    assert _errors(_ground_truth(change)) == [
        "Scenario SYN-INCIDENT-002's supporting record incident_update:INC-9301/0 does not "
        "apply to its customer CUST-2011."
    ]


@pytest.mark.parametrize(
    "reference",
    [
        # Global incidents apply to every customer.
        "incident:INC-9202",
        "incident_update:INC-9203/1",
        # INC-9205 is scoped to CUST-2001 and CUST-2004.
        "incident:INC-9205",
        "incident_update:INC-9205/0",
    ],
)
def test_global_incidents_and_incidents_scoped_to_the_customer_can_support_it(
    reference: str,
) -> None:
    def change(scenarios: list[dict[str, Any]]) -> None:
        _scenario(scenarios, "SYN-AUTH-001")["supporting_records"].append(reference)

    validate_ground_truth(_ground_truth(change))


def test_incidents_of_other_customers_remain_valid_distractors() -> None:
    # INC-9301 affects only CUST-2006; SYN-INCIDENT-002 (CUST-2011) lists it as a distractor.
    scenario = next(s for s in GROUND_TRUTH.scenarios if s["id"] == "SYN-INCIDENT-002")
    assert "incident:INC-9301" in scenario["contradicting_or_distracting_records"]

    validate_ground_truth(GROUND_TRUTH)


def test_causal_events_within_a_split_are_allowed() -> None:
    def change(scenarios: list[dict[str, Any]]) -> None:
        _scenario(scenarios, "SYN-AUTH-001")["causal_events"] = ["event:key-rotation"]
        _scenario(scenarios, "SYN-AUTH-003")["causal_events"] = ["event:key-rotation"]

    validate_ground_truth(_ground_truth(change))


# Examples


def test_each_scenario_is_an_example_of_exactly_its_customers_split() -> None:
    examples = {split: dataset_examples(GROUND_TRUTH, split) for split in SPLITS}

    ids = [e["input"]["scenario_id"] for split in SPLITS for e in examples[split]]
    assert sorted(ids) == sorted(s["id"] for s in GROUND_TRUTH.scenarios)
    held_out = {e["input"]["customer_reference"] for e in examples["held_out"]}
    assert held_out == HELD_OUT_CUSTOMERS
    for split in SPLITS:
        assert {e["metadata"]["split"] for e in examples[split]} == {split}


def test_example_input_holds_only_what_an_engineer_provides() -> None:
    scenario = GROUND_TRUTH.scenarios[0]
    example = dataset_examples(GROUND_TRUTH, "development")[0]

    assert example["input"] == {
        "scenario_id": scenario["id"],
        "customer_reference": scenario["customer_reference"],
        "problem_description": scenario["engineer_problem"],
    }
    assert example["output"]["expected_outcome"] == scenario["expected_outcome"]
    assert example["metadata"]["dataset_version"] == GROUND_TRUTH.version
    assert example["metadata"]["uncertain_outcome"] is False


def test_the_content_hash_ignores_order_and_detects_changes() -> None:
    examples = dataset_examples(GROUND_TRUTH, "development")
    changed = copy.deepcopy(examples)
    changed[0]["output"]["expected_outcome"]["confidence"] = "high"

    assert examples_sha256(examples) == examples_sha256(list(reversed(examples)))
    assert examples_sha256(examples) != examples_sha256(changed)
    assert examples_sha256(examples) != examples_sha256(dataset_examples(GROUND_TRUTH, "held_out"))


def test_dataset_names_include_the_split_and_version() -> None:
    assert dataset_name("held_out", "2.1.0") == "ati-synthetic-investigations-held-out-v2.1.0"


# Phoenix datasets


class FakeStore:
    """Phoenix datasets in memory; ``concurrent`` datasets appear just before a create."""

    def __init__(self) -> None:
        self.datasets: dict[str, StoredDataset] = {}
        self.concurrent: dict[str, Sequence[Mapping[str, Any]]] = {}
        self.fail_creating: str | None = None
        self.created: list[str] = []

    def _store(self, name: str, examples: Sequence[Mapping[str, Any]]) -> None:
        number = len(self.datasets) + 1
        # Phoenix returns the examples in its own form, with server-side fields added.
        stored = [{**json.loads(json.dumps(e)), "id": f"ex-{i}"} for i, e in enumerate(examples)]
        self.datasets[name] = StoredDataset(f"dataset-{number}", f"version-{number}", stored)

    def find(self, name: str) -> StoredDataset | None:
        return self.datasets.get(name)

    def create(self, name: str, examples: Sequence[Mapping[str, Any]], description: str) -> None:
        if name in self.concurrent:
            self._store(name, self.concurrent.pop(name))
        if name in self.datasets:
            raise DatasetExistsError(name)
        if name == self.fail_creating:
            raise DatasetUploadError("Dataset upload failed: status=500")
        self._store(name, examples)
        self.created.append(name)


def _examples(split: str) -> list[dict[str, Any]]:
    return dataset_examples(GROUND_TRUTH, split)


def test_upload_creates_both_datasets_then_reuses_the_same_versions() -> None:
    store = FakeStore()

    first = upload_datasets(store, GROUND_TRUTH)
    second = upload_datasets(store, GROUND_TRUTH)

    assert [(r.name, r.created) for r in first] == [(name, True) for name in NAMES]
    assert [(r.name, r.created) for r in second] == [(name, False) for name in NAMES]
    assert [r.version_id for r in second] == [r.version_id for r in first]
    assert store.created == NAMES


def test_a_mismatch_in_either_dataset_prevents_creating_the_other() -> None:
    store = FakeStore()
    changed = _examples("held_out")
    changed[0]["output"]["expected_outcome"]["confidence"] = "high"
    store._store(NAMES[1], changed)

    with pytest.raises(DatasetMismatchError, match=NAMES[1]):
        upload_datasets(store, GROUND_TRUTH)

    assert store.created == []


def test_an_invalid_dataset_writes_nothing() -> None:
    store = FakeStore()
    ground_truth = _ground_truth(**dict.fromkeys(HELD_OUT_CUSTOMERS, "development"))

    with pytest.raises(DatasetValidationError):
        upload_datasets(store, ground_truth)

    assert store.datasets == {}


def test_an_identical_dataset_created_concurrently_is_reused() -> None:
    store = FakeStore()
    store.concurrent[NAMES[0]] = _examples("development")

    results = upload_datasets(store, GROUND_TRUTH)

    assert [(r.name, r.created) for r in results] == [(NAMES[0], False), (NAMES[1], True)]


def test_a_different_dataset_created_concurrently_is_a_mismatch() -> None:
    store = FakeStore()
    store.concurrent[NAMES[0]] = _examples("development")[:1]

    with pytest.raises(DatasetMismatchError, match=NAMES[0]):
        upload_datasets(store, GROUND_TRUTH)

    assert store.created == []


def test_an_upload_failure_keeps_the_dataset_created_before_it() -> None:
    store = FakeStore()
    store.fail_creating = NAMES[1]

    with pytest.raises(DatasetUploadError):
        upload_datasets(store, GROUND_TRUTH)
    store.fail_creating = None
    results = upload_datasets(store, GROUND_TRUTH)

    assert [(r.name, r.created) for r in results] == [(NAMES[0], False), (NAMES[1], True)]


# Phoenix create-only uploads


def _store_answering(status: int, requests: list[httpx.Request]) -> PhoenixDatasetStore:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json={"data": {"dataset_id": "d", "version_id": "v"}})

    transport = httpx.MockTransport(handler)
    return PhoenixDatasetStore(httpx.Client(base_url="http://phoenix", transport=transport))


def test_create_posts_a_create_only_upload() -> None:
    requests: list[httpx.Request] = []

    _store_answering(200, requests).create(NAMES[0], _examples("development"), "description")

    (request,) = requests
    assert request.url.path == "/v1/datasets/upload"
    body = json.loads(request.content)
    assert body["action"] == "create"
    assert body["name"] == NAMES[0]
    assert body["inputs"] == [e["input"] for e in _examples("development")]


def test_create_reports_an_existing_name_as_a_conflict() -> None:
    with pytest.raises(DatasetExistsError):
        _store_answering(409, []).create(NAMES[0], _examples("development"), "description")


def test_create_reports_other_rejections_as_upload_errors() -> None:
    with pytest.raises(DatasetUploadError, match="status=422"):
        _store_answering(422, []).create(NAMES[0], _examples("development"), "description")
