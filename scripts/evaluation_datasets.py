"""Synthetic evaluation scenarios, their splits, and their Phoenix datasets.

Development only. This module lives outside the application package and is
never part of a deployment; ``evaluate_investigations.py`` is its command line.

Scenarios are split by customer into ``development`` cases, for iterating on
prompts, models, and agent strategies, and ``held_out`` cases, for an
independent measure. ``data/synthetic/ground_truth/splits.json`` stores each
customer's split. A customer without one is assigned deterministically by
hashing its reference with the file's ``seed`` and comparing the result with
``held_out_ratio``; assignments, once stored, are never changed, even when the
seed or ratio is.

The whole dataset is validated before anything is written to Phoenix. Each
split becomes one Phoenix dataset, named after the split and the scenario
file's ``dataset_version``. Datasets are only created, never updated: an
existing dataset with the same examples is reused unchanged.

Each example's input is only what an engineer starting the investigation
provides, plus the scenario ID; the expected outcome and the record references
are its output, which the investigation never sees.
"""

import hashlib
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx
from phoenix.client import Client
from phoenix.client.resources.datasets import DatasetUploadError
from seed_synthetic import DATA_DIR, DATASET, SyntheticDataset

logger = logging.getLogger("agentic_technical_intelligence.evaluate_investigations")

GROUND_TRUTH_PATH = DATA_DIR / "ground_truth" / "scenarios.json"
SPLITS_PATH = DATA_DIR / "ground_truth" / "splits.json"
SPLITS = ("development", "held_out")
DATASET_NAME_PREFIX = "ati-synthetic-investigations"
# Expected confidence of scenarios whose evidence cannot establish a single cause.
UNCERTAIN_CONFIDENCES = frozenset({"low", "insufficient_evidence"})
PHOENIX_TIMEOUT_SECONDS = 30


class DatasetValidationError(Exception):
    """Raised when the scenarios or split assignments are invalid.

    Attributes:
        errors: Every problem found.
    """

    def __init__(self, errors: Sequence[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = list(errors)


class DatasetMismatchError(Exception):
    """Raised when a Phoenix dataset of the same name holds different examples."""


class DatasetExistsError(Exception):
    """Raised when a create-only upload finds a dataset of the same name."""


@dataclass(frozen=True)
class SplitAssignments:
    """The stored split of each customer, and how new customers are assigned.

    Attributes:
        seed: Hashed with a new customer's reference to assign its split.
        held_out_ratio: The share of new customers assigned to ``held_out``.
        customers: Each assigned customer's split, by customer reference.
    """

    seed: str
    held_out_ratio: float
    customers: Mapping[str, str]


@dataclass(frozen=True)
class GroundTruth:
    """The scenarios of one version of the synthetic evaluation suite.

    Attributes:
        version: The scenario file's ``dataset_version``.
        scenarios: The scenarios, in file order.
        splits: The customers' split assignments.
    """

    version: str
    scenarios: Sequence[Mapping[str, Any]]
    splits: SplitAssignments

    def split_of(self, scenario: Mapping[str, Any]) -> str:
        """Return the split of a scenario: its customer's."""
        return self.splits.customers[scenario["customer_reference"]]


@dataclass
class ValidationReport:
    """Informational findings of a valid dataset.

    Attributes:
        shared_distractors: Records that are distractors in both splits, with
            the scenarios referencing them.
        mixed_roles: Records that support a scenario in one split and are a
            distractor in the other, with the scenarios and roles.
        balance: Per split, the scenario count by category and by expected
            confidence. Balance is not required.
    """

    shared_distractors: dict[str, list[str]] = field(default_factory=dict)
    mixed_roles: dict[str, list[str]] = field(default_factory=dict)
    balance: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetResult:
    """A Phoenix dataset that holds a split's examples.

    Attributes:
        name: The dataset name.
        dataset_id: Phoenix's dataset ID.
        version_id: Phoenix's ID of the dataset version holding the examples.
        created: Whether this run created the dataset.
    """

    name: str
    dataset_id: str
    version_id: str
    created: bool


@dataclass(frozen=True)
class StoredDataset:
    """The latest version of a dataset as Phoenix stores it."""

    dataset_id: str
    version_id: str
    examples: Sequence[Mapping[str, Any]]


class DatasetStore(Protocol):
    """The Phoenix dataset operations the script uses."""

    def find(self, name: str) -> StoredDataset | None:
        """Return the latest version of the dataset named ``name``, if it exists."""
        ...

    def create(self, name: str, examples: Sequence[Mapping[str, Any]], description: str) -> None:
        """Create a dataset; raise DatasetExistsError if one of the name exists."""
        ...


# Split assignments


def hashed_split(customer_reference: str, seed: str, held_out_ratio: float) -> str:
    """Return the split that hashing assigns to a customer.

    Args:
        customer_reference: The customer's reference.
        seed: Mixed into the hash, so another seed gives another assignment.
        held_out_ratio: The expected share of customers assigned to ``held_out``.

    Returns:
        ``held_out`` or ``development``.
    """
    digest = hashlib.sha256(f"{seed}:{customer_reference}".encode()).digest()
    position = int.from_bytes(digest[:8], "big") / 2**64
    return "held_out" if position < held_out_ratio else "development"


def assign_new_customers(
    splits: SplitAssignments, customer_references: Iterable[str]
) -> SplitAssignments:
    """Assign a hashed split to each customer that has none, keeping every stored one.

    Args:
        splits: The stored assignments, seed, and ratio.
        customer_references: The customers that need a split.

    Returns:
        The assignments with the new customers added.

    Raises:
        ValueError: If the held-out ratio is not between 0 and 1.
    """
    if not 0 < splits.held_out_ratio < 1:
        raise ValueError(f"held_out_ratio must be between 0 and 1, got {splits.held_out_ratio}.")
    customers = dict(splits.customers)
    for reference in customer_references:
        if reference not in customers:
            customers[reference] = hashed_split(reference, splits.seed, splits.held_out_ratio)
    return SplitAssignments(splits.seed, splits.held_out_ratio, dict(sorted(customers.items())))


def load_splits(path: Path = SPLITS_PATH) -> SplitAssignments:
    """Read the split assignments file."""
    content = json.loads(path.read_text())
    return SplitAssignments(
        seed=content["seed"],
        held_out_ratio=content["held_out_ratio"],
        customers=content["customers"],
    )


def save_splits(splits: SplitAssignments, path: Path = SPLITS_PATH) -> None:
    """Write the split assignments file."""
    content = {
        "seed": splits.seed,
        "held_out_ratio": splits.held_out_ratio,
        "customers": dict(splits.customers),
    }
    path.write_text(json.dumps(content, indent=2) + "\n")


def load_ground_truth(
    path: Path = GROUND_TRUTH_PATH, splits: SplitAssignments | None = None
) -> GroundTruth:
    """Read the scenario file and the split assignments, without validating them.

    Args:
        path: The scenario file.
        splits: The split assignments; by default, read from ``SPLITS_PATH``.

    Returns:
        The scenarios, their dataset version, and the split assignments.
    """
    content = json.loads(path.read_text())
    return GroundTruth(
        version=content["dataset_version"],
        scenarios=content["scenarios"],
        splits=splits or load_splits(),
    )


# Validation


def fixture_record_references(dataset: SyntheticDataset = DATASET) -> set[str]:
    """Return the references that scenarios may use for the synthetic fixtures' records."""
    references = {f"api_key:{ref}/{key.slug}" for ref, key in dataset.api_keys}
    references |= {f"authentication_failure:{ref}/{f.slug}" for ref, f in dataset.failures}
    references |= {f"integration:{ref}/{i.slug}" for ref, i in dataset.integrations}
    references |= {f"import_job:{ref}/{job.slug}" for ref, job in dataset.imports}
    for scoped in dataset.incidents:
        incident = scoped.incident
        references.add(f"incident:{incident.reference}")
        references |= {
            f"incident_update:{incident.reference}/{n}" for n in range(len(incident.updates))
        }
    return references


def _overlap_key(reference: str) -> str:
    """Return the record a reference counts as for overlaps: an update is its incident."""
    kind, _, identifier = reference.partition(":")
    if kind == "incident_update":
        return f"incident:{identifier.split('/')[0]}"
    return reference


def incident_scopes(dataset: SyntheticDataset = DATASET) -> dict[str, frozenset[str]]:
    """Return each incident's affected customers, by reference; empty for a global incident."""
    return {
        scoped.incident.reference: frozenset(scoped.affected_customer_references)
        for scoped in dataset.incidents
    }


def _applies_to_customer(
    reference: str, customer: str, scopes: Mapping[str, frozenset[str]]
) -> bool:
    """Return whether a record can be retrieved when investigating ``customer``.

    A customer record applies only to its owner. An incident, and each of its
    updates, applies to every customer if it is global, and otherwise only to
    its affected customers.
    """
    kind, _, identifier = reference.partition(":")
    if kind in {"incident", "incident_update"}:
        affected = scopes.get(identifier.split("/")[0], frozenset())
        return not affected or customer in affected
    return identifier.split("/")[0] == customer


def _record_errors(
    scenario: Mapping[str, Any], references: set[str], scopes: Mapping[str, frozenset[str]]
) -> list[str]:
    """Check that a scenario's records exist and its supporting records are retrievable.

    The investigation sees only its own customer's records and the incidents
    that apply to that customer, so another supporting record could never be
    observed. Distractors are not checked: other customers' incidents are
    intentional distractors.
    """
    cited = scenario["supporting_records"] + scenario["contradicting_or_distracting_records"]
    errors = [
        f"Scenario {scenario['id']} references unknown record {reference}."
        for reference in cited
        if reference not in references
    ]
    errors += [
        f"Scenario {scenario['id']}'s supporting record {reference} does not apply to its "
        f"customer {scenario['customer_reference']}."
        for reference in scenario["supporting_records"]
        if reference in references
        and not _applies_to_customer(reference, scenario["customer_reference"], scopes)
    ]
    return errors


def _causal_event_errors(scenario: Mapping[str, Any]) -> list[str]:
    events = scenario.get("causal_events", [])
    if not isinstance(events, list) or not all(
        isinstance(event, str) and event.strip() for event in events
    ):
        return [f"Scenario {scenario['id']}'s causal_events must be a list of nonblank strings."]
    return []


def _scenario_errors(ground_truth: GroundTruth, dataset: SyntheticDataset) -> list[str]:
    customers = {customer.reference for customer in dataset.customers}
    references = fixture_record_references(dataset)
    scopes = incident_scopes(dataset)
    ids = Counter(scenario["id"] for scenario in ground_truth.scenarios)
    errors = [f"Duplicate scenario ID {i}." for i, count in ids.items() if count > 1]
    for scenario in ground_truth.scenarios:
        customer = scenario["customer_reference"]
        if customer not in customers:
            errors.append(f"Scenario {scenario['id']} has unknown customer {customer}.")
        elif customer not in ground_truth.splits.customers:
            errors.append(f"Scenario {scenario['id']}'s customer {customer} has no split.")
        errors += _record_errors(scenario, references, scopes)
        errors += _causal_event_errors(scenario)
    return errors


def _assignment_errors(ground_truth: GroundTruth, dataset: SyntheticDataset) -> list[str]:
    customers = {customer.reference for customer in dataset.customers}
    errors = []
    for customer, split in ground_truth.splits.customers.items():
        if customer not in customers:
            errors.append(f"Split assigned to unknown customer {customer}.")
        if split not in SPLITS:
            errors.append(f"Customer {customer} has unknown split {split!r}.")
    return errors


def _roles(ground_truth: GroundTruth, key: str) -> dict[str, dict[str, set[str]]]:
    """Return, per record (or causal event) and split, the scenarios listing it under ``key``."""
    roles: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for scenario in ground_truth.scenarios:
        split = ground_truth.split_of(scenario)
        for reference in scenario.get(key, []):
            roles[_overlap_key(reference)][split].add(scenario["id"])
    return roles


def _in_both_splits(roles: Mapping[str, Mapping[str, set[str]]]) -> dict[str, list[str]]:
    return {
        reference: sorted(set().union(*by_split.values()))
        for reference, by_split in sorted(roles.items())
        if all(by_split.get(split) for split in SPLITS)
    }


def _overlap_errors(ground_truth: GroundTruth) -> list[str]:
    errors = [
        f"Supporting record {reference} is shared across splits by {', '.join(ids)}."
        for reference, ids in _in_both_splits(_roles(ground_truth, "supporting_records")).items()
    ]
    errors += [
        f"Causal event {event} is shared across splits by {', '.join(ids)}."
        for event, ids in _in_both_splits(_roles(ground_truth, "causal_events")).items()
    ]
    return errors


def _mixed_roles(ground_truth: GroundTruth) -> dict[str, list[str]]:
    """Return records supporting a scenario in one split and distracting in the other."""
    supporting = _roles(ground_truth, "supporting_records")
    distracting = _roles(ground_truth, "contradicting_or_distracting_records")
    mixed = {}
    for reference in sorted(supporting.keys() & distracting.keys()):
        uses: set[str] = set()
        for split, other in (SPLITS, SPLITS[::-1]):
            if supporting[reference].get(split) and distracting[reference].get(other):
                uses |= {f"{i} (supporting)" for i in supporting[reference][split]}
                uses |= {f"{i} (distractor)" for i in distracting[reference][other]}
        if uses:
            mixed[reference] = sorted(uses)
    return mixed


def _balance(ground_truth: GroundTruth) -> dict[str, dict[str, dict[str, int]]]:
    balance = {}
    for split in SPLITS:
        cases = [s for s in ground_truth.scenarios if ground_truth.split_of(s) == split]
        balance[split] = {
            "category": dict(Counter(s["category"] for s in cases)),
            "expected_confidence": dict(
                Counter(s["expected_outcome"]["confidence"] for s in cases)
            ),
        }
    return balance


def validate_ground_truth(
    ground_truth: GroundTruth, dataset: SyntheticDataset = DATASET
) -> ValidationReport:
    """Check the scenarios and split assignments, reporting every problem at once.

    A dataset is invalid if a scenario ID is duplicated; a scenario's customer
    is not a fixture customer or has no split; an assignment names an unknown
    customer or split; a scenario references a record the fixtures do not
    have, or a supporting record that does not apply to the scenario's
    customer (another customer's record, or an incident scoped to other
    customers, or one of its updates); ``causal_events`` is not
    a list of nonblank strings; a split has no scenarios; or a supporting
    record or explicit causal event is used by scenarios of both splits. An incident
    update counts as its incident for these overlaps. Split membership is
    checked only once every scenario has a valid split.

    Args:
        ground_truth: The scenarios and split assignments.
        dataset: The synthetic fixtures that the references must resolve to.

    Returns:
        The informational findings: distractors shared across splits, records
        with mixed roles across splits, and the splits' balance.

    Raises:
        DatasetValidationError: If the dataset is invalid.
    """
    errors = _scenario_errors(ground_truth, dataset) + _assignment_errors(ground_truth, dataset)
    if not errors:
        used = {ground_truth.split_of(s) for s in ground_truth.scenarios}
        errors += [f"Split {split} has no scenarios." for split in SPLITS if split not in used]
        errors += _overlap_errors(ground_truth)
    if errors:
        raise DatasetValidationError(errors)
    distracting = _roles(ground_truth, "contradicting_or_distracting_records")
    return ValidationReport(
        shared_distractors=_in_both_splits(distracting),
        mixed_roles=_mixed_roles(ground_truth),
        balance=_balance(ground_truth),
    )


def log_report(report: ValidationReport) -> None:
    """Log the informational findings of a valid dataset."""
    for reference, ids in report.shared_distractors.items():
        logger.info("Distractor shared across splits: record=%s scenarios=%s", reference, ids)
    for reference, uses in report.mixed_roles.items():
        logger.info("Record with mixed roles across splits: record=%s uses=%s", reference, uses)
    for split, counts in report.balance.items():
        logger.info("Split balance: split=%s %s", split, json.dumps(counts, sort_keys=True))


# Phoenix datasets


def dataset_name(split: str, version: str) -> str:
    """Return the Phoenix dataset name of a split of a dataset version."""
    return f"{DATASET_NAME_PREFIX}-{split.replace('_', '-')}-v{version}"


def dataset_examples(ground_truth: GroundTruth, split: str) -> list[dict[str, Any]]:
    """Return the Phoenix examples of a split's scenarios.

    Args:
        ground_truth: The scenarios.
        split: The split whose scenarios to return.

    Returns:
        One example per scenario, with ``input``, ``output``, and ``metadata``.
    """
    return [
        {
            "input": {
                "scenario_id": scenario["id"],
                "customer_reference": scenario["customer_reference"],
                "problem_description": scenario["engineer_problem"],
            },
            "output": {
                "expected_outcome": scenario["expected_outcome"],
                "supporting_records": scenario["supporting_records"],
                "contradicting_or_distracting_records": scenario[
                    "contradicting_or_distracting_records"
                ],
                "useful_tools": scenario["useful_tools"],
            },
            "metadata": {
                "scenario_id": scenario["id"],
                "category": scenario["category"],
                "split": split,
                "dataset_version": ground_truth.version,
                "expected_confidence": scenario["expected_outcome"]["confidence"],
                "uncertain_outcome": (
                    scenario["expected_outcome"]["confidence"] in UNCERTAIN_CONFIDENCES
                ),
            },
        }
        for scenario in ground_truth.scenarios
        if ground_truth.split_of(scenario) == split
    ]


def _canonical(examples: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the examples' contents in an order- and key-order-independent form."""
    return sorted(
        json.dumps({key: example[key] for key in ("input", "output", "metadata")}, sort_keys=True)
        for example in examples
    )


def examples_sha256(examples: Sequence[Mapping[str, Any]]) -> str:
    """Return a hash of the examples' contents, independent of order and key order.

    Phoenix can reissue a deleted dataset's IDs, so experiments record this
    hash to identify the examples they ran on.
    """
    return hashlib.sha256(json.dumps(_canonical(examples)).encode()).hexdigest()


class PhoenixDatasetStore:
    """Reads Phoenix datasets with the Phoenix client and creates them create-only.

    The client's ``create_dataset`` updates a dataset that already exists, so
    creation posts the upload itself with ``action=create``, which Phoenix
    rejects with ``409 Conflict`` for an existing name.
    """

    def __init__(self, http: httpx.Client) -> None:
        self._http = http
        self._client = Client(http_client=http)

    def find(self, name: str) -> StoredDataset | None:
        """Return the latest version of the dataset named ``name``, if it exists.

        Raises:
            DatasetMismatchError: If several datasets have the name.
        """
        ids = [d["id"] for d in self._client.datasets.list() if d["name"] == name]
        if not ids:
            return None
        if len(ids) > 1:
            raise DatasetMismatchError(f"Phoenix has {len(ids)} datasets named {name}.")
        dataset = self._client.datasets.get_dataset(dataset=ids[0], timeout=PHOENIX_TIMEOUT_SECONDS)
        return StoredDataset(dataset.id, dataset.version_id, dataset.examples)

    def create(self, name: str, examples: Sequence[Mapping[str, Any]], description: str) -> None:
        """Create a dataset with the examples.

        Raises:
            DatasetExistsError: If a dataset named ``name`` exists.
            DatasetUploadError: If Phoenix rejects the upload for another reason.
        """
        response = self._http.post(
            "v1/datasets/upload",
            params={"sync": "true"},
            json={
                "action": "create",
                "name": name,
                "description": description,
                "inputs": [example["input"] for example in examples],
                "outputs": [example["output"] for example in examples],
                "metadata": [example["metadata"] for example in examples],
            },
            timeout=PHOENIX_TIMEOUT_SECONDS,
        )
        if response.status_code == httpx.codes.CONFLICT:
            raise DatasetExistsError(name)
        if response.is_error:
            raise DatasetUploadError(
                f"Dataset upload failed: name={name} status={response.status_code} "
                f"detail={response.text[:200]}"
            )


def _matching(
    stored: StoredDataset, name: str, examples: Sequence[Mapping[str, Any]], created: bool
) -> DatasetResult:
    if _canonical(stored.examples) != _canonical(examples):
        raise DatasetMismatchError(
            f"Phoenix dataset {name} exists with other examples than the scenario files. It was "
            "not changed. Bump dataset_version in the scenario file when the scenarios or split "
            "assignments change."
        )
    return DatasetResult(name, stored.dataset_id, stored.version_id, created)


def _create(
    store: DatasetStore, name: str, examples: Sequence[Mapping[str, Any]], description: str
) -> DatasetResult:
    """Create a dataset and confirm what Phoenix stored; reuse an identical concurrent one."""
    created = True
    try:
        store.create(name, examples, description)
    except DatasetExistsError:
        logger.info("Phoenix dataset created concurrently, comparing: name=%s", name)
        created = False
    stored = store.find(name)
    if stored is None:
        raise DatasetUploadError(f"Dataset upload failed: {name} is missing after its upload.")
    return _matching(stored, name, examples, created)


def upload_datasets(store: DatasetStore, ground_truth: GroundTruth) -> list[DatasetResult]:
    """Ensure that Phoenix holds one dataset per split of the scenarios' version.

    The dataset is validated, and both dataset names are checked, before
    anything is written. A missing dataset is then created create-only; if
    another run creates it first, its examples are compared instead.

    Args:
        store: The Phoenix datasets.
        ground_truth: The scenarios and split assignments.

    Returns:
        Each split's dataset.

    Raises:
        DatasetValidationError: If the scenarios or assignments are invalid.
        DatasetMismatchError: If a dataset of this version exists with other examples.
        DatasetUploadError: If Phoenix rejects an upload. A dataset created
            before the failure is kept, and a rerun reuses it.
    """
    log_report(validate_ground_truth(ground_truth))
    planned = {dataset_name(s, ground_truth.version): s for s in SPLITS}
    examples = {name: dataset_examples(ground_truth, split) for name, split in planned.items()}
    existing = {name: store.find(name) for name in planned}
    results = {
        name: _matching(stored, name, examples[name], created=False)
        for name, stored in existing.items()
        if stored is not None
    }
    for name, split in planned.items():
        if name not in results:
            description = (
                f"Synthetic investigation scenarios, {split} split, dataset version "
                f"{ground_truth.version}. Ground truth: data/synthetic/ground_truth/."
            )
            results[name] = _create(store, name, examples[name], description)
    for result in results.values():
        logger.info(
            "Phoenix dataset %s: name=%s dataset_id=%s version_id=%s examples=%d",
            "created" if result.created else "unchanged",
            result.name,
            result.dataset_id,
            result.version_id,
            len(examples[result.name]),
        )
    return [results[name] for name in planned]
