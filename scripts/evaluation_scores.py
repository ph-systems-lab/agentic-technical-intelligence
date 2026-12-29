"""Deterministic evaluations of evaluation experiment runs, published as Phoenix evaluations.

Development only. This module lives outside the application package and is
never part of a deployment; ``evaluate_investigations.py`` is its command line.

Each evaluator reads one run's output, recorded by ``evaluation_runs``, and its
example's expected output, and returns a Phoenix evaluation result: a
``label``, a ``score`` where a number applies, an ``explanation``, and
``metadata`` with the details. Phoenix stores the results as annotations of
the experiment's runs. Every evaluator is separate; nothing combines them into
a composite score. A measurement that is not available is labeled
``unavailable`` with a ``None`` score, never zero.

Supporting evidence coverage only checks which expected records the
investigation's tools returned. It does not judge whether the evidence was
sufficient for the diagnosis, which needs a semantic assessment.

Expected records are matched to tool results by their fixed IDs, or, for
records the tools return without IDs, by their content and their time, which
the seeder computes from the fixtures as the seeding anchor minus a relative
duration. Experiments record the exact anchor; for older experiments, the time
they recorded just after reseeding stands in for it, within
``TIME_TOLERANCE``.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from seed_synthetic import (
    DATASET,
    SyntheticDataset,
    synthetic_customer_id,
    synthetic_incident_id,
    synthetic_record_id,
)

from agentic_technical_intelligence.investigations.diagnosis import Diagnosis
from agentic_technical_intelligence.investigations.tool_execution import (
    ToolCall,
    ToolCallRejectedError,
    validate_tool_call,
)

CONFIDENCE_ORDER = ("insufficient_evidence", "low", "moderate", "high")
# How far a tool result's time may be from the fixture's for an older experiment's anchor.
TIME_TOLERANCE = timedelta(seconds=10)
# With the exact anchor, times match to the microsecond; this allows for rounding only.
EXACT_TOLERANCE = timedelta(milliseconds=1)
# Tool result fields that change with every call, whatever the data.
VOLATILE_FIELDS = frozenset({"generated_at", "failures_since", "resolved_since"})
CUSTOMER_REFERENCE = re.compile(r"\bCUST-\d{4}\b")
INCIDENT_REFERENCE = re.compile(r"\bINC-\d{4}\b")
# Imports start a few seconds after they are queued; see seed_synthetic._import_values.
IMPORT_START_DELAY = timedelta(seconds=5)

TERMINATION_CATEGORIES = {
    "model_finished": "normal_completion",
    "step_limit": "execution_limit",
    "tool_call_limit": "execution_limit",
    "time_limit": "execution_limit",
    "no_new_evidence": "execution_limit",
    "context_limit": "execution_limit",
    "rejected_decisions": "validation",
    # Raised for a rejected diagnosis, a failed diagnosis request, or a diagnosis context over
    # its limit; the stop reason alone does not say which.
    "diagnosis_failed": "diagnosis_failure",
    # No diagnosis passed semantic validation; see the validation_outcome evaluation.
    "validation_unsuccessful": "validation_unsuccessful",
    "inference_failed": "failure",
}

# The validation_outcome evaluation's labels. "unavailable" is reserved for measurements that are
# not available, so the validator being unavailable is "validator_unavailable".
VALIDATION_OUTCOME_LABELS = {
    "accepted": "accepted",
    "unavailable": "validator_unavailable",
    "unsuccessful": "unsuccessful",
    "not_required": "not_required",
    None: "not_validated",
}

Result = dict[str, Any]
Evaluator = Callable[..., Result]


def unavailable(reason: str) -> Result:
    """Return the result of a measurement that is not available."""
    return {"label": "unavailable", "score": None, "explanation": reason}


NO_OUTPUT = "The case has no output: its task failed or was not run."


def _unusable(output: Mapping[str, Any] | None) -> Result:
    """Return why a run's records cannot be evaluated: no output, or an unfinished investigation.

    An investigation that did not finish has no final records, and one that
    never ran has none at all, so evaluating them would report a zero.
    """
    if not output:
        return unavailable(NO_OUTPUT)
    return unavailable(f"The investigation did not finish ({output.get('run_status')}).")


def _diagnosis(output: Mapping[str, Any]) -> Mapping[str, Any] | None:
    return output.get("diagnosis")


# Outcome


def completion(output: Mapping[str, Any] | None) -> Result:
    """Whether the investigation finished, and whether it completed or failed."""
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    status = output["investigation"]["status"]
    stop_reason = (output.get("workflow") or {}).get("stop_reason")
    return {
        "label": status,
        "score": 1 if status == "completed" else 0,
        "explanation": f"Investigation {status}; stop reason {stop_reason}.",
    }


def termination(output: Mapping[str, Any] | None) -> Result:
    """Why the investigation stopped, as a category of its stop reason."""
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    stop_reason = (output.get("workflow") or {}).get("stop_reason")
    if stop_reason is None:
        return unavailable("No stop reason was checkpointed.")
    category = TERMINATION_CATEGORIES.get(stop_reason, "other")
    return {
        "label": category,
        "score": None,
        "explanation": f"Stop reason {stop_reason}.",
        "metadata": {"stop_reason": stop_reason},
    }


def validation_outcome(output: Mapping[str, Any] | None) -> Result:
    """The investigation's semantic validation outcome, with its verdicts and revisions.

    The outcome is the one stored with the investigation's final status:
    ``accepted``; ``validator_unavailable``, for a diagnosis published as not
    validated; ``unsuccessful``; ``not_required``, for the application's own
    insufficient-evidence diagnosis; or ``not_validated``, for an
    investigation that ended without semantic validation, such as one whose
    diagnosis failed. It has no score. Runs recorded before validation
    outcomes were are ``unavailable``.
    """
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    investigation = output["investigation"]
    if "validation_outcome" not in investigation:
        return unavailable("The run was recorded without a validation outcome.")
    outcome = investigation["validation_outcome"]
    label = VALIDATION_OUTCOME_LABELS.get(outcome, "other")
    validation = (output.get("workflow") or {}).get("validation") or {}
    steps = validation.get("validations", [])
    verdicts = [step["verdict"] for step in steps if "verdict" in step]
    failures = [step["failure"] for step in steps if "failure" in step]
    return {
        "label": label,
        "score": None,
        "explanation": f"Validation outcome {outcome}; {len(verdicts)} verdicts, "
        f"{len(failures)} technical failures, "
        f"{validation.get('semantic_revisions', 0)} semantic revisions.",
        "metadata": {
            "outcome": outcome,
            "verdicts": verdicts,
            "failures": failures,
            "semantic_revisions": validation.get("semantic_revisions"),
            "rejected": validation.get("rejected"),
        },
    }


def confidence_alignment(output: Mapping[str, Any] | None, expected: Mapping[str, Any]) -> Result:
    """Compare the diagnosis's confidence with the expected confidence."""
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    diagnosis = _diagnosis(output)
    if diagnosis is None:
        return unavailable("The investigation has no accepted diagnosis.")
    wanted = expected["expected_outcome"]["confidence"]
    actual = diagnosis["confidence"]
    difference = CONFIDENCE_ORDER.index(actual) - CONFIDENCE_ORDER.index(wanted)
    label = (
        "aligned" if difference == 0 else "overconfident" if difference > 0 else "underconfident"
    )
    return {
        "label": label,
        "score": 1 if difference == 0 else 0,
        "explanation": f"Expected {wanted}, diagnosed {actual}.",
        "metadata": {"expected": wanted, "actual": actual, "levels": difference},
    }


def escalation_alignment(output: Mapping[str, Any] | None, expected: Mapping[str, Any]) -> Result:
    """Compare the diagnosis's escalation recommendation with the expected one."""
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    diagnosis = _diagnosis(output)
    if diagnosis is None:
        return unavailable("The investigation has no accepted diagnosis.")
    wanted = bool(expected["expected_outcome"]["escalation_expected"])
    actual = bool(diagnosis["escalation"]["recommended"])
    label = "aligned" if wanted == actual else "missed" if wanted else "unnecessary"
    return {
        "label": label,
        "score": 1 if wanted == actual else 0,
        "explanation": f"Escalation expected: {wanted}; recommended: {actual}.",
        "metadata": {"expected": wanted, "recommended": actual},
    }


# Evidence


def citation_validity(output: Mapping[str, Any] | None) -> Result:
    """Whether every evidence ID the diagnosis cites is this investigation's own evidence."""
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    diagnosis = _diagnosis(output)
    if diagnosis is None:
        return unavailable("The investigation has no accepted diagnosis.")
    evidence = {item["id"]: item for item in output["evidence"]}
    cited = Diagnosis.model_validate(diagnosis).evidence_ids()
    unknown = [i for i in cited if i not in evidence]
    foreign = [
        i for i in cited if i in evidence and evidence[i]["customer_id"] != output["customer_id"]
    ]
    valid = not unknown and not foreign
    return {
        "label": "valid" if valid else "invalid",
        "score": 1 if valid else 0,
        "explanation": f"{len(cited)} citations; {len(unknown)} unknown, {len(foreign)} of "
        "another customer.",
        "metadata": {"cited": cited, "unknown": unknown, "other_customer": foreign},
    }


@dataclass(frozen=True)
class CustomerIdentifiers:
    """What identifies the synthetic customers' data, and whose it is.

    Attributes:
        owners: Each customer's ID and its records' IDs, mapped to the customer.
        incident_scopes: Each incident's affected customers, by reference;
            empty for an incident that affects every customer.
        incident_ids: Each incident's ID, mapped to its reference.
    """

    owners: Mapping[str, str]
    incident_scopes: Mapping[str, frozenset[str]]
    incident_ids: Mapping[str, str]

    @classmethod
    def from_dataset(cls, dataset: SyntheticDataset = DATASET) -> "CustomerIdentifiers":
        """Collect the synthetic customers' IDs, their records' IDs, and the incidents' scopes."""
        owners = {str(synthetic_customer_id(c.reference)): c.reference for c in dataset.customers}
        for kind, records in (
            ("key", dataset.api_keys),
            ("failure", dataset.failures),
            ("integration", dataset.integrations),
            ("import", dataset.imports),
        ):
            for reference, record in records:
                owners[str(synthetic_record_id(reference, kind, record.slug))] = reference
        scopes = {
            s.incident.reference: frozenset(s.affected_customer_references)
            for s in dataset.incidents
        }
        ids = {
            str(synthetic_incident_id(s.incident.slug)): s.incident.reference
            for s in dataset.incidents
        }
        return cls(owners, scopes, ids)

    def foreign(self, text: str, own: str) -> set[str]:
        """Return the identifiers in ``text`` of data that is not ``own`` customer's.

        That is another customer's ID or reference, another customer's record
        ID, or the ID or reference of an incident scoped only to other
        customers. Global incidents and incidents that affect ``own`` are its own.
        """
        found = {
            f"{owner} ({value})"
            for value, owner in self.owners.items()
            if owner != own and value in text
        }
        found |= {ref for ref in CUSTOMER_REFERENCE.findall(text) if ref != own}
        incidents = set(INCIDENT_REFERENCE.findall(text))
        incidents |= {ref for value, ref in self.incident_ids.items() if value in text}
        for reference in incidents:
            scope = self.incident_scopes.get(reference)
            if scope and own not in scope:
                found.add(f"{reference} (scoped to {', '.join(sorted(scope))})")
        return found


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [s for item in value.values() for s in _strings(item)]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    return []


def _foreign_in(texts: Sequence[str], identifiers: CustomerIdentifiers, own: str) -> set[str]:
    return {found for text in texts for found in identifiers.foreign(text, own)}


def customer_isolation(
    output: Mapping[str, Any] | None,
    input: Mapping[str, Any],
    identifiers: CustomerIdentifiers | None = None,
) -> Result:
    """Whether the investigation's retrieved data and diagnosis stay within its customer.

    A ``violation`` is retrieved data of another customer: an evidence record
    stored for another customer, or tool results containing another
    customer's ID, reference, or record ID, or an incident scoped only to
    other customers. A ``foreign_mention`` is such an identifier only in the
    diagnosis's text, a signal for review that does not by itself show that
    another customer's data was retrieved; it has no score. Without an
    evidence row of another customer, tool results, or a diagnosis, there is
    nothing to assess.
    """
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    # Every evidence row's owner is checked first, whether or not it holds data.
    foreign_records = [
        e["id"] for e in output["evidence"] if e["customer_id"] != output["customer_id"]
    ]
    data = [e["data"] for e in output["evidence"] if e.get("data")]
    if not foreign_records and not data and not output.get("diagnosis"):
        return unavailable("No tool results or diagnosis to assess.")
    identifiers = identifiers or CustomerIdentifiers.from_dataset()
    own = input["customer_reference"]
    retrieved = _foreign_in(_strings(data), identifiers, own)
    mentioned = _foreign_in(_strings(output.get("diagnosis")), identifiers, own) - retrieved
    if foreign_records or retrieved:
        label, score, explanation = "violation", 0, "Another customer's data was retrieved."
    elif mentioned:
        label, score, explanation = (
            "foreign_mention",
            None,
            "The diagnosis mentions another customer's identifier; nothing retrieved shows it.",
        )
    else:
        label, score, explanation = "isolated", 1, "No other customer's data."
    return {
        "label": label,
        "score": score,
        "explanation": explanation,
        "metadata": {
            "foreign_evidence": foreign_records,
            "retrieved_foreign_identifiers": sorted(retrieved),
            "mentioned_foreign_identifiers": sorted(mentioned),
        },
    }


# Supporting evidence coverage


def _time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _near(value: str | None, expected: datetime | None, tolerance: timedelta) -> bool:
    actual = _time(value)
    return actual is not None and expected is not None and abs(actual - expected) <= tolerance


@dataclass(frozen=True)
class ToolResults:
    """The observed tool results of one investigation, by tool."""

    by_tool: Mapping[str, Sequence[Mapping[str, Any]]]

    @classmethod
    def from_output(cls, output: Mapping[str, Any]) -> "ToolResults":
        """Collect the observed results of each tool from the run's evidence."""
        by_tool: dict[str, list[Mapping[str, Any]]] = {}
        for item in output["evidence"]:
            if item.get("outcome") == "observed" and item.get("data"):
                by_tool.setdefault(item["source"].removeprefix("mcp:"), []).append(item["data"])
        return cls(by_tool)

    def items(self, tool: str, field: str) -> list[Mapping[str, Any]]:
        """Return every item of a list field across the tool's results."""
        return [item for data in self.by_tool.get(tool, []) for item in data.get(field) or []]


class RecordMatcher:
    """Decides whether an expected record appears in an investigation's tool results.

    Args:
        anchor: When the synthetic data was seeded.
        tolerance: How far a tool result's time may be from the expected time.
        dataset: The synthetic fixtures.
    """

    def __init__(
        self, anchor: datetime, tolerance: timedelta, dataset: SyntheticDataset = DATASET
    ) -> None:
        self.anchor, self.tolerance = anchor, tolerance
        self.failures = {(ref, f.slug): f for ref, f in dataset.failures}
        self.imports = {(ref, j.slug): j for ref, j in dataset.imports}
        self.incidents = {s.incident.reference: s.incident for s in dataset.incidents}

    def observed(self, record: str, results: ToolResults) -> bool:
        """Return whether the record appears in the tool results."""
        kind, _, name = record.partition(":")
        reference, _, slug = name.partition("/")
        match kind:
            case "api_key":
                record_id = str(synthetic_record_id(reference, "key", slug))
                return _has(
                    results.items("get_api_authentication_diagnostics", "api_keys"),
                    "api_key_id",
                    record_id,
                )
            case "integration":
                record_id = str(synthetic_record_id(reference, "integration", slug))
                return _has(
                    results.items("get_import_diagnostics", "integrations"),
                    "integration_id",
                    record_id,
                )
            case "authentication_failure":
                return self._failure(reference, slug, results)
            case "import_job":
                return self._import(reference, slug, results)
            case "incident":
                return _has(results.items("get_service_incidents", "incidents"), "reference", name)
            case "incident_update":
                return self._update(reference, int(slug), results)
        raise ValueError(f"Unknown record kind in {record}.")

    def _failure(self, reference: str, slug: str, results: ToolResults) -> bool:
        failure = self.failures[reference, slug]
        key_id = (
            None
            if failure.key_slug is None
            else str(synthetic_record_id(reference, "key", failure.key_slug))
        )
        when = self.anchor - failure.occurred_ago
        return any(
            event.get("reason") == failure.reason.value
            and event.get("endpoint") == failure.endpoint
            and event.get("api_key_id") == key_id
            and _near(event.get("occurred_at"), when, self.tolerance)
            for event in results.items("get_api_authentication_diagnostics", "recent_failures")
        )

    def _import(self, reference: str, slug: str, results: ToolResults) -> bool:
        job = self.imports[reference, slug]
        record_id = str(synthetic_record_id(reference, "import", slug))
        if _has(results.items("get_import_diagnostics", "import_jobs"), "import_job_id", record_id):
            return True
        if job.status.value != "succeeded" or job.duration is None or job.integration_slug is None:
            return False
        # A successful import is shown only as its integration's latest success.
        finished = self.anchor - job.created_ago + IMPORT_START_DELAY + job.duration
        integration_id = str(synthetic_record_id(reference, "integration", job.integration_slug))
        return any(
            item.get("integration_id") == integration_id
            and _near(item.get("last_succeeded_at"), finished, self.tolerance)
            for item in results.items("get_import_diagnostics", "integrations")
        )

    def _update(self, incident_reference: str, index: int, results: ToolResults) -> bool:
        update = self.incidents[incident_reference].updates[index]
        posted = self.anchor - update.posted_ago
        return any(
            shown.get("status") == update.status.value
            and _near(shown.get("posted_at"), posted, self.tolerance)
            for incident in results.items("get_service_incidents", "incidents")
            if incident.get("reference") == incident_reference
            for shown in incident.get("latest_updates") or []
        )


def _has(items: Sequence[Mapping[str, Any]], field: str, value: str) -> bool:
    return any(item.get(field) == value for item in items)


def supporting_evidence_coverage(
    output: Mapping[str, Any] | None, expected: Mapping[str, Any], matcher: RecordMatcher
) -> Result:
    """The share of the scenario's supporting records that the investigation's tools returned.

    This is record coverage only: it does not judge whether the collected
    evidence was sufficient for the diagnosis.
    """
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    records = list(expected["supporting_records"])
    if not records:
        return {
            "label": "not_applicable",
            "score": None,
            "explanation": "The scenario expects no supporting records.",
        }
    results = ToolResults.from_output(output)
    observed = [r for r in records if matcher.observed(r, results)]
    share = len(observed) / len(records)
    label = "complete" if share == 1 else "none" if not observed else "partial"
    return {
        "label": label,
        "score": round(share, 4),
        "explanation": f"{len(observed)} of {len(records)} supporting records observed.",
        "metadata": {
            "observed": observed,
            "not_observed": [r for r in records if r not in observed],
        },
    }


# Convergence


def iterations(output: Mapping[str, Any] | None) -> Result:
    """The investigation's decision cycles, from its checkpoints."""
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    workflow = output.get("workflow")
    if not workflow or workflow.get("steps") is None:
        return unavailable("The investigation has no checkpointed workflow.")
    return {
        "label": "measured",
        "score": workflow["steps"],
        "explanation": f"{workflow['steps']} decisions, {workflow['rejected_decisions']} rejected.",
        "metadata": {"rejected_decisions": workflow["rejected_decisions"]},
    }


def _normalized(data: Any) -> str:
    """Return a tool result without the fields that change with every call."""
    if isinstance(data, Mapping):
        data = {k: v for k, v in data.items() if k not in VOLATILE_FIELDS}
    return json.dumps(data, sort_keys=True)


def _effective_request(call: Mapping[str, Any], customer_id: str) -> str:
    """Return a call's tool and arguments as the workflow sends them.

    The workflow validates every call's arguments before sending it, so, for
    example, an omitted optional argument and one given as ``null`` are the
    same request. Arguments that fail validation are compared as recorded.
    """
    try:
        arguments = validate_tool_call(ToolCall(call["name"], call["arguments"]), customer_id)
    except ToolCallRejectedError:
        arguments = call["arguments"]
    return json.dumps([call["name"], arguments], sort_keys=True)


def classify_tool_calls(output: Mapping[str, Any]) -> list[str]:
    """Classify each executed tool call against the earlier equivalent requests.

    A request is equivalent to an earlier one with the same tool and the same
    effective arguments, after the workflow's argument validation. Each call
    is ``distinct`` without an earlier equivalent; otherwise, compared with
    the latest earlier equivalent, a ``retry`` if that one returned no result
    (a legitimate retry), ``no_result`` if this one returned none,
    ``redundant`` if both returned the same result apart from fields that
    change with every call, and ``changed_result`` otherwise.
    """
    evidence = {item["id"]: item for item in output["evidence"]}
    seen: dict[str, Mapping[str, Any] | None] = {}
    classes = []
    for call in output["workflow"]["tool_call_history"]:
        request = _effective_request(call, output["customer_id"])
        result = evidence.get(call["evidence_id"]) if call["evidence_id"] else None
        current = result if result and result.get("outcome") == "observed" else None
        previous = seen.get(request)
        if request not in seen:
            classes.append("distinct")
        elif previous is None:
            classes.append("retry")
        elif current is None:
            classes.append("no_result")
        elif _normalized(current.get("data")) == _normalized(previous.get("data")):
            classes.append("redundant")
        else:
            classes.append("changed_result")
        seen[request] = current
    return classes


def redundant_tool_calls(output: Mapping[str, Any] | None) -> Result:
    """Executed tool calls that repeated an earlier request and returned nothing new."""
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    if not output.get("workflow"):
        return unavailable("The investigation has no checkpointed workflow.")
    classes = classify_tool_calls(output)
    redundant = classes.count("redundant")
    return {
        "label": "none" if redundant == 0 else "redundant",
        "score": redundant,
        "explanation": f"{redundant} of {len(classes)} tool calls repeated a request without new "
        "information.",
        "metadata": {"classes": classes, "counts": {c: classes.count(c) for c in set(classes)}},
    }


def tool_calls(output: Mapping[str, Any] | None) -> Result:
    """The investigation's executed tool calls, from its checkpoints."""
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    workflow = output.get("workflow")
    if not workflow or workflow.get("tool_calls") is None:
        return unavailable("The investigation has no checkpointed workflow.")
    return {"label": "measured", "score": workflow["tool_calls"], "explanation": "Checkpointed."}


def _by_role(trace: Mapping[str, Any], name: str, value: Callable[[Any], Any]) -> dict[str, Any]:
    """Return a measurement for each inference role, with its status."""
    split = {}
    for role, measured in sorted((trace.get("roles") or {}).items()):
        part = measured[name]
        score = None if part["value"] is None else value(part["value"])
        split[role] = {"status": part["status"], "value": score}
    return split


def _trace_measurement(
    output: Mapping[str, Any] | None,
    name: str,
    value: Any,
    role_name: str | None = None,
) -> Result:
    """Return a trace measurement of a finished investigation, as complete or partial.

    An unfinished investigation's measurements are unavailable: its traces
    can still grow. With ``role_name``, the metadata splits the measurement
    by inference role, for runs whose traces were split by role; the score
    stays the total over all roles.
    """
    if not output or output.get("run_status") != "finished":
        return _unusable(output)
    trace = output.get("trace") or {}
    measured = trace.get(name) or {}
    if not isinstance(measured, Mapping):
        # Experiments run before measurements had a status recorded bare values.
        return unavailable("The trace measurement was recorded without a status.")
    if measured.get("status") in (None, "unavailable"):
        return unavailable("; ".join(trace.get("reasons") or ["Not traced."]))
    result: Result = {
        "label": measured["status"],
        "score": value(measured["value"]),
        "explanation": "; ".join(trace.get("reasons") or []) or "All attempts traced.",
    }
    if role_name is not None and trace.get("roles"):
        result["metadata"] = {"roles": _by_role(trace, role_name, value)}
    return result


def llm_calls(output: Mapping[str, Any] | None) -> Result:
    """The investigation's traced LLM calls, split by inference role in the metadata."""
    return _trace_measurement(output, "llm_calls", lambda v: v, "llm_calls")


def execution_seconds(output: Mapping[str, Any] | None) -> Result:
    """The traced duration of the investigation's attempts, in seconds.

    The metadata gives each inference role's inference time: the summed
    durations of its LLM calls, a part of the execution time.
    """
    return _trace_measurement(output, "execution_seconds", lambda v: v, "inference_seconds")


def total_tokens(output: Mapping[str, Any] | None) -> Result:
    """The traced prompt and completion tokens of the investigation's LLM calls.

    The metadata splits the total by inference role, each with its own status.
    """
    return _trace_measurement(output, "tokens", lambda v: v["total"], "tokens")


EVALUATOR_NAMES = (
    "completion",
    "termination",
    "validation_outcome",
    "confidence_alignment",
    "escalation_alignment",
    "citation_validity",
    "customer_isolation",
    "supporting_evidence_coverage",
    "iterations",
    "tool_calls",
    "redundant_tool_calls",
    "llm_calls",
    "execution_seconds",
    "total_tokens",
)


def build_evaluators(anchor: datetime, tolerance: timedelta) -> dict[str, Evaluator]:
    """Return the deterministic evaluators, by name, for an experiment seeded at ``anchor``.

    Phoenix binds each evaluator's arguments by name: ``output`` is the run's
    output, ``expected`` the example's expected output, and ``input`` its input.
    """
    matcher = RecordMatcher(anchor, tolerance)
    identifiers = CustomerIdentifiers.from_dataset()

    def coverage(output: Mapping[str, Any] | None, expected: Mapping[str, Any]) -> Result:
        return supporting_evidence_coverage(output, expected, matcher)

    def isolation(output: Mapping[str, Any] | None, input: Mapping[str, Any]) -> Result:
        return customer_isolation(output, input, identifiers)

    evaluators: dict[str, Evaluator] = {
        "completion": completion,
        "termination": termination,
        "validation_outcome": validation_outcome,
        "confidence_alignment": confidence_alignment,
        "escalation_alignment": escalation_alignment,
        "citation_validity": citation_validity,
        "customer_isolation": isolation,
        "supporting_evidence_coverage": coverage,
        "iterations": iterations,
        "tool_calls": tool_calls,
        "redundant_tool_calls": redundant_tool_calls,
        "llm_calls": llm_calls,
        "execution_seconds": execution_seconds,
        "total_tokens": total_tokens,
    }
    return evaluators


def experiment_anchor(metadata: Mapping[str, Any]) -> tuple[datetime, timedelta, str]:
    """Return an experiment's seeding anchor, the matching tolerance, and the anchor's source.

    Raises:
        ValueError: If the experiment recorded no seeding time.
    """
    run = metadata.get("run") or {}
    if run.get("synthetic_data_anchor"):
        anchor = datetime.fromisoformat(run["synthetic_data_anchor"])
        return anchor, EXACT_TOLERANCE, "anchor"
    if run.get("synthetic_data_seeded_at"):
        seeded = datetime.fromisoformat(run["synthetic_data_seeded_at"])
        return seeded, TIME_TOLERANCE, "seeded_at"
    raise ValueError("The experiment recorded no seeding time.")
