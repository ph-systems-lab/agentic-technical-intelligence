import copy
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from evaluation_datasets import dataset_examples, load_ground_truth
from evaluation_scores import (
    EVALUATOR_NAMES,
    EXACT_TOLERANCE,
    TIME_TOLERANCE,
    RecordMatcher,
    ToolResults,
    build_evaluators,
    citation_validity,
    classify_tool_calls,
    completion,
    confidence_alignment,
    customer_isolation,
    escalation_alignment,
    execution_seconds,
    experiment_anchor,
    iterations,
    llm_calls,
    redundant_tool_calls,
    supporting_evidence_coverage,
    termination,
    tool_calls,
    total_tokens,
    validation_outcome,
)
from seed_synthetic import (
    DATASET,
    synthetic_customer_id,
    synthetic_incident_id,
    synthetic_record_id,
)

ANCHOR = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)
CUSTOMER = "CUST-2001"
CUSTOMER_ID = str(synthetic_customer_id(CUSTOMER))
EXPECTED = {
    e["input"]["scenario_id"]: e["output"]
    for split in ("development", "held_out")
    for e in dataset_examples(load_ground_truth(), split)
}


def _diagnosis(confidence: str = "moderate", escalate: bool = False, cited: Any = ("e1",)) -> dict:
    return {
        "confidence": confidence,
        "root_cause": {"statement": "The key is revoked.", "evidence_ids": list(cited)},
        "verified_facts": [],
        "hypotheses": [],
        "limitations": [],
        "next_steps": [],
        "escalation": {
            "recommended": escalate,
            "reason": "Needs the customer." if escalate else None,
        },
    }


def _evidence(evidence_id: str, source: str, data: Any, outcome: str | None = "observed") -> dict:
    return {
        "id": evidence_id,
        "customer_id": CUSTOMER_ID,
        "source": source,
        "outcome": outcome,
        "summary": "s",
        "observed_at": None,
        "data": data,
    }


def _output(**changes: Any) -> dict[str, Any]:
    output = {
        "scenario_id": "SYN-AUTH-001",
        "run_status": "finished",
        "investigation_id": "i",
        "customer_id": CUSTOMER_ID,
        "investigation": {"status": "completed"},
        "diagnosis": _diagnosis(),
        "evidence": [
            _evidence("e0", "investigation", None, outcome=None),
            _evidence("e1", "mcp:get_api_authentication_diagnostics", {"api_keys": []}),
        ],
        "workflow": {
            "stop_reason": "model_finished",
            "steps": 2,
            "tool_calls": 1,
            "rejected_decisions": 0,
            "tool_call_history": [],
        },
        "trace": {
            "status": "complete",
            "reasons": [],
            "llm_calls": {"status": "complete", "value": 4},
            "tokens": {"status": "partial", "value": {"total": 900}},
        },
    }
    output.update(changes)
    return output


# Outcome


def test_completion_distinguishes_completed_failed_and_unfinished() -> None:
    assert completion(_output())["label"] == "completed"
    failed = completion(_output(investigation={"status": "failed"}))
    assert (failed["label"], failed["score"]) == ("failed", 0)
    unfinished = completion(_output(run_status="timed_out"))
    assert (unfinished["label"], unfinished["score"]) == ("unavailable", None)


@pytest.mark.parametrize(
    ("stop_reason", "category"),
    [
        ("model_finished", "normal_completion"),
        ("tool_call_limit", "execution_limit"),
        ("time_limit", "execution_limit"),
        ("no_new_evidence", "execution_limit"),
        ("rejected_decisions", "validation"),
        # Rejected, failed, or over the context limit: the stop reason does not say which.
        ("diagnosis_failed", "diagnosis_failure"),
        ("validation_unsuccessful", "validation_unsuccessful"),
        ("inference_failed", "failure"),
    ],
)
def test_termination_categorizes_the_stop_reason(stop_reason: str, category: str) -> None:
    workflow = {**_output()["workflow"], "stop_reason": stop_reason}

    result = termination(_output(workflow=workflow))

    assert result["label"] == category
    assert result["metadata"] == {"stop_reason": stop_reason}


@pytest.mark.parametrize(
    ("actual", "label", "levels"),
    [
        ("moderate", "aligned", 0),
        ("high", "overconfident", 1),
        ("low", "underconfident", -1),
        ("insufficient_evidence", "underconfident", -2),
    ],
)
def test_confidence_alignment(actual: str, label: str, levels: int) -> None:
    result = confidence_alignment(_output(diagnosis=_diagnosis(actual)), EXPECTED["SYN-AUTH-001"])

    assert result["label"] == label
    assert result["metadata"]["levels"] == levels
    assert result["score"] == (1 if label == "aligned" else 0)


def test_low_expected_confidence_flags_a_moderate_diagnosis_as_overconfident() -> None:
    result = confidence_alignment(_output(), EXPECTED["SYN-AUTH-004"])

    assert result["label"] == "overconfident"


@pytest.mark.parametrize(
    ("scenario", "escalate", "label"),
    [
        ("SYN-AUTH-001", False, "aligned"),
        ("SYN-AUTH-001", True, "unnecessary"),
        ("SYN-AUTH-004", False, "missed"),
        ("SYN-AUTH-004", True, "aligned"),
    ],
)
def test_escalation_alignment(scenario: str, escalate: bool, label: str) -> None:
    output = _output(diagnosis=_diagnosis(escalate=escalate))

    assert escalation_alignment(output, EXPECTED[scenario])["label"] == label


def test_judgments_of_the_diagnosis_are_unavailable_without_one() -> None:
    output = _output(diagnosis=None, investigation={"status": "failed"})

    for result in (
        confidence_alignment(output, EXPECTED["SYN-AUTH-001"]),
        escalation_alignment(output, EXPECTED["SYN-AUTH-001"]),
        citation_validity(output),
    ):
        assert (result["label"], result["score"]) == ("unavailable", None)


# Evidence


def test_citations_must_be_the_investigations_own_evidence() -> None:
    assert citation_validity(_output())["label"] == "valid"
    unknown = citation_validity(_output(diagnosis=_diagnosis(cited=["e1", "e9"])))
    assert (unknown["label"], unknown["metadata"]["unknown"]) == ("invalid", ["e9"])
    foreign = _output()
    foreign["evidence"][1]["customer_id"] = str(synthetic_customer_id("CUST-2006"))
    assert citation_validity(foreign)["metadata"]["other_customer"] == ["e1"]


def test_customer_isolation_holds_for_the_customers_own_records() -> None:
    own_key = str(synthetic_record_id(CUSTOMER, "key", "ns-export-prod"))
    output = _output()
    output["evidence"][1]["data"] = {
        "customer_id": CUSTOMER_ID,
        "api_keys": [{"api_key_id": own_key}],
    }

    result = customer_isolation(output, {"customer_reference": CUSTOMER})

    assert (result["label"], result["score"]) == ("isolated", 1)


@pytest.mark.parametrize(
    "leak",
    [
        "evidence_customer",
        "other_customer_id",
        "other_record_id",
        "foreign_scoped_incident_reference",
        "foreign_scoped_incident_id",
    ],
)
def test_customer_isolation_detects_another_customers_data(leak: str) -> None:
    output = _output()
    if leak == "evidence_customer":
        output["evidence"][1]["customer_id"] = str(synthetic_customer_id("CUST-2006"))
    elif leak == "other_customer_id":
        output["evidence"][1]["data"] = {"customer_id": str(synthetic_customer_id("CUST-2006"))}
    elif leak == "other_record_id":
        other = str(synthetic_record_id("CUST-2006", "key", "hl-export"))
        output["evidence"][1]["data"] = {"api_keys": [{"api_key_id": other}]}
    elif leak == "foreign_scoped_incident_reference":
        # Regression case: an evidence row stored for the customer, holding INC-9301,
        # which is scoped only to CUST-2006.
        output["evidence"][1]["data"] = {"incidents": [{"reference": "INC-9301"}]}
    else:
        incident_id = str(synthetic_incident_id(INCIDENTS["INC-9301"].slug))
        output["evidence"][1]["data"] = {"incidents": [{"incident_id": incident_id}]}

    result = customer_isolation(output, {"customer_reference": CUSTOMER})

    assert (result["label"], result["score"]) == ("violation", 0)
    assert (
        result["metadata"]["retrieved_foreign_identifiers"]
        or result["metadata"]["foreign_evidence"]
    )


@pytest.mark.parametrize("incident", ["INC-9202", "INC-9205"])
def test_global_and_applicable_scoped_incidents_are_the_customers_own(incident: str) -> None:
    # INC-9202 affects every customer; INC-9205 is scoped to CUST-2001 and CUST-2004.
    output = _output()
    incident_id = str(synthetic_incident_id(INCIDENTS[incident].slug))
    output["evidence"][1]["data"] = {
        "incidents": [{"reference": incident, "incident_id": incident_id}]
    }

    result = customer_isolation(output, {"customer_reference": CUSTOMER})

    assert (result["label"], result["score"]) == ("isolated", 1)


def test_a_foreign_identifier_only_in_the_diagnosis_is_a_mention_not_a_violation() -> None:
    output = _output()
    output["diagnosis"]["root_cause"]["statement"] = "Same cause as CUST-2006 and INC-9301."

    result = customer_isolation(output, {"customer_reference": CUSTOMER})

    assert (result["label"], result["score"]) == ("foreign_mention", None)
    assert result["metadata"]["retrieved_foreign_identifiers"] == []
    assert result["metadata"]["mentioned_foreign_identifiers"] == [
        "CUST-2006",
        "INC-9301 (scoped to CUST-2006)",
    ]


def test_isolation_is_unavailable_without_tool_results_or_a_diagnosis() -> None:
    # Regression case: a terminal failure with no tool evidence and no diagnosis.
    output = _output(
        investigation={"status": "failed"},
        diagnosis=None,
        evidence=[_evidence("e0", "investigation", None, outcome=None)],
    )

    result = customer_isolation(output, {"customer_reference": CUSTOMER})

    assert (result["label"], result["score"]) == ("unavailable", None)


# Supporting evidence coverage


FAILURES = {(ref, f.slug): f for ref, f in DATASET.failures}
IMPORTS = {(ref, j.slug): j for ref, j in DATASET.imports}
INCIDENTS = {s.incident.reference: s.incident for s in DATASET.incidents}


def _z(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _failure_event(reference: str, slug: str, shift: timedelta = timedelta(0)) -> dict:
    failure = FAILURES[reference, slug]
    key = failure.key_slug
    return {
        "reason": failure.reason.value,
        "endpoint": failure.endpoint,
        "api_key_id": None if key is None else str(synthetic_record_id(reference, "key", key)),
        "occurred_at": _z(ANCHOR - failure.occurred_ago + shift),
    }


def _matcher(tolerance: timedelta = EXACT_TOLERANCE) -> RecordMatcher:
    return RecordMatcher(ANCHOR, tolerance)


def _results(tool: str, data: dict) -> ToolResults:
    return ToolResults({tool: [data]})


AUTH = "get_api_authentication_diagnostics"
IMPORT = "get_import_diagnostics"
INCIDENT = "get_service_incidents"


def test_records_with_ids_are_matched_by_id() -> None:
    key_id = str(synthetic_record_id(CUSTOMER, "key", "ns-export-prod"))
    results = _results(AUTH, {"api_keys": [{"api_key_id": key_id}]})

    assert _matcher().observed("api_key:CUST-2001/ns-export-prod", results)
    assert not _matcher().observed("api_key:CUST-2001/ns-reporting", results)
    incidents = _results(INCIDENT, {"incidents": [{"reference": "INC-9201"}]})
    assert _matcher().observed("incident:INC-9201", incidents)


def test_authentication_failures_are_matched_by_content_and_time() -> None:
    record = "authentication_failure:CUST-2001/ns-export-401-2"
    exact = _results(AUTH, {"recent_failures": [_failure_event(CUSTOMER, "ns-export-401-2")]})
    late = _results(
        AUTH,
        {"recent_failures": [_failure_event(CUSTOMER, "ns-export-401-2", timedelta(seconds=3))]},
    )
    other_reason = copy.deepcopy(exact)
    other_reason.by_tool[AUTH][0]["recent_failures"][0]["reason"] = "unknown_key"

    assert _matcher().observed(record, exact)
    assert not _matcher().observed(record, late)
    assert _matcher(TIME_TOLERANCE).observed(record, late)
    assert not _matcher().observed(record, other_reason)


def test_a_successful_import_is_matched_as_its_integrations_latest_success() -> None:
    reference, slug = next(
        (r, j.slug) for (r, _), j in IMPORTS.items() if j.status.value == "succeeded"
    )
    job = IMPORTS[reference, slug]
    assert job.integration_slug is not None and job.duration is not None
    finished = ANCHOR - job.created_ago + timedelta(seconds=5) + job.duration
    integration = str(synthetic_record_id(reference, "integration", job.integration_slug))
    results = _results(
        IMPORT,
        {"integrations": [{"integration_id": integration, "last_succeeded_at": _z(finished)}]},
    )

    assert _matcher().observed(f"import_job:{reference}/{slug}", results)


def test_a_failed_import_is_matched_by_id() -> None:
    reference, slug = next(
        (r, j.slug) for (r, _), j in IMPORTS.items() if j.status.value == "failed"
    )
    job_id = str(synthetic_record_id(reference, "import", slug))
    results = _results(IMPORT, {"import_jobs": [{"import_job_id": job_id}]})

    assert _matcher().observed(f"import_job:{reference}/{slug}", results)


def test_incident_updates_are_matched_within_their_incident() -> None:
    update = INCIDENTS["INC-9201"].updates[1]
    shown = {"status": update.status.value, "posted_at": _z(ANCHOR - update.posted_ago)}
    results = _results(
        INCIDENT, {"incidents": [{"reference": "INC-9201", "latest_updates": [shown]}]}
    )
    elsewhere = _results(
        INCIDENT, {"incidents": [{"reference": "INC-9202", "latest_updates": [shown]}]}
    )

    assert _matcher().observed("incident_update:INC-9201/1", results)
    assert not _matcher().observed("incident_update:INC-9201/1", elsewhere)


def _spaced(times: list[timedelta]) -> bool:
    ordered = sorted(times)
    return all(b - a > 2 * TIME_TOLERANCE for a, b in zip(ordered, ordered[1:], strict=False))


def test_records_matched_by_time_are_far_enough_apart_to_be_unambiguous() -> None:
    groups: dict[Any, list[timedelta]] = defaultdict(list)
    for (reference, _), failure in FAILURES.items():
        groups["failure", reference, failure.reason, failure.endpoint, failure.key_slug].append(
            failure.occurred_ago
        )
    for (reference, _), job in IMPORTS.items():
        if job.status.value == "succeeded" and job.duration is not None:
            groups["success", reference, job.integration_slug].append(
                job.created_ago - job.duration
            )
    for reference, incident in INCIDENTS.items():
        for update in incident.updates:
            groups["update", reference, update.status].append(update.posted_ago)

    assert all(_spaced(times) for times in groups.values())


def test_coverage_counts_the_observed_supporting_records() -> None:
    key_id = str(synthetic_record_id(CUSTOMER, "key", "ns-export-prod"))
    auth = {
        "api_keys": [{"api_key_id": key_id}],
        "recent_failures": [_failure_event(CUSTOMER, "ns-export-401-2")],
    }
    output = _output()
    output["evidence"][1]["data"] = auth

    result = supporting_evidence_coverage(output, EXPECTED["SYN-AUTH-001"], _matcher())

    assert result["label"] == "partial"
    assert result["score"] == 0.4
    assert result["metadata"]["observed"] == [
        "api_key:CUST-2001/ns-export-prod",
        "authentication_failure:CUST-2001/ns-export-401-2",
    ]


def test_unavailable_tool_results_are_not_coverage() -> None:
    output = _output()
    output["evidence"][1]["outcome"] = "unavailable"

    result = supporting_evidence_coverage(output, EXPECTED["SYN-AUTH-001"], _matcher())

    assert (result["label"], result["score"]) == ("none", 0)


def test_coverage_does_not_apply_without_supporting_records() -> None:
    result = supporting_evidence_coverage(_output(), EXPECTED["SYN-INCIDENT-002"], _matcher())

    assert (result["label"], result["score"]) == ("not_applicable", None)


# Convergence


def _calls(*calls: tuple[str, dict, str | None, Any, str]) -> dict[str, Any]:
    """Build an output from (tool, arguments, evidence ID, data, outcome) calls."""
    history, evidence = [], []
    for name, arguments, evidence_id, data, outcome in calls:
        history.append({"name": name, "arguments": arguments, "evidence_id": evidence_id})
        if evidence_id is not None:
            evidence.append(_evidence(evidence_id, f"mcp:{name}", data, outcome))
    workflow = {**_output()["workflow"], "tool_call_history": history, "tool_calls": len(history)}
    return _output(workflow=workflow, evidence=evidence)


ARGS = {"customer_id": CUSTOMER_ID}
DATA = {"generated_at": "2026-11-26T10:00:00Z", "api_keys": [{"api_key_id": "k"}]}
LATER = {**DATA, "generated_at": "2026-11-26T10:05:00Z"}


def test_a_repeated_request_with_the_same_result_is_redundant() -> None:
    output = _calls((AUTH, ARGS, "e1", DATA, "observed"), (AUTH, ARGS, "e2", LATER, "observed"))

    assert classify_tool_calls(output) == ["distinct", "redundant"]
    result = redundant_tool_calls(output)
    assert (result["label"], result["score"]) == ("redundant", 1)


def test_requests_equal_after_argument_validation_are_equivalent() -> None:
    # Regression case: status omitted, then status null; both are the same effective request.
    data = {"generated_at": "2026-11-26T10:00:00Z", "incidents": [], "incident_count": 0}
    output = _calls(
        (INCIDENT, ARGS, "e1", data, "observed"),
        (INCIDENT, {**ARGS, "status": None}, "e2", data, "observed"),
    )

    assert classify_tool_calls(output) == ["distinct", "redundant"]


def test_retries_changed_results_and_other_requests_are_not_redundant() -> None:
    changed = {**LATER, "api_keys": [{"api_key_id": "k2"}]}
    output = _calls(
        (AUTH, ARGS, "e1", None, "unavailable"),
        (AUTH, ARGS, "e2", DATA, "observed"),  # A retry after a failure.
        (AUTH, ARGS, "e3", changed, "observed"),  # The data changed.
        (IMPORT, ARGS, "e4", DATA, "observed"),  # Another tool.
        (IMPORT, {**ARGS, "integration_id": "x"}, "e5", DATA, "observed"),  # Other arguments.
        (IMPORT, ARGS, None, None, ""),  # Ended by the deadline without a result.
    )

    assert classify_tool_calls(output) == [
        "distinct",
        "retry",
        "changed_result",
        "distinct",
        "distinct",
        "no_result",
    ]
    assert redundant_tool_calls(output)["score"] == 0


def _validated(outcome: str | None, status: str = "completed", **validation: Any) -> dict:
    record = {"outcome": outcome, "rejected": False, "semantic_revisions": 0, "validations": []}
    workflow = {**_output()["workflow"], "validation": {**record, **validation}}
    return _output(
        investigation={"status": status, "validation_outcome": outcome}, workflow=workflow
    )


@pytest.mark.parametrize(
    ("outcome", "status", "label"),
    [
        ("accepted", "completed", "accepted"),
        # Not the "unavailable" of a measurement that is not available.
        ("unavailable", "completed", "validator_unavailable"),
        ("unsuccessful", "failed", "unsuccessful"),
        ("not_required", "completed", "not_required"),
        (None, "failed", "not_validated"),
    ],
)
def test_the_validation_outcome_is_labeled_without_a_score(
    outcome: str | None, status: str, label: str
) -> None:
    result = validation_outcome(_validated(outcome, status))

    assert (result["label"], result["score"]) == (label, None)
    assert result["metadata"]["outcome"] == outcome


def test_the_validation_outcome_reports_the_verdicts_failures_and_revisions() -> None:
    output = _validated(
        "unsuccessful",
        "failed",
        rejected=True,
        semantic_revisions=1,
        validations=[
            {"verdict": "revise_assessment", "evidence_ids": ["e1"]},
            {"failure": "timeout", "reason": "the request timed out"},
        ],
    )

    result = validation_outcome(output)

    assert result["metadata"] == {
        "outcome": "unsuccessful",
        "verdicts": ["revise_assessment"],
        "failures": ["timeout"],
        "semantic_revisions": 1,
        "rejected": True,
    }
    assert result["explanation"] == (
        "Validation outcome unsuccessful; 1 verdicts, 1 technical failures, 1 semantic revisions."
    )


def test_a_run_recorded_before_validation_outcomes_is_unavailable() -> None:
    result = validation_outcome(_output())

    assert (result["label"], result["score"]) == ("unavailable", None)


def test_trace_measurements_are_split_by_role_in_the_metadata_and_keep_their_totals() -> None:
    def measured(status: str, value: Any) -> dict[str, Any]:
        return {"status": status, "value": value}

    roles = {
        "decision": {
            "llm_calls": measured("complete", 3),
            "tokens": measured("complete", {"total": 300}),
            "inference_seconds": measured("complete", 12.5),
        },
        "validation": {
            "llm_calls": measured("complete", 1),
            "tokens": measured("unavailable", None),
            "inference_seconds": measured("complete", 30.0),
        },
    }
    trace = {
        **_output()["trace"],
        "execution_seconds": measured("complete", 90.0),
        "roles": roles,
    }
    output = _output(trace=trace)

    assert llm_calls(output)["score"] == 4
    assert llm_calls(output)["metadata"] == {
        "roles": {"decision": measured("complete", 3), "validation": measured("complete", 1)}
    }
    tokens = total_tokens(output)
    assert tokens["score"] == 900
    assert tokens["metadata"] == {
        "roles": {
            "decision": measured("complete", 300),
            "validation": measured("unavailable", None),
        }
    }
    seconds = execution_seconds(output)
    assert seconds["score"] == 90.0
    assert seconds["metadata"] == {
        "roles": {"decision": measured("complete", 12.5), "validation": measured("complete", 30.0)}
    }


def test_convergence_measurements_come_from_checkpoints_and_traces() -> None:
    output = _output()

    assert iterations(output)["score"] == 2
    assert tool_calls(output)["score"] == 1
    assert llm_calls(output) | {"explanation": ""} == {
        "label": "complete",
        "score": 4,
        "explanation": "",
    }
    assert (total_tokens(output)["label"], total_tokens(output)["score"]) == ("partial", 900)


def test_missing_measurements_are_unavailable_not_zero() -> None:
    untraced = _output(trace={"status": "unavailable", "reasons": ["No attempt was traced."]})
    never_ran = _output(workflow=None)

    for result in (llm_calls(untraced), total_tokens(untraced)):
        assert (result["label"], result["score"]) == ("unavailable", None)
    for result in (iterations(never_ran), tool_calls(never_ran), redundant_tool_calls(never_ran)):
        assert (result["label"], result["score"]) == ("unavailable", None)


def test_every_evaluator_reports_a_missing_output_as_unavailable() -> None:
    evaluators = build_evaluators(ANCHOR, EXACT_TOLERANCE)
    arguments = {
        "output": None,
        "expected": EXPECTED["SYN-AUTH-001"],
        "input": {"customer_reference": CUSTOMER},
    }

    for evaluator in evaluators.values():
        names = evaluator.__code__.co_varnames[: evaluator.__code__.co_argcount]
        result = evaluator(**{name: arguments[name] for name in names})
        assert (result["label"], result["score"]) == ("unavailable", None)
    assert len(evaluators) == 14


def test_the_anchor_is_exact_when_recorded_and_tolerant_otherwise() -> None:
    exact = {"run": {"synthetic_data_anchor": "2026-11-26T12:00:00+00:00"}}
    older = {"run": {"synthetic_data_seeded_at": "2026-11-26T12:00:01+00:00"}}

    assert experiment_anchor(exact) == (ANCHOR, EXACT_TOLERANCE, "anchor")
    assert experiment_anchor(older)[1:] == (TIME_TOLERANCE, "seeded_at")
    with pytest.raises(ValueError, match="seeding time"):
        experiment_anchor({})


@pytest.mark.parametrize("run_status", ["not_claimed", "timed_out"])
def test_an_unfinished_investigation_is_unavailable_not_zero(run_status: str) -> None:
    # A never-run investigation has no evidence: coverage must not read as 0, isolation as 1.
    # Regression case: a timed-out one can have traced calls, which must not be scored either.
    traced = {"status": "partial", "value": 3}
    trace = {"status": "partial", "reasons": ["The investigation had not finished."]}
    trace |= {"llm_calls": traced, "execution_seconds": traced}
    trace |= {"tokens": {"status": "partial", "value": {"total": 500}}}
    output = _output(run_status=run_status, evidence=[], diagnosis=None, workflow=None, trace=trace)
    evaluators = build_evaluators(ANCHOR, EXACT_TOLERANCE)
    arguments = {
        "output": output,
        "expected": EXPECTED["SYN-AUTH-001"],
        "input": {"customer_reference": CUSTOMER},
    }

    for name, evaluator in evaluators.items():
        names = evaluator.__code__.co_varnames[: evaluator.__code__.co_argcount]
        result = evaluator(**{n: arguments[n] for n in names})
        assert (result["label"], result["score"]) == ("unavailable", None), name


def test_a_finished_investigation_keeps_its_partial_trace_measurements() -> None:
    trace = {
        "status": "partial",
        "reasons": ["Attempt 1 was not traced."],
        "llm_calls": {"status": "partial", "value": 3},
        "execution_seconds": {"status": "partial", "value": 12.5},
        "tokens": {"status": "partial", "value": {"total": 500}},
    }
    output = _output(trace=trace)

    assert (llm_calls(output)["label"], llm_calls(output)["score"]) == ("partial", 3)
    assert total_tokens(output)["score"] == 500


def test_the_evaluators_are_the_published_names_in_order() -> None:
    assert tuple(build_evaluators(ANCHOR, EXACT_TOLERANCE)) == EVALUATOR_NAMES


def test_trace_measurements_recorded_without_a_status_are_unavailable() -> None:
    # Experiments from before per-attempt traces recorded bare numbers.
    output = _output(trace={"available": True, "llm_calls": 4, "total_tokens": 900})

    for result in (llm_calls(output), total_tokens(output)):
        assert (result["label"], result["score"]) == ("unavailable", None)


def test_a_foreign_evidence_row_without_data_is_a_violation_even_without_a_diagnosis() -> None:
    # Regression: a finished case, no diagnosis, one evidence row of another customer, no data.
    foreign = _evidence("e1", "mcp:get_import_diagnostics", None, outcome="unavailable")
    foreign["customer_id"] = str(synthetic_customer_id("CUST-2006"))
    output = _output(
        investigation={"status": "failed"},
        diagnosis=None,
        evidence=[_evidence("e0", "investigation", None, outcome=None), foreign],
    )

    result = customer_isolation(output, {"customer_reference": CUSTOMER})

    assert (result["label"], result["score"]) == ("violation", 0)
    assert result["metadata"]["foreign_evidence"] == ["e1"]
