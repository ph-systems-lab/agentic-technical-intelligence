import copy
import hashlib
import json
import math
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import evaluation_runs
import httpx
import pytest
from evaluation_datasets import (
    DatasetMismatchError,
    dataset_examples,
    examples_sha256,
    load_ground_truth,
)
from evaluation_runs import (
    EVALUATION_ISSUER,
    MAX_TRACE_SPANS,
    CaseQueue,
    ConcurrentCases,
    EvaluationRefusedError,
    ExperimentHalt,
    ExperimentHaltedError,
    RunSettings,
    collect_trace_record,
    endpoint_origin,
    execution_metrics,
    experiment_metadata,
    model_check,
    publication_problems,
    run_case,
    trace_measurements,
    verified_content_hash,
    workflow_record,
)
from evaluation_runs import _peak_overlap as peak_overlap
from evaluation_runs import _record_execution as record_execution
from evaluation_runs import _summary as summary
from evaluation_scores import EVALUATOR_NAMES
from phoenix.client import Client

from agentic_technical_intelligence.inference.config import (
    GenerationParameters,
    InferenceSettings,
    ValidatorSettings,
)
from agentic_technical_intelligence.investigations import decisions, semantic_validation
from agentic_technical_intelligence.investigations.limits import InvestigationLimits
from agentic_technical_intelligence.investigations.workflow import WORKFLOW_VERSION

INVESTIGATION_ID = uuid.UUID("5eaa9866-6ad0-41f2-886a-ba28eb2f64bd")
MODEL = "RedHatAI/Qwen3-8B-quantized.w4a16"
VALIDATOR_MODEL = "amd/gemma-4-26B-A4B-it-w4a16-llmcompressor"


# Settings


@pytest.mark.parametrize("value", [0, -1, math.inf, math.nan])
@pytest.mark.parametrize(
    "name", ["case_timeout_seconds", "claim_timeout_seconds", "trace_wait_seconds"]
)
def test_timeouts_must_be_positive_and_finite(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        RunSettings(**cast(Any, {name: value}))


# Checkpoint accounting


def _snapshot(status: str, **values: Any) -> Any:
    defaults = {"evidence": [], "pending_call": None, "tool_calls": 0, "rejected_decisions": 0}
    return SimpleNamespace(values={**defaults, "status": status, **values})


CONTEXT = {"id": "e0", "source": "investigation"}
CALL = {"name": "get_import_diagnostics", "arguments": {"customer_id": "c"}}


def test_a_call_selected_but_not_executed_before_the_deadline_is_not_counted() -> None:
    snapshots = [
        _snapshot("context_verified", evidence=[CONTEXT]),
        _snapshot("tool_selected", evidence=[CONTEXT], pending_call=CALL, steps=1),
        # collect_evidence found the deadline passed and stopped without executing.
        _snapshot("stopping", evidence=[CONTEXT], stop_reason="time_limit", steps=1),
        _snapshot("completed", evidence=[CONTEXT], stop_reason="time_limit", steps=1),
    ]

    record = workflow_record(snapshots)

    assert record is not None
    assert record["tool_calls"] == 0
    assert record["tool_call_history"] == []


def test_executed_calls_pair_with_their_evidence_including_one_ended_by_the_deadline() -> None:
    found = {"id": "e1", "source": "mcp:get_import_diagnostics", "outcome": "observed"}
    snapshots = [
        _snapshot("tool_selected", evidence=[CONTEXT], pending_call=CALL),
        _snapshot("evidence_collected", evidence=[CONTEXT, found], tool_calls=1),
        _snapshot("tool_selected", evidence=[CONTEXT, found], pending_call=CALL, tool_calls=1),
        # The deadline ended the second call: counted, but it recorded no evidence.
        _snapshot("stopping", evidence=[CONTEXT, found], tool_calls=2),
    ]

    record = workflow_record(snapshots)

    assert record is not None
    assert record["tool_call_history"] == [
        {**CALL, "evidence_id": "e1", "outcome": "observed"},
        {**CALL, "evidence_id": None, "outcome": None},
    ]


def test_a_terminal_rejection_is_counted_with_the_earlier_ones() -> None:
    snapshots = [
        _snapshot("context_verified"),
        _snapshot("decision_rejected", rejected_decisions=1, steps=1),
        # The second rejection reaches the limit and writes "stopping", not "decision_rejected".
        _snapshot("stopping", rejected_decisions=2, steps=2, stop_reason="rejected_decisions"),
    ]

    record = workflow_record(snapshots)

    assert record is not None
    assert record["rejected_decisions"] == 2


def test_rejections_separated_by_an_accepted_decision_are_all_counted() -> None:
    snapshots = [
        _snapshot("context_verified"),
        _snapshot("decision_rejected", rejected_decisions=1),
        _snapshot("tool_selected", rejected_decisions=0, pending_call=CALL),
        _snapshot("evidence_collected", tool_calls=1),
        _snapshot("decision_rejected", rejected_decisions=1, tool_calls=1),
    ]

    record = workflow_record(snapshots)

    assert record is not None
    assert record["rejected_decisions"] == 2


def test_no_checkpoints_is_no_workflow_record() -> None:
    assert workflow_record([]) is None


def test_a_workflow_before_semantic_validation_has_no_validation_record() -> None:
    # Version 2 checkpoints have no semantic validation fields.
    snapshots = [
        _snapshot("context_verified"),
        _snapshot("completed", stop_reason="model_finished"),
    ]

    record = workflow_record(snapshots)

    assert record is not None
    assert record["validation"] is None


def test_only_the_validate_steps_are_counted_as_validations() -> None:
    rejection = {"verdict": "revise_assessment", "feedback": "untrusted", "evidence_ids": ["e1"]}
    validation = {"rejected": False, "semantic_revisions": 0, "validation_outcome": None}

    def at(status: str, step: str | None, **values: Any) -> Any:
        snapshot = _snapshot(status, **{**validation, **values})
        snapshot.next = (step,) if step else ()
        return snapshot

    snapshots = [
        at("stopping", "diagnose"),
        at("diagnosed", "validate"),
        at("revising", "diagnose", validation=rejection, rejected=True, semantic_revisions=1),
        # The revision keeps the earlier validation until the next validate step replaces it.
        at("diagnosed", "validate", validation=rejection, rejected=True, semantic_revisions=1),
        at(
            "completed",
            None,
            validation={"failure": "timeout", "reason": "no time remained for the validation"},
            rejected=True,
            semantic_revisions=1,
            validation_outcome="unsuccessful",
            stop_reason="validation_unsuccessful",
        ),
    ]

    record = workflow_record(snapshots)

    assert record is not None
    assert record["validation"] == {
        "outcome": "unsuccessful",
        "rejected": True,
        "semantic_revisions": 1,
        "validations": [
            {"verdict": "revise_assessment", "evidence_ids": ["e1"]},
            {"failure": "timeout", "reason": "no time remained for the validation"},
        ],
    }
    assert "untrusted" not in json.dumps(record)


# Trace measurements


def _span(trace: str, name: str, start: str, end: str, kind: str = "CHAIN", **attributes: Any):
    return {
        "name": name,
        "span_kind": kind,
        "context": {"trace_id": trace, "span_id": uuid.uuid4().hex[:16]},
        "start_time": f"2026-11-26T10:{start}+00:00",
        "end_time": f"2026-11-26T10:{end}+00:00",
        "attributes": attributes,
    }


def _attempt(trace: str, attempt: int, start: str, end: str, outcome: str) -> dict[str, Any]:
    return _span(
        trace,
        "investigation_attempt",
        start,
        end,
        **{"job.attempt": attempt, "attempt.outcome": outcome},
    )


def _llm(trace: str, prompt: int, completion: int, model: str = MODEL) -> dict[str, Any]:
    return _span(
        trace,
        "chat_completion",
        "00:00",
        "00:05",
        "LLM",
        **{
            "llm.model_name": model,
            "inference.reasoning_exposed": True,
            "llm.token_count.prompt": prompt,
            "llm.token_count.completion": completion,
            "llm.token_count.total": prompt + completion,
        },
    )


def _failed_llm(trace: str, requested: str = MODEL) -> dict[str, Any]:
    # A failed request records only the requested model, and no usage.
    return _span(trace, "chat_completion", "00:00", "00:01", "LLM", **{"llm.model_name": requested})


def test_measurements_are_attributed_to_each_attempt() -> None:
    spans = [
        _attempt("t1", 1, "00:00", "00:10", "canceled"),
        _failed_llm("t1"),
        _attempt("t2", 2, "01:00", "01:30", "completed"),
        _llm("t2", 1000, 200),
        _llm("t2", 2000, 300),
        _span("t2", "tool_call get_import_diagnostics", "01:05", "01:06", "TOOL"),
    ]

    measured = trace_measurements(spans, expected_attempts=2)

    assert measured["status"] == "complete"
    assert [(a["attempt"], a["outcome"], a["llm_calls"]) for a in measured["attempts"]] == [
        (1, "canceled", 1),
        (2, "completed", 2),
    ]
    assert measured["execution_seconds"] == {"status": "complete", "value": 40.0}
    assert measured["llm_calls"] == {"status": "complete", "value": 3}
    assert measured["tool_call_spans"] == {"status": "complete", "value": 1}
    # The failed call recorded no usage, so the token totals are partial.
    assert measured["tokens"] == {
        "status": "partial",
        "value": {"prompt": 3000, "completion": 500, "total": 3500, "llm_calls_without_usage": 1},
    }
    assert measured["served_models"] == [MODEL]


def test_spans_of_an_attempt_whose_root_is_missing_make_the_trace_partial() -> None:
    spans = [
        _attempt("t2", 2, "01:00", "01:30", "completed"),
        _llm("t2", 10, 5),
        _llm("t1", 999, 1),
    ]

    measured = trace_measurements(spans, expected_attempts=2)

    assert measured["status"] == "partial"
    assert measured["unrooted_spans"] == 1
    assert measured["reasons"] == [
        "Attempt 1 was not traced.",
        "1 spans belong to traces whose attempt span is missing.",
    ]
    # The unrooted call's tokens are not attributed to any attempt.
    assert measured["tokens"]["value"]["total"] == 15
    assert measured["tokens"]["status"] == "partial"


def test_tokens_are_unavailable_rather_than_zero_when_no_call_recorded_usage() -> None:
    spans = [_attempt("t1", 1, "00:00", "00:10", "failed"), _failed_llm("t1")]

    measured = trace_measurements(spans, expected_attempts=1)

    assert measured["status"] == "complete"
    assert measured["tokens"] == {"status": "unavailable", "value": None}
    assert measured["served_models"] == []


def test_no_spans_is_unavailable_with_no_values() -> None:
    measured = trace_measurements([], expected_attempts=1)

    assert measured["status"] == "unavailable"
    for key in ("execution_seconds", "llm_calls", "tool_call_spans", "tokens"):
        assert measured[key] == {"status": "unavailable", "value": None}


def test_reaching_the_span_limit_makes_the_trace_partial() -> None:
    root = _attempt("t1", 1, "00:00", "00:10", "completed")
    spans = [root] + [_llm("t1", 1, 1) for _ in range(MAX_TRACE_SPANS - 1)]

    assert trace_measurements(spans, expected_attempts=1)["status"] == "partial"


def _role_llm(
    trace: str, role: str | None, prompt: int, completion: int, seconds: int, model: str = MODEL
) -> dict[str, Any]:
    span = _llm(trace, prompt, completion, model)
    span["end_time"] = f"2026-11-26T10:00:{seconds:02d}+00:00"
    if role is not None:
        span["attributes"]["inference.role"] = role
    return span


def _failed_role_llm(trace: str, role: str, model: str = MODEL) -> dict[str, Any]:
    span = _failed_llm(trace, model)
    span["attributes"]["inference.role"] = role
    return span


def test_llm_calls_tokens_and_inference_time_are_split_by_role_and_add_up() -> None:
    spans = [
        _attempt("t1", 1, "00:00", "02:00", "completed"),
        _role_llm("t1", "decision", 1000, 100, 4),
        _role_llm("t1", "decision", 1200, 120, 6),
        _role_llm("t1", "assessment", 3000, 600, 20),
        _role_llm("t1", "validation", 5000, 2000, 40, VALIDATOR_MODEL),
        # A validation request that hit its output limit recorded no usage.
        _failed_role_llm("t1", "validation", VALIDATOR_MODEL),
    ]

    measured = trace_measurements(spans, expected_attempts=1)

    roles = measured["roles"]
    assert sorted(roles) == ["assessment", "decision", "validation"]
    assert roles["decision"] == {
        "llm_calls": {"status": "complete", "value": 2},
        "tokens": {
            "status": "complete",
            "value": {
                "prompt": 2200,
                "completion": 220,
                "total": 2420,
                "llm_calls_without_usage": 0,
            },
        },
        "inference_seconds": {"status": "complete", "value": 10.0},
        "served_models": [MODEL],
    }
    assert roles["validation"]["tokens"] == {
        "status": "partial",
        "value": {"prompt": 5000, "completion": 2000, "total": 7000, "llm_calls_without_usage": 1},
    }
    assert roles["validation"]["served_models"] == [VALIDATOR_MODEL]
    # The roles add up to the totals, which keep their meaning.
    assert measured["llm_calls"]["value"] == sum(r["llm_calls"]["value"] for r in roles.values())
    assert measured["tokens"]["value"]["total"] == sum(
        r["tokens"]["value"]["total"] for r in roles.values()
    )
    assert measured["tokens"]["status"] == "partial"
    assert roles["assessment"]["inference_seconds"]["value"] == 20.0
    assert roles["validation"]["inference_seconds"]["value"] == 41.0


def test_calls_without_a_role_are_unattributed() -> None:
    spans = [_attempt("t1", 1, "00:00", "00:10", "completed"), _role_llm("t1", None, 10, 5, 3)]

    roles = trace_measurements(spans, expected_attempts=1)["roles"]

    assert list(roles) == ["unattributed"]
    assert roles["unattributed"]["tokens"]["value"]["total"] == 15


def test_role_measurements_of_an_untraced_investigation_are_empty() -> None:
    assert trace_measurements([], expected_attempts=1)["roles"] == {}


def test_a_separately_configured_validator_model_is_checked_against_its_own_responses() -> None:
    spans = [
        _attempt("t1", 1, "00:00", "02:00", "completed"),
        _role_llm("t1", "decision", 1, 1, 1),
        _role_llm("t1", "assessment", 1, 1, 1),
        _role_llm("t1", "validation", 1, 1, 1, VALIDATOR_MODEL),
    ]
    trace = trace_measurements(spans, expected_attempts=1)

    assert model_check(MODEL, VALIDATOR_MODEL, trace) == {
        "primary": {"requested": MODEL, "served": [MODEL], "matches": True},
        "validator": {"requested": VALIDATOR_MODEL, "served": [VALIDATOR_MODEL], "matches": True},
        "matches": True,
    }
    # The same trace differs from a validator configured to use the primary model.
    mismatch = model_check(MODEL, MODEL, trace)
    assert mismatch["validator"]["matches"] is False
    assert mismatch["primary"]["matches"] is True
    assert mismatch["matches"] is False


def test_a_validator_without_traced_responses_does_not_fail_the_model_check() -> None:
    spans = [
        _attempt("t1", 1, "00:00", "02:00", "completed"),
        _role_llm("t1", "decision", 1, 1, 1),
        _failed_role_llm("t1", "validation", VALIDATOR_MODEL),
    ]

    check = model_check(MODEL, VALIDATOR_MODEL, trace_measurements(spans, expected_attempts=1))

    assert check["validator"] == {"requested": VALIDATOR_MODEL, "served": [], "matches": None}
    assert check["matches"] is True


def test_the_model_check_uses_only_successful_responses() -> None:
    served_other = trace_measurements(
        [_attempt("t1", 1, "00:00", "00:10", "completed"), _llm("t1", 1, 1, model="other")], 1
    )
    only_failed = trace_measurements(
        [_attempt("t1", 1, "00:00", "00:10", "failed"), _failed_llm("t1")], 1
    )

    # Calls without a role, as in traces recorded before roles were, belong to the primary model.
    assert model_check(MODEL, MODEL, served_other) == {
        "primary": {"requested": MODEL, "served": ["other"], "matches": False},
        "validator": {"requested": MODEL, "served": [], "matches": None},
        "matches": False,
    }
    # A failed request names the requested model, which proves nothing about the server.
    assert model_check(MODEL, MODEL, only_failed)["matches"] is None


class FakeSpans:
    """Returns the spans in ``reads``, one list per read; the last repeats."""

    def __init__(self, *reads: list[dict[str, Any]], error: Exception | None = None) -> None:
        self.reads = list(reads)
        self.error = error
        self.queries: list[dict[str, Any]] = []

    def get_spans(self, **query: Any) -> list[dict[str, Any]]:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return self.reads.pop(0) if len(self.reads) > 1 else self.reads[0]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _collect(
    spans: FakeSpans, attempts: int = 1, wait: float = 10, finished: bool = True
) -> dict[str, Any]:
    clock = FakeClock()
    client = cast(Client, SimpleNamespace(spans=spans))
    return collect_trace_record(
        client, INVESTIGATION_ID, attempts, finished, wait, clock, clock.sleep
    )


def test_traces_are_read_until_every_root_arrived_and_the_span_count_settles() -> None:
    root = _attempt("t1", 1, "00:00", "00:10", "completed")
    spans = FakeSpans([], [root], [root, _llm("t1", 1, 1)], [root, _llm("t1", 1, 1)])

    record = _collect(spans)

    assert record["status"] == "complete"
    assert record["llm_calls"]["value"] == 1
    assert len(spans.queries) == 4
    assert {q["attributes"]["session.id"] for q in spans.queries} == {str(INVESTIGATION_ID)}


def test_a_failed_trace_read_is_unavailable_with_its_reason() -> None:
    record = _collect(FakeSpans([], error=httpx.ConnectError("refused")))

    assert record["status"] == "unavailable"
    assert record["reasons"] == ["Reading traces failed: ConnectError."]
    assert record["llm_calls"] == {"status": "unavailable", "value": None}


def test_traces_that_never_settle_are_measured_when_the_wait_ends() -> None:
    root = _attempt("t1", 1, "00:00", "00:10", "completed")

    record = _collect(FakeSpans([root]), attempts=2, wait=5)

    assert record["status"] == "partial"
    assert record["reasons"] == ["Attempt 2 was not traced."]


def test_more_traced_attempts_than_the_job_recorded_is_not_complete() -> None:
    # The database said one attempt; a recovery started before the traces were read.
    spans = [
        _attempt("t1", 1, "00:00", "00:10", "canceled"),
        _attempt("t2", 2, "01:00", "01:30", "completed"),
    ]

    measured = trace_measurements(spans, expected_attempts=1)

    assert measured["status"] == "partial"
    assert measured["reasons"] == ["Attempt 2 was traced, but the job recorded 1 attempts."]
    assert measured["execution_seconds"]["status"] == "partial"


@pytest.mark.parametrize(
    ("roots", "reason"),
    [
        ([("t1", 1), ("t2", 1)], "Attempt 1 has 2 traces."),
        ([("t1", None)], "Attempt None was traced, but the job recorded 1 attempts."),
    ],
)
def test_duplicate_or_unnumbered_attempts_are_not_complete(
    roots: list[tuple[str, Any]], reason: str
) -> None:
    spans = [
        _span(trace, "investigation_attempt", "00:00", "00:10", **{"job.attempt": number})
        for trace, number in roots
    ]

    measured = trace_measurements(spans, expected_attempts=1)

    assert measured["status"] == "partial"
    assert reason in measured["reasons"]


def test_traces_of_an_unfinished_investigation_are_not_complete() -> None:
    root = _attempt("t1", 1, "00:00", "00:10", "completed")

    record = _collect(FakeSpans([root]), finished=False)

    assert record["status"] == "partial"
    assert record["reasons"] == ["The investigation had not finished when its traces were read."]


@pytest.mark.parametrize(
    "malformed",
    [
        [{"name": "investigation_attempt"}],  # No context or times.
        [{**_llm("t1", 1, 1), "attributes": {"llm.token_count.total": "many"}}],
        [{**_attempt("t9", 1, "00:00", "00:10", "completed"), "start_time": "yesterday"}],
    ],
)
def test_a_malformed_trace_response_is_unavailable_instead_of_raising(
    malformed: list[dict[str, Any]],
) -> None:
    root = _attempt("t1", 1, "00:00", "00:10", "completed")

    record = _collect(FakeSpans([root, *malformed]))

    assert record["status"] == "unavailable"
    assert record["reasons"][0].startswith("Reading traces failed: ")
    assert record["llm_calls"] == {"status": "unavailable", "value": None}


# Case queue


def _case(scenario_id: str) -> dict[str, Any]:
    return {"scenario_id": scenario_id, "customer_reference": "CUST-1", "problem_description": "p"}


class FakeCases:
    """Records the cases run, and fails or leaves unfinished the ones it is told to."""

    def __init__(self, fail: str | None = None, unfinished: str | None = None) -> None:
        self.fail, self.unfinished = fail, unfinished
        self.queued: list[str] = []

    def __call__(self, example: Any) -> dict[str, Any]:
        self.queued.append(example["scenario_id"])
        if example["scenario_id"] == self.fail:
            # The investigation was queued; then polling the database failed.
            raise ConnectionError("poll failed")
        status = "timed_out" if example["scenario_id"] == self.unfinished else "finished"
        return {"run_status": status, "investigation_id": "i"}


def test_a_failure_after_a_case_was_queued_halts_the_next_case() -> None:
    cases = FakeCases(fail="A")
    queue = CaseQueue(cases, lambda: None)

    with pytest.raises(ConnectionError):
        queue(_case("A"))
    with pytest.raises(ExperimentHaltedError, match="case A failed with ConnectionError"):
        queue(_case("B"))

    assert cases.queued == ["A"]


def test_an_unfinished_case_halts_the_next_case_but_is_a_result() -> None:
    cases = FakeCases(unfinished="A")
    queue = CaseQueue(cases, lambda: None)

    assert queue(_case("A"))["run_status"] == "timed_out"
    with pytest.raises(ExperimentHaltedError, match="did not finish"):
        queue(_case("B"))
    assert cases.queued == ["A"]


def test_a_case_is_not_queued_while_the_database_shows_an_unfinished_case() -> None:
    def gate() -> None:
        raise EvaluationRefusedError("Evaluation investigations are unfinished: i.")

    cases = FakeCases()
    queue = CaseQueue(cases, gate)

    with pytest.raises(EvaluationRefusedError):
        queue(_case("A"))
    with pytest.raises(ExperimentHaltedError):
        queue(_case("B"))
    assert cases.queued == []


def test_finished_cases_keep_the_queue_open() -> None:
    cases = FakeCases()
    queue = CaseQueue(cases, lambda: None)

    for scenario in ("A", "B", "C"):
        queue(_case(scenario))

    assert cases.queued == ["A", "B", "C"]
    assert queue.halted_by is None


# Concurrent cases


def test_concurrent_cases_fill_every_slot_but_never_more_and_keep_their_results() -> None:
    lock = threading.Lock()
    # Each pair of cases must be active together, or the barrier times out and fails them.
    both_active = threading.Barrier(2, timeout=10)
    active = peak = 0

    def run(example: Any) -> dict[str, Any]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        both_active.wait()
        with lock:
            active -= 1
        return {"run_status": "finished", "scenario_id": example["scenario_id"]}

    inputs = [_case(scenario) for scenario in "ABCDEF"]
    with ConcurrentCases(CaseQueue(run, lambda: None), inputs, 2) as cases:
        # Phoenix may ask for the examples in any order.
        results = {i["scenario_id"]: cases(i)["scenario_id"] for i in reversed(inputs)}

    assert peak == 2
    assert results == {scenario: scenario for scenario in "ABCDEF"}


@pytest.mark.parametrize("failure", ["error", "timed_out"])
def test_a_halt_starts_no_concurrent_case_but_keeps_the_active_ones(failure: str) -> None:
    b_started, halted = threading.Event(), threading.Event()
    started: list[str] = []

    def run(example: Any) -> dict[str, Any]:
        scenario = example["scenario_id"]
        started.append(scenario)
        if scenario == "B":
            b_started.set()
            assert halted.wait(10)
            return {"run_status": "finished", "scenario_id": "B"}
        assert b_started.wait(10)
        if failure == "error":
            raise ConnectionError("poll failed")
        return {"run_status": failure, "investigation_id": "i"}

    inputs = [_case(scenario) for scenario in "ABCD"]
    with ConcurrentCases(CaseQueue(run, lambda: None), inputs, 2) as cases:
        if failure == "error":
            with pytest.raises(ConnectionError):
                cases(inputs[0])
        else:
            assert cases(inputs[0])["run_status"] == "timed_out"
        # A's slot is free while B is still active, yet C and D are not started.
        for waiting in inputs[2:]:
            with pytest.raises(ExperimentHaltedError):
                cases(waiting)
        halted.set()
        assert cases(inputs[1]) == {"run_status": "finished", "scenario_id": "B"}

    assert sorted(started) == ["A", "B"]


@pytest.fixture
def fake_investigations(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[str]]:
    """Replace what ``run_case`` does in the database and Phoenix, and return the queued cases."""

    def install(
        queue: Callable[[str], None] = lambda _scenario: None,
        status: Callable[[str], str] = lambda _scenario: "finished",
        collect: Callable[[str], None] = lambda _scenario: None,
    ) -> list[str]:
        queued: list[str] = []

        def queue_case(_sessions: Any, scenario: str, _problem: str) -> str:
            queue(scenario)
            queued.append(scenario)
            return scenario

        def collect_run_record(_sessions: Any, scenario: str) -> dict[str, Any]:
            collect(scenario)
            return {
                "investigation_id": scenario,
                "investigation": {"status": "completed", "validation_outcome": "accepted"},
                "job": {"attempts": 1},
                "workflow": None,
            }

        monkeypatch.setattr(evaluation_runs, "queue_case", queue_case)
        monkeypatch.setattr(evaluation_runs, "wait_for_case", lambda _s, case, _t: status(case))
        monkeypatch.setattr(evaluation_runs, "collect_run_record", collect_run_record)
        monkeypatch.setattr(
            evaluation_runs, "collect_trace_record", lambda *_args: {"status": "complete"}
        )
        return queued

    return install


def _running_cases(scenarios: str, before_queueing: Callable[[str], None], slots: int = 2) -> Any:
    """Return concurrent cases that run the real ``run_case``, their inputs, and halt.

    ``before_queueing`` runs after ``CaseQueue``'s halt check and before ``run_case``.
    """
    halt = ExperimentHalt()
    sessions, client = cast(Any, None), cast(Any, None)

    def run(example: Any) -> dict[str, Any]:
        before_queueing(example["scenario_id"])
        return run_case(sessions, client, example, (MODEL, MODEL), RunSettings(), halt)

    queue = CaseQueue(run, lambda: None, halt)
    # The fakes name a case's investigation after its customer reference.
    inputs = [{**_case(s), "customer_reference": s} for s in scenarios]
    return ConcurrentCases(queue, inputs, slots), inputs, halt


@pytest.mark.parametrize("failure", ["error", "timed_out"])
def test_a_case_paused_between_its_halt_check_and_queue_write_is_not_queued_after_a_halt(
    fake_investigations: Callable[..., list[str]], failure: str
) -> None:
    b_passed_its_check, b_refused = threading.Event(), threading.Event()
    halted = threading.Event()

    def pause_b(scenario: str) -> None:
        # CaseQueue found no halt just before; B pauses here until A halted the experiment.
        if scenario == "B":
            b_passed_its_check.set()
            assert halted.wait(10)

    def status(_scenario: str) -> str:
        assert b_passed_its_check.wait(10)
        if failure == "error":
            raise ConnectionError("poll failed")
        return failure

    def collect(_scenario: str) -> None:
        # A's records are collected only after B was refused: the halt did not wait for them.
        assert b_refused.wait(10)

    queued = fake_investigations(status=status, collect=collect)
    cases, inputs, halt = _running_cases("ABC", pause_b)
    original = halt.halt

    def halt_and_release(reason: str) -> None:
        original(reason)
        halted.set()

    halt.halt = halt_and_release
    with cases:
        # B is asked for first, while A is still collecting its records.
        with pytest.raises(ExperimentHaltedError):
            cases(inputs[1])
        b_refused.set()
        if failure == "error":
            with pytest.raises(ConnectionError):
                cases(inputs[0])
        else:
            assert cases(inputs[0])["run_status"] == "timed_out"
        with pytest.raises(ExperimentHaltedError):
            cases(inputs[2])

    assert queued == ["A"]


def test_a_failed_queue_write_halts_before_another_case_is_admitted() -> None:
    halt = ExperimentHalt()
    a_is_queueing, b_is_waiting = threading.Event(), threading.Event()
    admitted: list[str] = []

    def admit_b() -> None:
        assert a_is_queueing.wait(10)
        b_is_waiting.set()
        with pytest.raises(ExperimentHaltedError, match="case A failed"), halt.admission("B"):
            admitted.append("B")

    b = threading.Thread(target=admit_b)
    b.start()
    with pytest.raises(ConnectionError), halt.admission("A"):
        a_is_queueing.set()
        assert b_is_waiting.wait(10)
        # The commit's outcome is unknown.
        raise ConnectionError("commit failed")
    b.join(10)

    assert not b.is_alive()
    assert admitted == []


class ContendedLock:
    """An admission lock that lets C in before A's halt, whichever of them waited first."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cases: dict[int, str] = {}
        self.a_is_admitted = threading.Event()
        self.a_is_halting, self.c_is_waiting = threading.Event(), threading.Event()
        self.c_is_done = threading.Event()

    def __enter__(self) -> None:
        case = self.cases[threading.get_ident()]
        if case == "A" and self.a_is_admitted.is_set():
            self.a_is_halting.set()
            assert self.c_is_done.wait(10)
        if case == "C":
            self.c_is_waiting.set()
        self.lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.lock.release()
        case = self.cases[threading.get_ident()]
        if case == "A":
            self.a_is_admitted.set()
        if case == "C":
            self.c_is_done.set()


def test_a_case_waiting_for_admission_does_not_overtake_a_halt(
    fake_investigations: Callable[..., list[str]],
) -> None:
    lock = ContendedLock()
    b_is_writing = threading.Event()

    def in_order(scenario: str) -> None:
        # A is queued first, and C asks for admission while B is writing.
        lock.cases[threading.get_ident()] = scenario
        if scenario == "B":
            assert lock.a_is_admitted.wait(10)
        if scenario == "C":
            assert b_is_writing.wait(10)

    def write(scenario: str) -> None:
        if scenario == "B":
            b_is_writing.set()
            # B's write ends only once A's halt and C's admission both wait for the lock.
            assert lock.c_is_waiting.wait(10)
            assert lock.a_is_halting.wait(10)

    def status(scenario: str) -> str:
        if scenario == "B":
            return "finished"
        assert lock.c_is_waiting.wait(10)
        return "timed_out"

    queued = fake_investigations(queue=write, status=status)
    cases, inputs, halt = _running_cases("ABCD", in_order, slots=3)
    halt._admission_lock = lock
    with cases:
        assert cases(inputs[0])["run_status"] == "timed_out"
        # B was being queued when A halted the experiment, so it is an active case.
        assert cases(inputs[1])["run_status"] == "finished"
        for refused in inputs[2:]:
            with pytest.raises(ExperimentHaltedError, match="investigation of A"):
                cases(refused)

    assert queued == ["A", "B"]
    assert "D" not in cases._cases


def test_a_halt_is_published_at_once_and_waits_for_a_queue_write_in_progress() -> None:
    halt = ExperimentHalt()
    halting = threading.Thread(target=halt.halt, args=("case A failed",))

    with halt.admission("B"):
        halting.start()
        halting.join(0.1)
        assert halting.is_alive()
        assert halt.reason == "case A failed"
    halting.join(10)

    assert not halting.is_alive()


def test_concurrent_cases_are_submitted_only_as_slots_become_free() -> None:
    submitted: list[str] = []
    release = {scenario: threading.Event() for scenario in "ABCD"}

    def run(example: Any) -> dict[str, Any]:
        assert release[example["scenario_id"]].wait(10)
        return {"run_status": "finished"}

    inputs = [_case(scenario) for scenario in "ABCD"]
    with ConcurrentCases(CaseQueue(run, lambda: None), inputs, 2) as cases:
        submit = cases._pool.submit

        def recording_submit(function: Any, example: Any) -> Any:
            submitted.append(example["scenario_id"])
            return submit(function, example)

        cases._pool.submit = cast(Any, recording_submit)
        release["A"].set()
        cases(inputs[0])
        first = list(submitted)
        for event in release.values():
            event.set()
        for example in inputs[1:]:
            cases(example)

    # C may have taken A's slot by the time A's result is returned, but D has none.
    assert first in (["A", "B"], ["A", "B", "C"])
    assert submitted == ["A", "B", "C", "D"]


def test_no_concurrent_case_starts_before_phoenix_asks_for_one() -> None:
    cases = FakeCases()

    with ConcurrentCases(CaseQueue(cases, lambda: None), [_case("A")], 2):
        pass

    assert cases.queued == []


def test_the_peak_counts_open_intervals_and_not_adjacent_ones() -> None:
    def at(second: int) -> datetime:
        return datetime(2026, 12, 8, tzinfo=UTC) + timedelta(seconds=second)

    assert peak_overlap([]) == 0
    assert peak_overlap([(at(0), at(5)), (at(5), at(9))]) == 1
    assert peak_overlap([(at(0), at(5)), (at(4), None), (at(9), at(10))]) == 2


def test_only_a_complete_experiment_has_a_throughput() -> None:
    assert execution_metrics(120.0, complete=True, cases=6, peak=6) == {
        "complete": True,
        "execution_seconds": 120.0,
        "investigations_per_minute": 3.0,
        "peak_running_investigations": 6,
    }
    incomplete = execution_metrics(900.0, complete=False, cases=6, peak=2)
    assert incomplete["execution_seconds"] == 900.0
    assert incomplete["investigations_per_minute"] is None


def test_the_execution_metrics_are_added_to_the_whole_metadata() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200 if len(requests) == 1 else 500)

    execution = {"peak_running_investigations": 2}
    with httpx.Client(transport=httpx.MockTransport(handle), base_url="http://phoenix") as http:
        record_execution(http, "x", {"run": {"concurrency": 2}}, execution)
        with pytest.raises(httpx.HTTPStatusError):
            record_execution(http, "x", {}, execution)

    assert (requests[0].method, requests[0].url.path) == ("PATCH", "/v1/experiments/x")
    assert json.loads(requests[0].content) == {
        "metadata": {"run": {"concurrency": 2}, "execution": execution}
    }


# Experiment results


def _run(status: str | None = "finished", error: str | None = None) -> dict[str, Any]:
    return {"output": {"run_status": status} if status else None, "error": error}


def test_an_experiment_is_complete_when_every_case_finished_whatever_its_outcome() -> None:
    ran = {"experiment_id": "x", "task_runs": [_run(), _run()]}

    assert summary(ran, expected=2)["complete"] is True


@pytest.mark.parametrize(
    "runs",
    [
        [_run()],  # A run is missing.
        [_run(), _run(None, error="ExperimentHaltedError('Not queued')")],
        [_run(), _run("timed_out")],
        [_run(), _run("not_claimed")],
    ],
)
def test_missing_errored_or_unfinished_runs_make_the_experiment_incomplete(
    runs: list[dict[str, Any]],
) -> None:
    result = summary({"experiment_id": "x", "task_runs": runs}, expected=2)

    assert result["complete"] is False


# Metadata


@pytest.mark.parametrize(
    ("url", "origin"),
    [
        ("https://user:pw@api.example.com:8443/v1?api-key=s#frag", "https://api.example.com:8443"),
        ("https://api.example.com/sk-path-secret/v1", "https://api.example.com"),
        ("http://127.0.0.1:8002/v1", "http://127.0.0.1:8002"),
        ("http://[::1]:8002/v1", "http://[::1]:8002"),
    ],
)
def test_the_endpoint_is_the_origin_only(url: str, origin: str) -> None:
    assert endpoint_origin(url) == origin


def test_experiment_metadata_records_versions_and_settings_without_credentials() -> None:
    inference = InferenceSettings(
        provider="openai_compatible",
        base_url="https://api.example.com/sk-path-secret/v1?api-key=sk-query-secret#sk-fragment",
        model=MODEL,
        api_key="sk-secret-value",
        generation=GenerationParameters(temperature=0.3, top_p=0.95),
    )
    dataset = {"name": "d", "content_sha256": "abc"}
    seeded_at = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)

    anchor = datetime(2026, 11, 26, 9, 59, 59, 500000, tzinfo=UTC)

    validator = ValidatorSettings(
        InferenceSettings(
            provider="openai_compatible",
            base_url="https://validator.example.com/sk-validator-path/v1",
            model=VALIDATOR_MODEL,
            api_key="sk-validator-secret",
            timeout_seconds=300.0,
            generation=GenerationParameters(max_tokens=8192),
        )
    )

    metadata = experiment_metadata(
        dataset,
        inference,
        validator,
        InvestigationLimits(),
        RunSettings(num_workers=12),
        seeded_at,
        anchor,
    )

    published = json.dumps(metadata)
    for secret in ("sk-secret-value", "sk-validator-secret", "sk-validator-path"):
        assert secret not in published
    for secret in ("sk-path-secret", "sk-query-secret", "sk-fragment", "/v1"):
        assert secret not in published
    assert metadata["dataset"] == dataset
    assert metadata["inference"] == {
        "provider": "openai_compatible",
        "endpoint": "https://api.example.com",
        "model": MODEL,
        "timeout_seconds": 120.0,
        "temperature": 0.3,
        "top_p": 0.95,
        "max_tokens": None,
        "thinking": None,
    }
    assert metadata["validator"] == {
        "provider": "openai_compatible",
        "endpoint": "https://validator.example.com",
        "model": VALIDATOR_MODEL,
        "timeout_seconds": 300.0,
        "temperature": None,
        "top_p": None,
        "max_tokens": 8192,
        "thinking": None,
        "max_input_tokens": 8000,
        "context_window_tokens": 16384,
    }
    assert metadata["prompts"]["validation_system_prompt_sha256"] == (
        hashlib.sha256(semantic_validation.SYSTEM_PROMPT.encode()).hexdigest()
    )
    assert metadata["run"]["case_timeout_seconds"] == 1500
    assert metadata["code"]["workflow_version"] == WORKFLOW_VERSION
    assert len(metadata["code"]["git_commit"]) == 40
    assert metadata["prompts"]["decision_system_prompt_sha256"] == (
        hashlib.sha256(decisions.system_prompt().encode()).hexdigest()
    )
    assert metadata["limits"]["max_tool_calls"] == InvestigationLimits().max_tool_calls
    assert metadata["run"]["task_retries"] == 0
    assert metadata["run"]["concurrency"] == 1
    assert metadata["run"]["num_workers"] == 12
    assert metadata["run"]["evaluation_engineer_issuer"] == EVALUATION_ISSUER
    assert metadata["run"]["synthetic_data_seeded_at"] == "2026-11-26T10:00:00+00:00"
    assert metadata["run"]["synthetic_data_anchor"] == "2026-11-26T09:59:59.500000+00:00"


def test_the_pinned_examples_must_hash_to_the_scenario_files() -> None:
    expected = dataset_examples(load_ground_truth(), "development")
    # Phoenix returns its examples with server-side fields added, in its own order.
    pinned: list[dict[str, Any]] = [
        {**e, "id": f"ex-{i}"} for i, e in enumerate(reversed(expected))
    ]
    changed = copy.deepcopy(pinned)
    changed[0]["output"]["expected_outcome"]["confidence"] = "high"

    assert verified_content_hash("d v1", pinned, expected) == examples_sha256(expected)
    with pytest.raises(DatasetMismatchError, match="d v1"):
        verified_content_hash("d v1", changed, expected)


# Publication of evaluations


PUBLISHED = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)


def _evaluation(run: str, name: str, at: datetime, label: str = "ok", **changes: Any) -> Any:
    fields = {
        # The ID Phoenix returned for the write; a rejected write keeps a DRY_RUN placeholder.
        "id": f"ExperimentEvaluation:{run}:{name}",
        "experiment_run_id": run,
        "name": name,
        "start_time": at,
        "error": None,
        "result": {"label": label, "score": 1, "explanation": "e"},
    }
    return SimpleNamespace(**{**fields, **changes})


def _published(runs: list[str], at: datetime = PUBLISHED, **changes: Any) -> list[Any]:
    return [_evaluation(run, name, at, **changes) for run in runs for name in EVALUATOR_NAMES]


def _stored(runs: list[str], evaluations: list[Any]) -> dict[str, Any]:
    return {"task_runs": [{"id": run} for run in runs], "evaluation_runs": evaluations}


def test_a_publication_stored_for_every_run_and_name_has_no_problems() -> None:
    computed = _published(["r1", "r2"], at=PUBLISHED + timedelta(seconds=1))

    assert publication_problems(_stored(["r1", "r2"], computed), PUBLISHED, computed) == []


def test_no_computed_evaluations_is_a_problem_for_every_run_and_name() -> None:
    stored = _stored(["r1"], _published(["r1"], at=PUBLISHED - timedelta(days=1)))

    problems = publication_problems(stored, PUBLISHED, [])

    assert len(problems) == len(EVALUATOR_NAMES)
    assert problems[0] == "completion of run r1 was not computed: missing."


def test_a_rejected_write_is_detected_as_not_stored() -> None:
    # Regression case: Phoenix answered 503, the client logged it, and returned no error.
    computed = _published(["r1"], at=PUBLISHED + timedelta(seconds=1))

    problems = publication_problems(_stored(["r1"], []), PUBLISHED, computed)

    assert len(problems) == len(EVALUATOR_NAMES)
    assert problems[0] == "completion of run r1 was not stored."


def test_a_rejected_replacement_is_not_mistaken_for_the_earlier_evaluation() -> None:
    # The earlier evaluation holds the same result, but was written before this publication.
    earlier = _published(["r1"], at=PUBLISHED - timedelta(hours=1))
    computed = _published(["r1"], at=PUBLISHED + timedelta(seconds=1))

    problems = publication_problems(_stored(["r1"], earlier), PUBLISHED, computed)

    assert problems[0] == (
        "completion of run r1 was not replaced: Phoenix kept an earlier evaluation."
    )
    assert len(problems) == len(EVALUATOR_NAMES)


def test_failed_or_differing_evaluations_are_problems() -> None:
    later = PUBLISHED + timedelta(seconds=1)
    computed = _published(["r1"], at=later)
    computed[0] = _evaluation("r1", "completion", later, error="KeyError('x')")
    stored = _published(["r1"], at=later)
    stored[1] = _evaluation("r1", "termination", later, label="other")

    problems = publication_problems(_stored(["r1"], stored), PUBLISHED, computed)

    assert problems == [
        "completion of run r1 was not computed: KeyError('x').",
        "termination of run r1 was stored with another result.",
    ]


def test_an_experiment_without_stored_runs_is_a_problem() -> None:
    assert publication_problems(_stored([], []), PUBLISHED, []) == [
        "The experiment has no stored runs to evaluate."
    ]


def test_a_rejected_write_is_not_credited_to_another_invocations_identical_write() -> None:
    # Regression case: this invocation's write was rejected (its evaluations keep the client's
    # DRY_RUN placeholder ID), while another invocation stored the same result after this
    # one started, so the readback alone would pass.
    later = PUBLISHED + timedelta(seconds=1)
    rejected = _published(["r1"], at=later, id="DRY_RUN_3fa2c1")
    concurrent = _published(["r1"], at=later + timedelta(seconds=1))

    problems = publication_problems(_stored(["r1"], concurrent), PUBLISHED, rejected)

    assert len(problems) == len(EVALUATOR_NAMES)
    assert problems[0] == (
        "completion of run r1 was not acknowledged: Phoenix rejected this publication's write."
    )
