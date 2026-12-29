"""Tests of replaying the semantic validator's regression cases."""

import json
import sys
from collections.abc import Sequence
from typing import Any

import evaluate_investigations
import pytest
from evaluation_validator_cases import (
    CANDIDATE_REJECTED,
    DEFAULT_CASES_PATH,
    ValidatorCase,
    load_validator_cases,
    replay,
    replay_cases,
    summarize,
)

from agentic_technical_intelligence.inference.config import (
    GenerationParameters,
    InferenceSettings,
    ValidatorSettings,
)
from agentic_technical_intelligence.inference.provider import (
    ChatMessage,
    InferenceOutputLimitError,
    InferenceResult,
)
from agentic_technical_intelligence.investigations.diagnosis import Diagnosis
from agentic_technical_intelligence.investigations.semantic_validation import (
    build_validation_request,
)

MODEL = "validator-model"
SETTINGS = ValidatorSettings(
    InferenceSettings(
        provider="vllm",
        base_url="http://127.0.0.1:8002/v1",
        model=MODEL,
        generation=GenerationParameters(max_tokens=8192),
    )
)
FEEDBACK = "The total of 5 covers every integration; only 2 failures are the SFTP integration's."


def _answer(verdict: str, feedback: str = "") -> str:
    return json.dumps({"verdict": verdict, "feedback": feedback, "evidence_refs": []})


class ScriptedValidatorModel:
    """Answers validator requests with scripted responses, in order; an exception is raised.

    A text answer is reported with fixed usage; a result is returned as it is.
    """

    def __init__(self, *responses: str | InferenceResult | Exception) -> None:
        self._responses = list(responses)
        self.requests: list[Sequence[ChatMessage]] = []

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        self.requests.append(messages)
        response = self._responses[min(len(self.requests), len(self._responses)) - 1]
        if isinstance(response, Exception):
            raise response
        if isinstance(response, InferenceResult):
            return response
        return InferenceResult(
            response, MODEL, finish_reason="stop", prompt_tokens=4000, completion_tokens=500
        )


class FakeClock:
    """Advances one second every time it is read."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def _cases() -> dict[str, ValidatorCase]:
    return {case.id: case for case in load_validator_cases()}


# The committed cases


def test_the_regression_cases_and_a_supported_control_are_available() -> None:
    cases = load_validator_cases()

    assert [(case.id, case.expected) for case in cases] == [
        ("Q1", "reject"),
        ("Q2", "reject"),
        ("Q6", "reject"),
        ("Q8", "reject"),
        ("CONTROL", "accept"),
    ]


@pytest.mark.parametrize("case_id", ["Q1", "Q2", "Q6", "Q8", "CONTROL"])
def test_every_case_passes_the_deterministic_checks_within_the_default_input_budget(
    case_id: str,
) -> None:
    case = _cases()[case_id]

    # Raises if the candidate fails the deterministic checks or the request exceeds the budget.
    request = build_validation_request(case.case, SETTINGS)

    assert request.estimated_tokens <= SETTINGS.max_input_tokens
    # Every piece of evidence is the customer's own observed tool result.
    assert {item["data"]["customer_id"] for item in case.case.evidence} == {case.case.customer_id}
    assert {item["outcome"] for item in case.case.evidence} == {"observed"}
    cited = Diagnosis.model_validate(case.case.diagnosis).evidence_ids()
    assert set(cited) <= {item["id"] for item in case.case.evidence}


def test_evidence_ids_are_stable_across_loads() -> None:
    first, second = load_validator_cases(), load_validator_cases()

    assert [c.case.evidence for c in first] == [c.case.evidence for c in second]


def test_a_case_citing_a_result_it_does_not_include_is_refused(tmp_path: Any) -> None:
    data = json.loads(DEFAULT_CASES_PATH.read_text())
    data["cases"][0]["evidence"] = []
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="Case Q1 cites a result it does not include"):
        load_validator_cases(path)


# Replays


def test_a_rejection_of_a_regression_case_is_as_expected_and_records_its_cost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedValidatorModel(_answer("revise_assessment", FEEDBACK))

    run = replay(_cases()["Q1"], 1, SETTINGS, model, 600, FakeClock())

    assert run["verdict"] == "revise_assessment"
    assert run["as_expected"] is True
    assert run["feedback"] == FEEDBACK
    assert run["requests"] == [
        {
            "seconds": 1.0,
            "model": MODEL,
            "finish_reason": "stop",
            "prompt_tokens": 4000,
            "completion_tokens": 500,
        }
    ]
    # The feedback is shown to the operator, never logged.
    assert FEEDBACK not in caplog.text


@pytest.mark.parametrize(
    ("case_id", "verdict", "as_expected"),
    [
        ("CONTROL", "accept", True),
        ("CONTROL", "revise_assessment", False),
        ("Q6", "accept", False),
        ("Q6", "investigate_further", True),
    ],
)
def test_any_verdict_but_accept_rejects_the_candidate(
    case_id: str, verdict: str, as_expected: bool
) -> None:
    feedback = "" if verdict == "accept" else "Unsupported."
    model = ScriptedValidatorModel(_answer(verdict, feedback))

    run = replay(_cases()[case_id], 1, SETTINGS, model, 600)

    assert (run["verdict"], run["as_expected"]) == (verdict, as_expected)


def test_a_technical_failure_is_neither_expected_nor_unexpected_and_has_no_usage() -> None:
    limit = InferenceOutputLimitError("the response reached the token limit")
    model = ScriptedValidatorModel(limit)

    run = replay(_cases()["Q6"], 1, SETTINGS, model, 600, FakeClock())

    assert run["failure"] == "output_limit"
    assert run["as_expected"] is None
    assert run["requests"] == [{"seconds": 1.0, "error": "InferenceOutputLimitError"}]


def test_a_response_at_the_output_limit_is_a_failure_that_keeps_its_usage() -> None:
    truncated = InferenceResult(
        '{"verdict": "acc', MODEL, finish_reason="length", prompt_tokens=4000, completion_tokens=0
    )
    model = ScriptedValidatorModel(truncated)

    run = replay(_cases()["Q6"], 1, SETTINGS, model, 600, FakeClock())
    summary = summarize([run])["Q6"]

    assert run["failure"] == "output_limit"
    assert run["as_expected"] is None
    assert run["requests"] == [
        {
            "seconds": 1.0,
            "model": MODEL,
            "finish_reason": "length",
            "prompt_tokens": 4000,
            "completion_tokens": 0,
        }
    ]
    # Unlike a request the provider refused, the response is counted with its usage.
    assert (summary["request_errors"], summary["responses_at_output_limit"]) == (0, 1)
    # A reported zero is a count, not missing usage.
    assert summary["completion_tokens"] == {
        "total": 0,
        "status": "complete",
        "requests_without_usage": 0,
    }


def test_a_run_without_time_left_sends_no_request() -> None:
    model = ScriptedValidatorModel(_answer("accept"))

    run = replay(_cases()["CONTROL"], 1, SETTINGS, model, 0)

    assert run["failure"] == "timeout"
    assert model.requests == []
    assert run["requests"] == []


def test_a_candidate_failing_the_deterministic_checks_sends_no_request() -> None:
    case = _cases()["Q1"]
    evidence = [{**item, "outcome": "unavailable"} for item in case.case.evidence]
    broken = ValidatorCase(
        case.id,
        case.title,
        case.expected,
        type(case.case)(
            case.case.customer_id, case.case.problem_description, case.case.diagnosis, evidence
        ),
        case.tools,
    )
    model = ScriptedValidatorModel(_answer("accept"))

    run = replay(broken, 1, SETTINGS, model, 600)

    assert run["failure"] == CANDIDATE_REJECTED
    assert model.requests == []


def test_every_case_is_replayed_the_requested_times_and_summarized() -> None:
    cases = [_cases()["Q2"], _cases()["CONTROL"]]
    # Runs alternate between the cases: Q2, CONTROL, Q2, CONTROL.
    model = ScriptedValidatorModel(
        _answer("revise_assessment", "No link."),
        _answer("accept"),
        InferenceOutputLimitError("the response reached the token limit"),
        _answer("accept"),
    )
    reported: list[dict[str, Any]] = []

    summary = replay_cases(cases, 2, SETTINGS, model, 600, reported.append, FakeClock())

    assert [(run["case"], run["repetition"]) for run in reported] == [
        ("Q2", 1),
        ("CONTROL", 1),
        ("Q2", 2),
        ("CONTROL", 2),
    ]
    assert summary["Q2"] == {
        "runs": 2,
        "verdicts": {"revise_assessment": 1},
        "failures": {"output_limit": 1},
        "as_expected": 1,
        "max_seconds": reported[2]["seconds"],
        "requests": 2,
        "request_errors": 1,
        "responses_at_output_limit": 0,
        "prompt_tokens": {"total": 4000, "status": "partial", "requests_without_usage": 1},
        "completion_tokens": {"total": 500, "status": "partial", "requests_without_usage": 1},
    }
    assert summary["CONTROL"]["as_expected"] == 2


def _response(prompt: int | None, completion: int | None) -> dict[str, Any]:
    return {
        "seconds": 1.0,
        "model": MODEL,
        "finish_reason": "stop",
        "prompt_tokens": prompt,
        "completion_tokens": completion,
    }


def _run(*requests: dict[str, Any]) -> dict[str, Any]:
    return {
        "case": "Q1",
        "verdict": "accept",
        "as_expected": False,
        "seconds": 1.0,
        "requests": list(requests),
    }


@pytest.mark.parametrize(
    ("requests", "prompt", "completion"),
    [
        pytest.param(
            [_response(None, 10)],
            {"total": None, "status": "unavailable", "requests_without_usage": 1},
            {"total": 10, "status": "complete", "requests_without_usage": 0},
            id="missing-prompt-usage",
        ),
        pytest.param(
            [_response(4000, None)],
            {"total": 4000, "status": "complete", "requests_without_usage": 0},
            {"total": None, "status": "unavailable", "requests_without_usage": 1},
            id="missing-completion-usage",
        ),
        pytest.param(
            [_response(4000, 500), _response(None, None), _response(3000, 0)],
            {"total": 7000, "status": "partial", "requests_without_usage": 1},
            {"total": 500, "status": "partial", "requests_without_usage": 1},
            id="mixed-complete-and-incomplete",
        ),
        pytest.param(
            [{"seconds": 1.0, "error": "InferenceUnavailableError"}],
            {"total": None, "status": "unavailable", "requests_without_usage": 1},
            {"total": None, "status": "unavailable", "requests_without_usage": 1},
            id="provider-error",
        ),
        pytest.param(
            [],
            {"total": 0, "status": "complete", "requests_without_usage": 0},
            {"total": 0, "status": "complete", "requests_without_usage": 0},
            id="no-request",
        ),
    ],
)
def test_each_token_count_is_totaled_with_its_own_completeness(
    requests: list[dict[str, Any]], prompt: dict[str, Any], completion: dict[str, Any]
) -> None:
    summary = summarize([_run(*requests)])["Q1"]

    assert (summary["prompt_tokens"], summary["completion_tokens"]) == (prompt, completion)


def test_a_provider_error_is_counted_apart_from_a_response_at_the_output_limit() -> None:
    error = {"seconds": 1.0, "error": "InferenceOutputLimitError"}
    truncated = {**_response(4000, 8192), "finish_reason": "length"}

    summary = summarize([_run(error), _run(truncated)])["Q1"]

    assert (summary["requests"], summary["request_errors"]) == (2, 1)
    assert summary["responses_at_output_limit"] == 1
    assert summary["completion_tokens"] == {
        "total": 8192,
        "status": "partial",
        "requests_without_usage": 1,
    }


def test_at_least_one_repetition_is_required() -> None:
    with pytest.raises(ValueError, match="repetitions must be at least 1"):
        replay_cases(load_validator_cases(), 0, SETTINGS, ScriptedValidatorModel(), 600, print)


# The command


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch) -> ScriptedValidatorModel:
    model = ScriptedValidatorModel(_answer("accept"))
    monkeypatch.setattr(evaluate_investigations, "get_validator_settings", lambda: SETTINGS)
    monkeypatch.setattr(evaluate_investigations, "create_inference_provider", lambda _s: model)
    return model


def test_the_command_writes_each_selected_run_and_the_summary_as_json_lines(
    monkeypatch: pytest.MonkeyPatch,
    command: ScriptedValidatorModel,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_investigations.py", "validate-cases", "--repetitions", "1", "--case", "CONTROL"],
    )

    assert evaluate_investigations.main() == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line.get("case") for line in lines] == ["CONTROL", None]
    assert lines[0]["verdict"] == "accept"
    assert lines[1]["summary"]["CONTROL"]["as_expected"] == 1
    assert len(command.requests) == 1


def test_the_command_refuses_an_unknown_case_before_any_request(
    monkeypatch: pytest.MonkeyPatch,
    command: ScriptedValidatorModel,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["evaluate_investigations.py", "validate-cases", "--case", "Q9"]
    )

    assert evaluate_investigations.main() == 1

    assert "Unknown validator cases: Q9." in capsys.readouterr().err
    assert command.requests == []
