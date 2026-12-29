import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from evaluation_datasets import dataset_examples, load_ground_truth
from evaluation_judgments import (
    CRITERIA,
    JUDGMENT_NAMES,
    MAX_EVIDENCE_CHARS,
    NOT_CONFIGURED,
    PROMPT_VERSION,
    Judge,
    build_judgments,
    evaluator_settings,
    evidence_lines,
    judge,
    prompt_sha256,
    root_cause_request,
    sufficiency_request,
    system_prompt,
)
from evaluation_runs import (
    EvaluationRefusedError,
    evaluate_experiment,
    experiment_evaluators,
)
from evaluation_scores import EVALUATOR_NAMES
from phoenix.client.resources.experiments.types import AnnotatorKind

from agentic_technical_intelligence.inference.config import InferenceSettings
from agentic_technical_intelligence.inference.provider import (
    ChatMessage,
    InferenceResult,
    InferenceUnavailableError,
)

EXPECTED = {
    e["input"]["scenario_id"]: e["output"]
    for split in ("development", "held_out")
    for e in dataset_examples(load_ground_truth(), split)
}
PROBLEM = "Exports return HTTP 401."
SETTINGS = InferenceSettings(
    provider="openai_compatible",
    base_url="https://judge.example.com/v1",
    model="judge-model",
    api_key="sk-judge-secret",
)
DIAGNOSIS = {
    "confidence": "moderate",
    "root_cause": {"statement": "The export key is revoked.", "evidence_ids": ["e1"]},
    "verified_facts": [],
    "hypotheses": [],
    "limitations": ["The customer's job configuration was not inspected."],
    "next_steps": [],
    "escalation": {"recommended": False, "reason": None},
}


class FakeProvider:
    """Answers with ``answers`` in turn and records each request."""

    def __init__(self, *answers: str, error: Exception | None = None) -> None:
        self.answers = list(answers)
        self.error = error
        self.requests: list[Sequence[ChatMessage]] = []

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        self.requests.append(messages)
        if self.error is not None:
            raise self.error
        return InferenceResult(content=self.answers.pop(0), model="judge-model-served")


def _answer(label: str, explanation: str = "Matches the reference.") -> str:
    return json.dumps({"label": label, "explanation": explanation})


def _judge(*answers: str, error: Exception | None = None) -> tuple[Judge, FakeProvider]:
    provider = FakeProvider(*answers, error=error)
    return Judge(SETTINGS, provider), provider


def _output(**changes: Any) -> dict[str, Any]:
    evidence = [
        {"id": "e0", "source": "investigation", "outcome": None, "data": None},
        {
            "id": "e1",
            "source": "mcp:get_api_authentication_diagnostics",
            "outcome": "observed",
            "data": {"generated_at": "2026-11-26T10:00:00Z", "api_keys": [{"status": "revoked"}]},
        },
    ]
    return {"run_status": "finished", "diagnosis": DIAGNOSIS, "evidence": evidence, **changes}


# Configuration


def test_no_evaluator_is_configured_without_a_model() -> None:
    assert evaluator_settings({}) is None


def test_the_evaluator_is_configured_separately_from_the_investigation_model() -> None:
    settings = evaluator_settings(
        {
            "INFERENCE_MODEL": "investigation-model",
            "EVALUATOR_MODEL": "judge-model",
            "EVALUATOR_BASE_URL": "http://127.0.0.1:8002/v1",
            "EVALUATOR_API_KEY": "sk-judge",
            "EVALUATOR_TEMPERATURE": "0",
            "EVALUATOR_MAX_TOKENS": "4096",
            "EVALUATOR_TIMEOUT_SECONDS": "300",
        }
    )

    assert settings is not None
    assert (settings.model, settings.provider, settings.api_key) == (
        "judge-model",
        "openai_compatible",
        "sk-judge",
    )
    assert (settings.generation.temperature, settings.generation.max_tokens) == (0.0, 4096)
    assert settings.timeout_seconds == 300.0


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"EVALUATOR_MODEL": "m"}, "EVALUATOR_BASE_URL is required"),
        ({"EVALUATOR_MODEL": "m", "EVALUATOR_BASE_URL": "u", "EVALUATOR_TOP_P": "x"}, "TOP_P"),
        (
            {"EVALUATOR_MODEL": "m", "EVALUATOR_BASE_URL": "u", "EVALUATOR_PROVIDER": "x"},
            "PROVIDER",
        ),
        # Plain HTTP only to loopback or allowed hosts, as for the investigation model.
        ({"EVALUATOR_MODEL": "m", "EVALUATOR_BASE_URL": "http://judge.example.com/v1"}, "HTTPS"),
    ],
)
def test_invalid_evaluator_settings_are_refused(environment: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluator_settings(environment)


# Prompts


def test_each_judgment_has_its_own_versioned_prompt() -> None:
    hashes = {prompt_sha256(name) for name in JUDGMENT_NAMES}

    assert len(hashes) == len(JUDGMENT_NAMES)
    assert '"label"' in system_prompt("evidence_sufficiency")
    assert "appropriately_uncertain" in system_prompt("evidence_sufficiency")
    assert PROMPT_VERSION == "2"


def test_hedging_does_not_make_an_unsupported_claim_appropriately_uncertain() -> None:
    # A moderate diagnosis that links another customer's incident without direct evidence, but
    # acknowledges the gap, was judged appropriately uncertain under prompt version 1.
    criteria = CRITERIA["evidence_sufficiency"]
    uncertain = criteria["labels"]["appropriately_uncertain"]

    assert "hedging" in criteria["task"]
    assert "do not make up for" in criteria["task"]
    assert "A moderate or high confidence is never appropriately uncertain" in uncertain
    assert "or explicit uncertainty" not in uncertain
    assert "even if it hedges" in criteria["labels"]["overclaimed"]
    assert "do not make up for" in system_prompt("evidence_sufficiency") + criteria["task"]


def test_root_cause_requests_compare_with_the_reference() -> None:
    request = root_cause_request(PROBLEM, DIAGNOSIS, EXPECTED["SYN-AUTH-001"])

    assert EXPECTED["SYN-AUTH-001"]["expected_outcome"]["root_cause"] in request
    assert "The export key is revoked." in request


def test_sufficiency_requests_hold_the_evidence_but_not_the_reference() -> None:
    expected = EXPECTED["SYN-AUTH-001"]["expected_outcome"]

    request, omitted = sufficiency_request(PROBLEM, DIAGNOSIS, _output()["evidence"])

    assert expected["root_cause"] not in request
    assert expected["limitations"][0] not in request
    assert '"status": "revoked"' in request
    # Fields that change with every call are not evidence.
    assert "generated_at" not in request
    assert omitted == 0


def test_evidence_beyond_the_bound_is_left_out_and_counted() -> None:
    big = {"id": "e9", "source": "mcp:get_import_diagnostics", "outcome": "observed"}
    evidence = [{**big, "id": f"e{i}", "data": {"rows": "x" * 6000}} for i in range(4)]

    lines, omitted = evidence_lines(evidence)

    assert len(lines) <= MAX_EVIDENCE_CHARS
    assert omitted == 2


# Judgments


def test_a_valid_judgment_records_the_evaluator_and_prompt() -> None:
    configured, provider = _judge("<think>Compare.</think>" + _answer("partially_correct"))

    result = judge(configured, "root_cause_correctness", "request")

    assert (result["label"], result["score"]) == ("partially_correct", 0.5)
    assert result["explanation"] == "Matches the reference."
    metadata = result["metadata"]
    assert metadata["evaluator_model"] == "judge-model"
    assert metadata["served_model"] == "judge-model-served"
    assert metadata["evaluator_endpoint"] == "https://judge.example.com"
    assert metadata["prompt_version"] == PROMPT_VERSION
    assert metadata["prompt_sha256"] == prompt_sha256("root_cause_correctness")
    assert "sk-judge-secret" not in json.dumps(result)
    assert provider.requests[0][0].content == system_prompt("root_cause_correctness")


def test_an_invalid_answer_is_asked_again_once() -> None:
    configured, provider = _judge("not json", _answer("supported"))

    result = judge(configured, "evidence_sufficiency", "request")

    assert (result["label"], result["metadata"]["attempts"]) == ("supported", 2)
    assert "not a valid answer" in provider.requests[1][-1].content


@pytest.mark.parametrize(
    "answer", ["not json", _answer("maybe"), json.dumps({"label": "correct"}), "[1]"]
)
def test_invalid_answers_twice_are_unavailable(answer: str) -> None:
    configured, _ = _judge(answer, answer)

    result = judge(configured, "root_cause_correctness", "request")

    assert (result["label"], result["score"]) == ("unavailable", None)
    assert result["metadata"]["evaluator_model"] == "judge-model"


@pytest.mark.parametrize("label", [[], ["correct"], {}, {"label": "correct"}, 1, None])
def test_a_label_of_another_type_is_asked_again(label: Any) -> None:
    wrong = json.dumps({"label": label, "explanation": "wrong type"})
    configured, provider = _judge(wrong, _answer("correct"))

    result = judge(configured, "root_cause_correctness", "request")

    assert (result["label"], result["metadata"]["attempts"]) == ("correct", 2)
    assert len(provider.requests) == 2


@pytest.mark.parametrize("label", [[], {"label": "correct"}])
def test_a_label_of_another_type_twice_is_unavailable(label: Any) -> None:
    wrong = json.dumps({"label": label, "explanation": "wrong type"})
    configured, provider = _judge(wrong, wrong)

    result = judge(configured, "root_cause_correctness", "request")

    assert (result["label"], result["score"]) == ("unavailable", None)
    assert len(provider.requests) == 2


def test_an_inference_failure_raises_so_the_publication_fails() -> None:
    configured, _ = _judge(error=InferenceUnavailableError("connection refused"))

    with pytest.raises(InferenceUnavailableError):
        judge(configured, "limitations_quality", "request")


@pytest.mark.parametrize(
    ("label", "score"),
    [
        ("supported", 1.0),
        ("appropriately_uncertain", 1.0),
        ("overclaimed", 0.0),
        ("underclaimed", 0.0),
    ],
)
def test_sufficiency_scores_appropriate_uncertainty_as_appropriate(
    label: str, score: float
) -> None:
    configured, _ = _judge(_answer(label))

    assert judge(configured, "evidence_sufficiency", "request")["score"] == score


# Evaluators


def _call(evaluator: Any, output: Any) -> dict[str, Any]:
    arguments = {
        "output": output,
        "input": {"problem_description": PROBLEM},
        "expected": EXPECTED["SYN-AUTH-001"],
    }
    names = evaluator.__code__.co_varnames[: evaluator.__code__.co_argcount]
    return evaluator(**{name: arguments[name] for name in names})


def test_without_an_evaluator_every_judgment_is_unavailable() -> None:
    for evaluator in build_judgments(None).values():
        result = _call(evaluator, _output())
        assert result == {"label": "unavailable", "score": None, "explanation": NOT_CONFIGURED}


@pytest.mark.parametrize(
    "output",
    [
        None,
        _output(run_status="timed_out"),
        _output(diagnosis=None),
    ],
)
def test_runs_without_a_finished_diagnosis_are_not_judged(output: Any) -> None:
    configured, provider = _judge()

    for evaluator in build_judgments(configured).values():
        assert _call(evaluator, output)["label"] == "unavailable"
    assert provider.requests == []


def test_each_judgment_sends_its_own_request() -> None:
    configured, provider = _judge(
        _answer("correct"), _answer("adequate"), _answer("appropriately_uncertain")
    )

    results = {name: _call(e, _output()) for name, e in build_judgments(configured).items()}

    assert {n: r["label"] for n, r in results.items()} == {
        "root_cause_correctness": "correct",
        "limitations_quality": "adequate",
        "evidence_sufficiency": "appropriately_uncertain",
    }
    assert results["evidence_sufficiency"]["metadata"]["evidence_omitted"] == 0
    assert [r[0].content for r in provider.requests] == [system_prompt(n) for n in JUDGMENT_NAMES]


ANCHOR, TOLERANCE = datetime(2026, 11, 26, tzinfo=UTC), timedelta(0)


def test_the_published_evaluations_and_their_kinds() -> None:
    every = experiment_evaluators(ANCHOR, TOLERANCE, SETTINGS)
    semantic = experiment_evaluators(ANCHOR, TOLERANCE, SETTINGS, "semantic")

    assert tuple(every) == EVALUATOR_NAMES + JUDGMENT_NAMES
    assert tuple(semantic) == JUDGMENT_NAMES
    assert {every[name].kind for name in JUDGMENT_NAMES} == {AnnotatorKind.LLM.value}
    assert tuple(experiment_evaluators(ANCHOR, TOLERANCE, SETTINGS, "deterministic")) == (
        EVALUATOR_NAMES
    )
    with pytest.raises(ValueError, match="evaluations must be one of"):
        experiment_evaluators(ANCHOR, TOLERANCE, None, "some")


def test_without_an_evaluator_only_the_deterministic_evaluations_are_published() -> None:
    assert tuple(experiment_evaluators(ANCHOR, TOLERANCE, None)) == EVALUATOR_NAMES
    with pytest.raises(EvaluationRefusedError, match="need an evaluator model"):
        experiment_evaluators(ANCHOR, TOLERANCE, None, "semantic")


def test_a_new_experiment_without_an_evaluator_records_unavailable_judgments() -> None:
    evaluators = experiment_evaluators(ANCHOR, TOLERANCE, None, new_experiment=True)

    assert tuple(evaluators) == EVALUATOR_NAMES + JUDGMENT_NAMES
    for name in JUDGMENT_NAMES:
        result = evaluators[name].evaluate(
            output=_output(), input={"problem_description": PROBLEM}, expected={}, metadata={}
        )
        assert result["label"] == "unavailable"


class FakeExperiments:
    """A Phoenix experiment whose evaluations are replaced by run and name, as Phoenix does."""

    def __init__(self, evaluations: list[Any]) -> None:
        self.runs = [{"id": "r1", "output": _output(), "error": None}]
        self.stored = {(e.experiment_run_id, e.name): e for e in evaluations}
        self.published: list[str] | None = None

    def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        return {
            "experiment_metadata": {"run": {"synthetic_data_anchor": ANCHOR.isoformat()}},
            "task_runs": self.runs,
            "evaluation_runs": list(self.stored.values()),
        }

    def evaluate_experiment(self, experiment: Any, evaluators: dict, **_: Any) -> dict:
        self.published = list(evaluators)
        computed = [
            SimpleNamespace(
                id=f"ExperimentEvaluation:r1:{name}",
                experiment_run_id="r1",
                name=name,
                start_time=datetime.now(UTC),
                error=None,
                result={"label": "unavailable", "score": None, "explanation": NOT_CONFIGURED},
            )
            for name in evaluators
        ]
        self.stored |= {("r1", e.name): e for e in computed}
        return {"evaluation_runs": [*experiment["evaluation_runs"], *computed]}


def _judged(name: str) -> Any:
    return SimpleNamespace(
        id=f"ExperimentEvaluation:r1:{name}",
        experiment_run_id="r1",
        name=name,
        start_time=ANCHOR,
        error=None,
        result={"label": "correct", "score": 1.0, "explanation": "Judged earlier."},
    )


def test_evaluating_again_without_an_evaluator_keeps_the_earlier_judgments() -> None:
    experiments = FakeExperiments([_judged(name) for name in JUDGMENT_NAMES])
    client: Any = SimpleNamespace(experiments=experiments)

    summary = evaluate_experiment(client, "RXhwZXJpbWVudDo1")

    assert experiments.published == list(EVALUATOR_NAMES)
    assert summary["evaluation_errors"] == []
    for name in JUDGMENT_NAMES:
        assert experiments.stored["r1", name].result["explanation"] == "Judged earlier."


def test_judging_again_without_an_evaluator_is_refused_before_publishing() -> None:
    experiments = FakeExperiments([_judged(name) for name in JUDGMENT_NAMES])
    client: Any = SimpleNamespace(experiments=experiments)

    with pytest.raises(EvaluationRefusedError):
        evaluate_experiment(client, "RXhwZXJpbWVudDo1", None, "semantic")

    assert experiments.published is None
    assert {e.result["label"] for e in experiments.stored.values()} == {"correct"}
