"""Tests of the evaluation command line's exit status."""

import sys
from typing import Any

import evaluate_investigations
import pytest
from evaluation_runs import EvaluationRefusedError

from agentic_technical_intelligence.investigations.limits import InvestigationLimits

# The settings run_experiment receives, by position.
SETTINGS_ARGUMENT = 7


def _summary(complete: bool) -> dict[str, Any]:
    return {
        "experiment_id": "RXhwZXJpbWVudDox",
        "expected_runs": 6,
        "stored_runs": 6 if complete else 5,
        "task_errors": [] if complete else ["ExperimentHaltedError('Not queued')"],
        "run_statuses": {"finished": 6} if complete else {"timed_out": 1},
        "complete": complete,
        "evaluations": 78,
        "evaluation_errors": [],
    }


@pytest.fixture
def run_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace what the run command reads from the environment."""
    monkeypatch.setattr(evaluate_investigations, "get_session_factory", lambda: "sessions")
    monkeypatch.setattr(evaluate_investigations, "get_inference_settings", lambda: "inference")
    monkeypatch.setattr(evaluate_investigations, "get_validator_settings", lambda: "validator")
    monkeypatch.setattr(
        evaluate_investigations, "get_investigation_limits", lambda: InvestigationLimits()
    )
    monkeypatch.setattr(
        sys, "argv", ["evaluate_investigations.py", "run", "--split", "development"]
    )


def _main_with(monkeypatch: pytest.MonkeyPatch, result: Any) -> int:
    def fake_run_experiment(*_args: Any) -> dict[str, Any]:
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(evaluate_investigations, "run_experiment", fake_run_experiment)
    return evaluate_investigations.main()


def test_a_complete_experiment_exits_zero(
    monkeypatch: pytest.MonkeyPatch, run_environment: None
) -> None:
    assert _main_with(monkeypatch, _summary(complete=True)) == 0


def test_an_incomplete_experiment_exits_nonzero_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
    run_environment: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _main_with(monkeypatch, _summary(complete=False)) == 1
    # The command's logging writes to standard error.
    assert "is incomplete: 5/6 runs stored, 1 task errors" in capsys.readouterr().err


def test_a_refused_experiment_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, run_environment: None
) -> None:
    refused = EvaluationRefusedError("Another evaluation experiment is running.")

    assert _main_with(monkeypatch, refused) == 1


@pytest.mark.parametrize("timeout", ["0", "-5", "inf", "nan"])
def test_invalid_timeouts_exit_nonzero_before_running(
    monkeypatch: pytest.MonkeyPatch, run_environment: None, timeout: str
) -> None:
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--case-timeout", timeout])

    assert _main_with(monkeypatch, AssertionError("run_experiment must not be called")) == 1


@pytest.mark.parametrize("concurrency", ["0", "-1"])
def test_a_concurrency_below_one_exits_nonzero_before_running(
    monkeypatch: pytest.MonkeyPatch, run_environment: None, concurrency: str
) -> None:
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--concurrency", concurrency])

    assert _main_with(monkeypatch, AssertionError("run_experiment must not be called")) == 1


@pytest.mark.parametrize(("configured", "recorded"), [("12", 12), ("", None)])
def test_the_configured_worker_count_is_recorded(
    monkeypatch: pytest.MonkeyPatch, run_environment: None, configured: str, recorded: int | None
) -> None:
    monkeypatch.setenv("NUM_WORKERS", configured)
    settings: list[Any] = []

    def fake_run_experiment(*args: Any) -> dict[str, Any]:
        settings.append(args[SETTINGS_ARGUMENT])
        return _summary(complete=True)

    monkeypatch.setattr(evaluate_investigations, "run_experiment", fake_run_experiment)

    assert evaluate_investigations.main() == 0
    assert settings[0].num_workers == recorded


def _recorded_settings(monkeypatch: pytest.MonkeyPatch) -> Any:
    settings: list[Any] = []

    def fake_run_experiment(*args: Any) -> dict[str, Any]:
        settings.append(args[SETTINGS_ARGUMENT])
        return _summary(complete=True)

    monkeypatch.setattr(evaluate_investigations, "run_experiment", fake_run_experiment)
    assert evaluate_investigations.main() == 0
    [recorded] = settings
    return recorded


def test_the_default_case_timeout_lets_the_configured_limits_run_out(
    monkeypatch: pytest.MonkeyPatch, run_environment: None
) -> None:
    limits = InvestigationLimits(max_duration_seconds=300, max_assessment_seconds=900)
    monkeypatch.setattr(evaluate_investigations, "get_investigation_limits", lambda: limits)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--claim-timeout", "60"])

    settings = _recorded_settings(monkeypatch)

    # The claim wait, the evidence collection, the assessment, and the margin.
    assert settings.case_timeout_seconds == 60 + 300 + 900 + 180


def test_the_default_case_timeout_with_the_default_limits_is_1500_seconds(
    monkeypatch: pytest.MonkeyPatch, run_environment: None
) -> None:
    assert _recorded_settings(monkeypatch).case_timeout_seconds == 1500


@pytest.mark.parametrize(("timeout", "warned"), [("900", True), ("1500", False), ("2000", False)])
def test_a_given_case_timeout_is_used_with_a_warning_if_shorter_than_the_limits(
    monkeypatch: pytest.MonkeyPatch,
    run_environment: None,
    capsys: pytest.CaptureFixture[str],
    timeout: str,
    warned: bool,
) -> None:
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--case-timeout", timeout])

    settings = _recorded_settings(monkeypatch)

    assert settings.case_timeout_seconds == float(timeout)
    shorter = "The case timeout is shorter than the investigation limits allow"
    # The command's logging writes to standard error.
    assert (shorter in capsys.readouterr().err) is warned


def test_evaluator_errors_exit_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    run_environment: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    summary = {**_summary(complete=True), "evaluation_errors": ["completion: KeyError('x')"]}

    assert _main_with(monkeypatch, summary) == 1
    assert "1 evaluations failed: completion: KeyError('x')" in capsys.readouterr().err


def _evaluate_with(monkeypatch: pytest.MonkeyPatch, selection: str) -> tuple[int, list[Any]]:
    """Run the ``evaluate`` command with an invalid evaluator configuration."""
    monkeypatch.setenv("EVALUATOR_MODEL", "judge-model")
    monkeypatch.delenv("EVALUATOR_BASE_URL", raising=False)
    evaluators: list[Any] = []

    def fake_evaluate_experiment(_client: Any, _id: str, evaluator: Any, _selection: str) -> dict:
        evaluators.append(evaluator)
        return {"evaluations": 78, "evaluation_errors": []}

    monkeypatch.setattr(evaluate_investigations, "evaluate_experiment", fake_evaluate_experiment)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_investigations.py", "evaluate", "--experiment", "E", "--evaluations", selection],
    )
    return evaluate_investigations.main(), evaluators


def test_a_deterministic_evaluation_ignores_the_evaluator_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _evaluate_with(monkeypatch, "deterministic") == (0, [None])


@pytest.mark.parametrize("selection", ["all", "semantic"])
def test_an_invalid_evaluator_configuration_fails_judgments_before_publishing(
    monkeypatch: pytest.MonkeyPatch, selection: str
) -> None:
    assert _evaluate_with(monkeypatch, selection) == (1, [])
