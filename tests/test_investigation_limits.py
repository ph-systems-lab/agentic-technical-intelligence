from datetime import UTC, datetime, timedelta

import pytest

from agentic_technical_intelligence.investigations.limits import (
    DEFAULT_MAX_ASSESSMENT_SECONDS,
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_DURATION_SECONDS,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_TOOL_CALLS,
    InvestigationLimits,
    get_investigation_limits,
)

ENV_VARS = (
    "INVESTIGATION_MAX_STEPS",
    "INVESTIGATION_MAX_TOOL_CALLS",
    "INVESTIGATION_MAX_DURATION_SECONDS",
    "INVESTIGATION_MAX_CONTEXT_TOKENS",
    "INVESTIGATION_MAX_ASSESSMENT_SECONDS",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_apply_when_unset() -> None:
    limits = get_investigation_limits()

    assert (limits.max_steps, limits.max_tool_calls, limits.max_duration_seconds) == (
        DEFAULT_MAX_STEPS,
        DEFAULT_MAX_TOOL_CALLS,
        DEFAULT_MAX_DURATION_SECONDS,
    )
    assert limits.max_context_tokens == DEFAULT_MAX_CONTEXT_TOKENS
    assert limits.max_assessment_seconds == DEFAULT_MAX_ASSESSMENT_SECONDS == 600


def test_limits_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INVESTIGATION_MAX_STEPS", "12")
    monkeypatch.setenv("INVESTIGATION_MAX_TOOL_CALLS", "6")
    monkeypatch.setenv("INVESTIGATION_MAX_DURATION_SECONDS", "90.5")
    monkeypatch.setenv("INVESTIGATION_MAX_CONTEXT_TOKENS", "4096")
    monkeypatch.setenv("INVESTIGATION_MAX_ASSESSMENT_SECONDS", "45.5")

    limits = get_investigation_limits()

    assert (limits.max_steps, limits.max_tool_calls, limits.max_duration_seconds) == (12, 6, 90.5)
    assert limits.max_context_tokens == 4096
    assert limits.max_assessment_seconds == 45.5


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("INVESTIGATION_MAX_STEPS", "0"),
        ("INVESTIGATION_MAX_STEPS", "many"),
        ("INVESTIGATION_MAX_TOOL_CALLS", "-1"),
        ("INVESTIGATION_MAX_DURATION_SECONDS", "0"),
        ("INVESTIGATION_MAX_DURATION_SECONDS", "inf"),
        ("INVESTIGATION_MAX_DURATION_SECONDS", "nan"),
        ("INVESTIGATION_MAX_CONTEXT_TOKENS", "2999"),
        ("INVESTIGATION_MAX_CONTEXT_TOKENS", "8k"),
        ("INVESTIGATION_MAX_ASSESSMENT_SECONDS", "0"),
        ("INVESTIGATION_MAX_ASSESSMENT_SECONDS", "-5"),
        ("INVESTIGATION_MAX_ASSESSMENT_SECONDS", "inf"),
        ("INVESTIGATION_MAX_ASSESSMENT_SECONDS", "nan"),
        ("INVESTIGATION_MAX_ASSESSMENT_SECONDS", "soon"),
    ],
)
def test_invalid_limits_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError):
        get_investigation_limits()


def test_rejection_limits_must_be_positive() -> None:
    with pytest.raises(ValueError):
        InvestigationLimits(max_rejected_decisions=0)


@pytest.mark.parametrize(
    "name", ["INVESTIGATION_MAX_DURATION_SECONDS", "INVESTIGATION_MAX_ASSESSMENT_SECONDS"]
)
@pytest.mark.parametrize("value", ["1e12", "1e20"])
def test_limits_too_large_for_a_deadline_are_rejected_at_startup(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    # A deadline that far from now is past the largest representable time.
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match="too large for a deadline"):
        get_investigation_limits()


def test_very_large_limits_that_fit_a_deadline_are_accepted() -> None:
    limits = InvestigationLimits(max_duration_seconds=1e10, max_assessment_seconds=1e10)

    # The workflow computes both deadlines from now without overflowing.
    now = datetime.now(UTC)
    assert now + timedelta(seconds=limits.max_duration_seconds) > now
    assert now + timedelta(seconds=limits.max_assessment_seconds) > now
