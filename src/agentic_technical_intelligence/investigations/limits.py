"""Application-enforced limits of an investigation's workflow.

The workflow checks these limits itself before every model decision; they do
not depend on the model following instructions. Counters and the start time are
kept in the workflow's checkpointed state, so a recovered job continues with
the budget its investigation has left.
"""

import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

MAX_STEPS_ENV_VAR = "INVESTIGATION_MAX_STEPS"
MAX_TOOL_CALLS_ENV_VAR = "INVESTIGATION_MAX_TOOL_CALLS"
MAX_DURATION_ENV_VAR = "INVESTIGATION_MAX_DURATION_SECONDS"
MAX_CONTEXT_TOKENS_ENV_VAR = "INVESTIGATION_MAX_CONTEXT_TOKENS"
MAX_ASSESSMENT_ENV_VAR = "INVESTIGATION_MAX_ASSESSMENT_SECONDS"

DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_TOOL_CALLS = 5
DEFAULT_MAX_DURATION_SECONDS = 600.0
# Time for the final assessment and its validation, separate from the duration limit, so an
# investigation stopped by its time limit can still be assessed. An upper bound, not a guarantee:
# a typical revision path took about 115 seconds alone and an estimated 320 with six
# investigations sharing a local GPU, but timeouts and retries can use up the allowance first.
DEFAULT_MAX_ASSESSMENT_SECONDS = 600.0
# Estimated tokens of the prompt sent with each model decision. The estimate can undercount
# tokens of JSON-heavy evidence, such as UUIDs and timestamps, and the model's context
# window must also fit its response, including any thinking. Keep the limit at most about
# half of the window: this default suits local models served with a 16k window.
DEFAULT_MAX_CONTEXT_TOKENS = 6000
# Smaller limits cannot fit the instructions, a problem description, and some evidence.
MIN_CONTEXT_TOKENS = 3000
# Consecutive tool calls that add no new evidence before the investigation stops.
DEFAULT_MAX_CALLS_WITHOUT_NEW_EVIDENCE = 2
# Consecutive invalid or rejected model decisions before the investigation stops.
DEFAULT_MAX_REJECTED_DECISIONS = 2


@dataclass(frozen=True)
class InvestigationLimits:
    """Limits of one investigation's workflow.

    Attributes:
        max_steps: Model decisions the workflow may request, including rejected ones.
        max_tool_calls: Tool calls the workflow may execute.
        max_duration_seconds: How long the investigation may run, measured from
            when its workflow first started, across recoveries.
        max_calls_without_new_evidence: Consecutive tool calls without new
            evidence after which the investigation stops.
        max_rejected_decisions: Consecutive invalid or rejected model decisions
            after which the investigation fails.
        max_context_tokens: Estimated tokens the prompt of each model decision
            may contain; see ``context``.
        max_assessment_seconds: How long the final assessment, including its
            validation and revision, may take after the investigation stops.

    Raises:
        ValueError: If a limit is not positive, or the context limit is below
            ``MIN_CONTEXT_TOKENS``.
    """

    max_steps: int = DEFAULT_MAX_STEPS
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS
    max_calls_without_new_evidence: int = DEFAULT_MAX_CALLS_WITHOUT_NEW_EVIDENCE
    max_rejected_decisions: int = DEFAULT_MAX_REJECTED_DECISIONS
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    max_assessment_seconds: float = DEFAULT_MAX_ASSESSMENT_SECONDS

    def __post_init__(self) -> None:
        counts = (
            self.max_steps,
            self.max_tool_calls,
            self.max_calls_without_new_evidence,
            self.max_rejected_decisions,
        )
        if any(count < 1 for count in counts):
            raise ValueError("Investigation step and tool call limits must be at least one.")
        if not (math.isfinite(self.max_duration_seconds) and self.max_duration_seconds > 0):
            raise ValueError("The investigation duration limit must be a positive number.")
        if not (math.isfinite(self.max_assessment_seconds) and self.max_assessment_seconds > 0):
            raise ValueError("The assessment time limit must be a positive number.")
        if not _fits_a_deadline(self.max_duration_seconds):
            raise ValueError("The investigation duration limit is too large for a deadline.")
        if not _fits_a_deadline(self.max_assessment_seconds):
            raise ValueError("The assessment time limit is too large for a deadline.")
        if self.max_context_tokens < MIN_CONTEXT_TOKENS:
            raise ValueError(f"The context limit must be at least {MIN_CONTEXT_TOKENS} tokens.")


def _fits_a_deadline(seconds: float) -> bool:
    """Return whether a deadline that many seconds from now can be represented.

    Deadlines are wall-clock times, so a limit past the largest representable
    time, in the year 9999, would otherwise fail only when an investigation
    computes its deadline.
    """
    try:
        datetime.now(UTC) + timedelta(seconds=seconds)
    except OverflowError:
        return False
    return True


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from None


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from None


def get_investigation_limits() -> InvestigationLimits:
    """Return the investigation limits configured in the environment.

    ``INVESTIGATION_MAX_STEPS`` defaults to 8, ``INVESTIGATION_MAX_TOOL_CALLS``
    to 5, ``INVESTIGATION_MAX_DURATION_SECONDS`` to 600,
    ``INVESTIGATION_MAX_CONTEXT_TOKENS`` to 6000, and
    ``INVESTIGATION_MAX_ASSESSMENT_SECONDS`` to 600.

    Returns:
        The investigation limits.

    Raises:
        ValueError: If a configured value is invalid.
    """
    return InvestigationLimits(
        max_steps=_env_int(MAX_STEPS_ENV_VAR, DEFAULT_MAX_STEPS),
        max_tool_calls=_env_int(MAX_TOOL_CALLS_ENV_VAR, DEFAULT_MAX_TOOL_CALLS),
        max_duration_seconds=_env_float(MAX_DURATION_ENV_VAR, DEFAULT_MAX_DURATION_SECONDS),
        max_context_tokens=_env_int(MAX_CONTEXT_TOKENS_ENV_VAR, DEFAULT_MAX_CONTEXT_TOKENS),
        max_assessment_seconds=_env_float(MAX_ASSESSMENT_ENV_VAR, DEFAULT_MAX_ASSESSMENT_SECONDS),
    )
