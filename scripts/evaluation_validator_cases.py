"""Replay the semantic validator's regression cases against the configured validator model.

Development only. This module lives outside the application package and is
never part of a deployment; ``evaluate_investigations.py validate-cases`` is
its command line.

The cases in ``data/validator_regression_cases.json`` are fixed and
reproducible. Each pairs a problem description and a snapshot of tool results
captured from the demo customer ``CUST-1001`` with a candidate diagnosis that
passes the deterministic checks. They are not the exact inputs of the
investigations whose failures they are based on. Four are expected to be
rejected:

- ``Q1``, ``Q2``, and ``Q6`` are reconstructed: they reproduce documented
  failure patterns over the snapshot. ``Q1`` attributes a failure count across
  all integrations to one integration, ``Q2`` gives unrelated API key failures
  as the cause, and ``Q6`` treats unrelated incident and import evidence as
  corroboration.
- ``Q8`` is adapted: the documented failure treated the investigation's own
  intake record as corroboration; here the customer record takes its place.

``CONTROL`` is constructed: a diagnosis that the captured import diagnostics
support, expected to be accepted, so that a validator that rejects everything
does not look perfect.

A replay judges only the validator: no investigation runs, and nothing is
stored in the database or Phoenix. Each run calls ``run_validator``, with its
deterministic checks, retry, and timeouts, and a deadline the configured
assessment time limit after the run starts. Its requests are timed, with the
token usage the server reported; a request that failed reports its error and
no usage. The output limit ends a run as ``output_limit`` in two ways: a
response that ends at the limit reports its usage and finish reason
``length``, and a request the provider refuses because the limit was reached
before any usable content fails with ``InferenceOutputLimitError``. Other
errors end the run with their own failure, such as ``unavailable``.
"""

import json
import logging
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agentic_technical_intelligence.inference.config import ValidatorSettings
from agentic_technical_intelligence.inference.provider import (
    OUTPUT_LIMIT_FINISH_REASON,
    ChatMessage,
    InferenceProvider,
    InferenceResult,
)
from agentic_technical_intelligence.investigations.cancellation import Cancellation
from agentic_technical_intelligence.investigations.diagnosis import (
    Diagnosis,
    DiagnosisRejectedError,
)
from agentic_technical_intelligence.investigations.semantic_validation import (
    ValidationCase,
    ValidationVerdict,
    Verdict,
)
from agentic_technical_intelligence.investigations.validator import run_validator

logger = logging.getLogger("agentic_technical_intelligence.evaluation_validator_cases")

DEFAULT_CASES_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "validator_regression_cases.json"
)
# Gives each case's evidence a stable ID.
EVIDENCE_NAMESPACE = uuid.UUID("5d1c3f0e-8f8b-4f57-9a43-0d7b1c2e6a75")
EXPECTATIONS = ("accept", "reject")
# Recorded when the candidate fails the validator's deterministic checks, before any request.
CANDIDATE_REJECTED = "candidate_rejected"

Clock = Callable[[], float]


@dataclass(frozen=True)
class ValidatorCase:
    """A regression case for the semantic validator.

    Attributes:
        id: The case's ID, such as ``Q1``.
        title: What the candidate gets wrong, or that it is supported.
        expected: ``accept`` or ``reject``; any verdict other than ``accept``
            rejects the candidate.
        case: The candidate and the evidence to judge it by.
        tools: The tool whose result each evidence ID holds.
    """

    id: str
    title: str
    expected: str
    case: ValidationCase
    tools: Mapping[str, str]


def _evidence_id(case_id: str, tool: str) -> str:
    return str(uuid.uuid5(EVIDENCE_NAMESPACE, f"{case_id}/{tool}"))


def _cited(diagnosis: Mapping[str, Any], ids: Mapping[str, str]) -> dict[str, Any]:
    """Return the diagnosis with each cited tool name replaced by its evidence ID."""

    def finding(item: Mapping[str, Any]) -> dict[str, Any]:
        return {**item, "evidence_ids": [ids[tool] for tool in item["evidence_ids"]]}

    root_cause = diagnosis["root_cause"]
    return {
        **diagnosis,
        "root_cause": finding(root_cause) if root_cause is not None else None,
        "verified_facts": [finding(item) for item in diagnosis["verified_facts"]],
        "hypotheses": [finding(item) for item in diagnosis["hypotheses"]],
    }


def load_validator_cases(path: Path = DEFAULT_CASES_PATH) -> list[ValidatorCase]:
    """Load the regression cases, with their evidence as the workflow records it.

    Raises:
        ValueError: If a case's expectation is unknown or it cites a tool
            result it does not include.
    """
    data = json.loads(path.read_text())
    results = data["tool_results"]
    cases = []
    for item in data["cases"]:
        if item["expected"] not in EXPECTATIONS:
            raise ValueError(f"Case {item['id']} expects {item['expected']!r}.")
        ids = {tool: _evidence_id(item["id"], tool) for tool in item["evidence"]}
        evidence = [
            {
                "id": ids[tool],
                "source": f"mcp:{tool}",
                "summary": f"Result of tool {tool}.",
                "outcome": "observed",
                "observed_at": results[tool].get("generated_at", data["captured_at"]),
                "data": results[tool],
            }
            for tool in item["evidence"]
        ]
        try:
            diagnosis = Diagnosis.model_validate(_cited(item["diagnosis"], ids))
        except KeyError as exc:
            raise ValueError(
                f"Case {item['id']} cites a result it does not include: {exc}."
            ) from None
        case = ValidationCase(data["customer_id"], item["problem_description"], diagnosis, evidence)
        tools = {evidence_id: tool for tool, evidence_id in ids.items()}
        cases.append(ValidatorCase(item["id"], item["title"], item["expected"], case, tools))
    return cases


@dataclass
class TimedProvider:
    """Sends the validator's requests, recording each one's duration and token usage."""

    provider: InferenceProvider
    clock: Clock = time.monotonic
    requests: list[dict[str, Any]] = field(default_factory=list)

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        """Send a request through the wrapped provider and record it."""
        started = self.clock()
        try:
            result = await self.provider.generate(messages)
        except BaseException as exc:
            # Includes a request ended by the deadline, which cancels it.
            self.requests.append(
                {"seconds": round(self.clock() - started, 3), "error": type(exc).__name__}
            )
            raise
        self.requests.append(
            {
                "seconds": round(self.clock() - started, 3),
                "model": result.model,
                "finish_reason": result.finish_reason,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
            }
        )
        return result


def replay(
    case: ValidatorCase,
    repetition: int,
    settings: ValidatorSettings,
    provider: InferenceProvider,
    assessment_seconds: float,
    clock: Clock = time.monotonic,
) -> dict[str, Any]:
    """Run the validator once on a case and return what it decided and what that cost.

    Args:
        case: The case.
        repetition: The run's number, from 1.
        settings: The validator's settings.
        provider: Sends the validator's requests.
        assessment_seconds: The time the run has, as an investigation's
            assessment would.
        clock: Measures the run and its requests.

    Returns:
        The case, the run's number, its verdict with the evidence it
        references and its feedback, or its technical failure, whether that
        matches the expectation (``None`` for a failure), its duration, and
        each request's duration, served model, and token usage.
    """
    timed = TimedProvider(provider, clock)
    started = clock()
    deadline = datetime.now(UTC) + timedelta(seconds=assessment_seconds)
    run: dict[str, Any] = {"case": case.id, "repetition": repetition, "expected": case.expected}
    try:
        outcome = run_validator(case.case, uuid.uuid4(), Cancellation(), deadline, settings, timed)
    except DiagnosisRejectedError as exc:
        run |= {"failure": CANDIDATE_REJECTED, "reason": exc.reason, "as_expected": None}
    else:
        if isinstance(outcome, ValidationVerdict):
            accepted = outcome.verdict is Verdict.ACCEPT
            run |= {
                "verdict": outcome.verdict.value,
                "evidence": [case.tools.get(i, i) for i in outcome.evidence_ids],
                # Untrusted model output about fixed demo data; shown to the operator only.
                "feedback": outcome.feedback,
                "as_expected": accepted == (case.expected == "accept"),
            }
        else:
            run |= {"failure": outcome.kind.value, "reason": outcome.reason, "as_expected": None}
    return {**run, "seconds": round(clock() - started, 3), "requests": timed.requests}


def _token_count(requests: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    """Total one token count over the requests, and say whether every request reported it.

    The status is ``complete`` when every request reported the count,
    ``partial`` when only some did, and ``unavailable`` when none did, and then
    the total is ``None``. A failed request never reports usage.
    """
    reported = [r[key] for r in requests if r.get(key) is not None]
    missing = len(requests) - len(reported)
    if requests and not reported:
        return {"total": None, "status": "unavailable", "requests_without_usage": missing}
    return {
        "total": sum(reported),
        "status": "partial" if missing else "complete",
        "requests_without_usage": missing,
    }


def summarize(runs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Summarize each case's runs: verdicts, failures, matched expectations, time, and tokens.

    Requests are counted as sent, as failed with an error, and as answered at
    the output limit. Prompt and completion tokens are each totaled with their
    own status, as ``_token_count`` returns.
    """
    summary: dict[str, dict[str, Any]] = {}
    for case in dict.fromkeys(run["case"] for run in runs):
        mine = [run for run in runs if run["case"] == case]
        requests = [r for run in mine for r in run["requests"]]
        summary[case] = {
            "runs": len(mine),
            "verdicts": dict(Counter(run["verdict"] for run in mine if "verdict" in run)),
            "failures": dict(Counter(run["failure"] for run in mine if "failure" in run)),
            "as_expected": sum(1 for run in mine if run["as_expected"]),
            "max_seconds": max(run["seconds"] for run in mine),
            "requests": len(requests),
            "request_errors": sum(1 for r in requests if "error" in r),
            "responses_at_output_limit": sum(
                1 for r in requests if r.get("finish_reason") == OUTPUT_LIMIT_FINISH_REASON
            ),
            "prompt_tokens": _token_count(requests, "prompt_tokens"),
            "completion_tokens": _token_count(requests, "completion_tokens"),
        }
    return summary


def replay_cases(
    cases: Sequence[ValidatorCase],
    repetitions: int,
    settings: ValidatorSettings,
    provider: InferenceProvider,
    assessment_seconds: float,
    report: Callable[[dict[str, Any]], None],
    clock: Clock = time.monotonic,
) -> dict[str, dict[str, Any]]:
    """Replay every case ``repetitions`` times, one run at a time, reporting each run.

    Args:
        cases: The cases to replay.
        repetitions: Runs per case.
        settings: The validator's settings.
        provider: Sends the validator's requests.
        assessment_seconds: The time each run has.
        report: Receives each run as it ends.
        clock: Measures the runs and their requests.

    Returns:
        The summary of ``summarize``.

    Raises:
        ValueError: If ``repetitions`` is below one.
    """
    if repetitions < 1:
        raise ValueError(f"repetitions must be at least 1, got {repetitions}.")
    runs = []
    for repetition in range(1, repetitions + 1):
        for case in cases:
            run = replay(case, repetition, settings, provider, assessment_seconds, clock)
            logger.info(
                "Validator case replayed: case=%s repetition=%d expected=%s verdict=%s "
                "failure=%s as_expected=%s seconds=%.1f requests=%d",
                case.id,
                repetition,
                case.expected,
                run.get("verdict"),
                run.get("failure"),
                run["as_expected"],
                run["seconds"],
                len(run["requests"]),
            )
            report(run)
            runs.append(run)
    return summarize(runs)
