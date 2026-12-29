"""Deterministic stand-ins for the inference provider and validator in workflow tests."""

import asyncio
import json
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime

from agentic_technical_intelligence.inference.provider import ChatMessage, InferenceResult
from agentic_technical_intelligence.investigations.cancellation import Cancellation
from agentic_technical_intelligence.investigations.diagnosis import (
    SYSTEM_PROMPT as DIAGNOSIS_PROMPT,
)
from agentic_technical_intelligence.investigations.semantic_validation import (
    SYSTEM_PROMPT as VALIDATION_PROMPT,
)
from agentic_technical_intelligence.investigations.semantic_validation import (
    ValidationCase,
    ValidationVerdict,
    Verdict,
)
from agentic_technical_intelligence.investigations.validator import ValidationFailure

CALL_GET_CUSTOMER = json.dumps({"action": "call_tool", "tool": "get_customer", "arguments": {}})
FINISH = json.dumps({"action": "finish", "reason": "The account information is sufficient."})


ROOT_CAUSE = "The customer's integration uses credentials that the account does not accept."
# The text result of an investigation diagnosed with ``grounded_diagnosis``.
GROUNDED_RESULT = f"Confidence: Moderate. Likely root cause: {ROOT_CAUSE}"
# The text result of an investigation that observed no tool result.
INSUFFICIENT_RESULT = (
    "Confidence: Insufficient evidence. A responsible diagnosis cannot be made from the evidence."
)


def _result(content: str) -> InferenceResult:
    return InferenceResult(content=content, model="test-model", finish_reason="stop")


def is_diagnosis_request(messages: Sequence[ChatMessage]) -> bool:
    """Return whether the request asks for a diagnosis rather than a next step."""
    return messages[0].content == DIAGNOSIS_PROMPT


def observed_evidence_ids(messages: Sequence[ChatMessage]) -> list[str]:
    """Return the IDs of observed tool results shown in a request's evidence."""
    ids: list[str] = []
    for line in messages[-1].content.splitlines():
        if not line.startswith("{"):
            continue
        item = json.loads(line)
        if item.get("outcome") == "observed":
            ids.extend(item["evidence_ids"])
    return ids


def grounded_diagnosis(messages: Sequence[ChatMessage]) -> str:
    """Return a moderate-confidence diagnosis citing the request's observed evidence."""
    cited = observed_evidence_ids(messages)[:1]
    return json.dumps(
        {
            "confidence": "moderate",
            "root_cause": {"statement": ROOT_CAUSE, "evidence_ids": cited},
            "verified_facts": [
                {"statement": "The customer account exists.", "evidence_ids": cited}
            ],
            "hypotheses": [{"statement": "The API key may have expired.", "evidence_ids": []}],
            "limitations": ["API key status was not checked."],
            "next_steps": ["Check the customer's API key status."],
            "escalation": {"recommended": False, "reason": None},
        }
    )


# The diagnosis of an investigation that observed only lookups without a match.
NEGATIVE_LOOKUP_FACT = "No matching import job was found within this customer's accessible records."


def negative_lookup_diagnosis(messages: Sequence[ChatMessage]) -> str:
    """Return an insufficient-evidence diagnosis citing observed lookups without a match."""
    return json.dumps(
        {
            "confidence": "insufficient_evidence",
            "root_cause": None,
            "verified_facts": [
                {"statement": NEGATIVE_LOOKUP_FACT, "evidence_ids": observed_evidence_ids(messages)}
            ],
            "hypotheses": [],
            "limitations": ["The import job identifier may be wrong."],
            "next_steps": ["Confirm the import job identifier with the customer."],
            "escalation": {"recommended": False, "reason": None},
        }
    )


class ScriptedModel:
    """Answers inference requests with scripted responses, in order.

    A response that is an exception is raised instead. The last response
    repeats once the script is exhausted. Diagnosis requests are answered from
    ``diagnoses`` the same way, where ``None`` stands for ``diagnose``'s answer,
    by default ``grounded_diagnosis``.
    """

    def __init__(
        self,
        *responses: str | Exception,
        diagnoses: Sequence[str | Exception | None] = (),
        diagnose: Callable[[Sequence[ChatMessage]], str] = grounded_diagnosis,
    ) -> None:
        self._responses = list(responses)
        self._diagnoses = list(diagnoses)
        self._diagnose = diagnose
        self.requests: list[Sequence[ChatMessage]] = []
        self.diagnosis_requests: list[Sequence[ChatMessage]] = []

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        if is_diagnosis_request(messages):
            self.diagnosis_requests.append(messages)
            count = len(self.diagnosis_requests)
            diagnosis = (
                self._diagnoses[min(count, len(self._diagnoses)) - 1] if self._diagnoses else None
            )
            return _scripted([self._diagnose(messages) if diagnosis is None else diagnosis], 1)
        self.requests.append(messages)
        return _scripted(self._responses, len(self.requests))


def _scripted(responses: list[str | Exception], count: int) -> InferenceResult:
    response = responses[min(count, len(responses)) - 1]
    if isinstance(response, Exception):
        raise response
    return _result(response)


class InvestigatingModel:
    """Calls ``get_customer`` until its evidence is collected, then finishes.

    It decides from the prompt alone, so it answers consistently when a step
    is repeated after recovery. Diagnosis requests are answered with
    ``grounded_diagnosis``.
    """

    def __init__(self) -> None:
        self.requests: list[Sequence[ChatMessage]] = []
        self.diagnosis_requests: list[Sequence[ChatMessage]] = []

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        if is_diagnosis_request(messages):
            self.diagnosis_requests.append(messages)
            return _result(grounded_diagnosis(messages))
        self.requests.append(messages)
        collected = '"source": "mcp:get_customer"' in messages[-1].content
        return _result(FINISH if collected else CALL_GET_CUSTOMER)


class HangingModel:
    """Never answers until canceled, recording that generation started and was canceled."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.canceled = threading.Event()

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        self.started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.canceled.set()
            raise
        raise AssertionError("unreachable")


ACCEPT = ValidationVerdict(Verdict.ACCEPT, "", [])
# A validator's answer accepting the candidate, as a model would write it.
ACCEPT_ANSWER = json.dumps({"verdict": "accept", "feedback": "", "evidence_refs": []})


def is_validation_request(messages: Sequence[ChatMessage]) -> bool:
    """Return whether the request asks the semantic validator for a verdict."""
    return messages[0].content == VALIDATION_PROMPT


class ScriptedValidator:
    """Answers validations with scripted outcomes, in order, recording each case.

    An outcome that is an exception is raised instead. The last outcome repeats
    once the script is exhausted; by default, every candidate is accepted.
    """

    def __init__(self, *outcomes: ValidationVerdict | ValidationFailure | Exception) -> None:
        self._outcomes = list(outcomes) or [ACCEPT]
        self.cases: list[ValidationCase] = []
        self.deadlines: list[datetime] = []

    def __call__(
        self,
        case: ValidationCase,
        _investigation_id: uuid.UUID,
        cancellation: Cancellation,
        deadline: datetime,
    ) -> ValidationVerdict | ValidationFailure:
        cancellation.raise_if_canceled()
        self.cases.append(case)
        self.deadlines.append(deadline)
        outcome = self._outcomes[min(len(self.cases), len(self._outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
