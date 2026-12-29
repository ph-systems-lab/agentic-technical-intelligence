import asyncio
import json
import logging
import socket
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx2
import pytest
from openinference.semconv.trace import SpanAttributes
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agentic_technical_intelligence.inference.config import (
    GenerationParameters,
    InferenceSettings,
    ValidatorSettings,
)
from agentic_technical_intelligence.inference.openai_compatible import OpenAICompatibleProvider
from agentic_technical_intelligence.inference.tracing import InferenceRole, inference_role
from agentic_technical_intelligence.investigations import tool_execution, validator
from agentic_technical_intelligence.investigations.cancellation import (
    Cancellation,
    InvestigationCanceledError,
)
from agentic_technical_intelligence.investigations.diagnosis import (
    Diagnosis,
    DiagnosisRejectedError,
)
from agentic_technical_intelligence.investigations.semantic_validation import (
    ValidationCase,
    ValidationVerdict,
    Verdict,
    parse_verdict,
)
from agentic_technical_intelligence.investigations.validator import (
    FailureKind,
    ValidationFailure,
    run_validator,
)

CUSTOMER_ID = "00000000-0000-0000-0000-00000000c001"
EVIDENCE_ID = "00000000-0000-0000-0000-0000000000e1"
INVESTIGATION_ID = uuid.UUID(int=1)
PROBLEM = "Exports fail for Acme."
FEEDBACK = "The Acme key is still valid."
API_KEY = "sk-validator"

# What the model server does with each request, in order.
Step = Callable[[httpx2.Request], Any]


def _case(**overrides: Any) -> ValidationCase:
    evidence = {
        "id": EVIDENCE_ID,
        "source": "mcp:get_api_authentication_diagnostics",
        "summary": "Result.",
        "outcome": "observed",
        "data": {"customer_id": CUSTOMER_ID, "status": "expired"},
    }
    diagnosis = {
        "confidence": "moderate",
        "root_cause": {"statement": "The key expired.", "evidence_ids": [EVIDENCE_ID]},
        "escalation": {"recommended": False},
    }
    values: dict[str, Any] = {
        "customer_id": CUSTOMER_ID,
        "problem_description": PROBLEM,
        "diagnosis": Diagnosis.model_validate(diagnosis),
        "evidence": [evidence],
    }
    return ValidationCase(**{**values, **overrides})


def _settings(
    base_url: str = "https://validator.example.com/v1", timeout_seconds: float = 5
) -> ValidatorSettings:
    return ValidatorSettings(
        InferenceSettings(
            provider="vllm",
            base_url=base_url,
            model="validator-model",
            api_key=API_KEY,
            timeout_seconds=timeout_seconds,
            generation=GenerationParameters(max_tokens=4096),
            allowed_http_hosts=frozenset({"validator"}),
        )
    )


def _answer(verdict: str = "revise_assessment", **overrides: Any) -> str:
    return json.dumps(
        {"verdict": verdict, "feedback": FEEDBACK, "evidence_refs": ["E1"], **overrides}
    )


def _respond(content: Any = None, finish_reason: Any = "stop", **fields: Any) -> Step:
    content = _answer() if content is None else content
    choice = {"message": {"content": content}, "finish_reason": finish_reason}
    return lambda _: httpx2.Response(200, json={"model": "m", "choices": [choice], **fields})


def _status(status: int, body: Any = None) -> Step:
    return lambda _: httpx2.Response(status, json=body or {"error": PROBLEM})


def _raise(error: Exception) -> Step:
    def step(_request: httpx2.Request) -> None:
        raise error

    return step


def _sleep(seconds: float) -> Step:
    return lambda _: asyncio.sleep(seconds)


class Server:
    """A model server, reached through the real inference adapter."""

    def __init__(self, *steps: Step, settings: ValidatorSettings | None = None) -> None:
        self.steps = list(steps)
        self.settings = settings or _settings()
        self.requests: list[httpx2.Request] = []

    async def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        response = self.steps[len(self.requests) - 1](request)
        if asyncio.iscoroutine(response):
            await response
            return httpx2.Response(500)
        return response

    def validate(
        self,
        case: ValidationCase | None = None,
        remaining_seconds: float = 30,
        cancellation: Cancellation | None = None,
    ) -> ValidationVerdict | ValidationFailure:
        return run_validator(
            case or _case(),
            INVESTIGATION_ID,
            cancellation or Cancellation(),
            validator._now() + timedelta(seconds=remaining_seconds),
            self.settings,
            OpenAICompatibleProvider(self.settings.inference, httpx2.MockTransport(self._handle)),
        )


ACCEPTED = ValidationVerdict(Verdict.ACCEPT, FEEDBACK, [EVIDENCE_ID])


@pytest.mark.parametrize("verdict", list(Verdict))
def test_returns_the_verdict_after_one_request(verdict: Verdict) -> None:
    server = Server(_respond(_answer(verdict)))

    assert server.validate() == ValidationVerdict(verdict, FEEDBACK, [EVIDENCE_ID])
    [request] = server.requests
    payload = json.loads(request.content)
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert (payload["model"], payload["max_completion_tokens"]) == ("validator-model", 4096)
    assert "max_tokens" not in payload
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]


def test_finish_reason_is_optional() -> None:
    assert Server(_respond(_answer("accept"), None)).validate() == ACCEPTED


RECOVERABLE: dict[str, tuple[Step, FailureKind]] = {
    "connection": (_raise(httpx2.ConnectError("refused")), FailureKind.UNAVAILABLE),
    "server-error": (_status(503), FailureKind.UNAVAILABLE),
    "rate-limit": (_status(429), FailureKind.UNAVAILABLE),
    "timeout": (_raise(httpx2.ReadTimeout("slow")), FailureKind.TIMEOUT),
    "not-a-verdict": (_respond("I accept."), FailureKind.MALFORMED_RESPONSE),
    "unknown-reference": (
        _respond(_answer("accept", evidence_refs=["E2"])),
        FailureKind.MALFORMED_RESPONSE,
    ),
    "no-content": (_respond(" "), FailureKind.MALFORMED_RESPONSE),
    "not-json": (lambda _: httpx2.Response(200, text="<html>"), FailureKind.MALFORMED_RESPONSE),
    "nested-json": (
        lambda _: httpx2.Response(200, content=b"[" * 200_000),
        FailureKind.MALFORMED_RESPONSE,
    ),
    "undecodable": (_raise(httpx2.DecodingError("bad gzip")), FailureKind.MALFORMED_RESPONSE),
    # A malformed finish reason is not an absent one.
    "finish-list": (_respond(_answer("accept"), ["length"]), FailureKind.MALFORMED_RESPONSE),
    "finish-object": (_respond(_answer("accept"), {"a": 1}), FailureKind.MALFORMED_RESPONSE),
    "finish-false": (_respond(_answer("accept"), False), FailureKind.MALFORMED_RESPONSE),
    "finish-empty": (_respond(_answer("accept"), ""), FailureKind.MALFORMED_RESPONSE),
    # Without a reported token limit, it is unknown why the response is empty or incomplete.
    "empty-unreported": (_respond(" ", None), FailureKind.MALFORMED_RESPONSE),
    "incomplete-unreported": (
        _respond(_answer("accept")[:-1], None),
        FailureKind.MALFORMED_RESPONSE,
    ),
    "filtered": (_respond(_answer("accept"), "content_filter"), FailureKind.MALFORMED_RESPONSE),
}


@pytest.mark.parametrize(("step", "kind"), RECOVERABLE.values(), ids=RECOVERABLE)
def test_recoverable_failure_is_retried_once(step: Step, kind: FailureKind) -> None:
    recovered = Server(step, _respond(_answer("accept")))
    assert recovered.validate() == ACCEPTED
    first, second = recovered.requests
    assert first.content == second.content

    # A third request would fail the test: the server has no step for it.
    failed = Server(step, step)
    outcome = failed.validate()
    assert isinstance(outcome, ValidationFailure)
    assert outcome.kind is kind
    assert len(failed.requests) == 2


@pytest.mark.parametrize("capture", ["true", "false"])
@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (" ", "token limit reached before any text content"),
        (_answer("accept")[:20], "token limit reached during the answer"),
        # No verdict, even if what arrived is a complete acceptance.
        (_answer("accept"), "token limit reached during the answer"),
    ],
    ids=["reasoning", "partial-verdict", "complete-verdict"],
)
def test_reported_token_limit_is_a_failure_without_a_retry(
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: InMemorySpanExporter,
    content: str,
    reason: str,
    capture: str,
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", capture)
    server = Server(_respond(content, "length"), _respond(_answer("accept")))

    assert server.validate() == ValidationFailure(FailureKind.OUTPUT_LIMIT, reason)

    assert len(server.requests) == 1
    span = _spans(span_exporter)["semantic_validation"]
    assert span.status.description == f"output_limit: {reason}"
    assert _validation_span(span_exporter)["validation.failure"] == "output_limit"
    request_attributes = _spans(span_exporter)["chat_completion"].attributes or {}
    assert request_attributes["llm.finish_reason"] == "length"
    if capture == "false":
        assert FEEDBACK not in _recorded(span_exporter)
        assert PROBLEM not in _recorded(span_exporter)


@pytest.mark.parametrize("fields", [{"model": None}, {"usage": ["x"]}], ids=["model", "usage"])
def test_token_limit_in_an_invalid_completion_is_not_retried(fields: dict[str, Any]) -> None:
    server = Server(_respond(_answer("accept"), "length", **fields), _respond(_answer("accept")))

    outcome = server.validate()

    assert isinstance(outcome, ValidationFailure)
    assert outcome.kind is FailureKind.OUTPUT_LIMIT
    assert len(server.requests) == 1


def test_different_failures_share_the_single_retry() -> None:
    server = Server(_status(503), _respond("no"), _respond(_answer("accept")))

    outcome = server.validate()

    assert isinstance(outcome, ValidationFailure)
    assert outcome.kind is FailureKind.MALFORMED_RESPONSE
    assert len(server.requests) == 2


OVERFLOW = {"error": {"code": "context_length_exceeded", "message": PROBLEM}}


@pytest.mark.parametrize(
    ("step", "kind"),
    [
        (_status(400, OVERFLOW), FailureKind.CONTEXT_OVERFLOW),
        (_status(400), FailureKind.CONFIGURATION),
        (_status(401), FailureKind.CONFIGURATION),
        (_status(404), FailureKind.CONFIGURATION),
    ],
    ids=["overflow", "rejected", "unauthorized", "no-model"],
)
def test_permanent_failure_is_not_retried(step: Step, kind: FailureKind) -> None:
    server = Server(step)

    outcome = server.validate()

    assert isinstance(outcome, ValidationFailure)
    assert outcome.kind is kind
    assert len(server.requests) == 1


# DNS failures and refused destinations

RESOLVER_DETAIL = "resolver detail"


@pytest.mark.parametrize(
    ("resolved", "kind", "lookups"),
    [
        (socket.gaierror(socket.EAI_AGAIN, RESOLVER_DETAIL), FailureKind.UNAVAILABLE, 2),
        (socket.gaierror(socket.EAI_NONAME, RESOLVER_DETAIL), FailureKind.UNAVAILABLE, 1),
        (["8.8.8.8"], FailureKind.CONFIGURATION, 1),
    ],
    ids=["temporary", "unknown-host", "refused"],
)
def test_dns_failure_is_distinct_from_a_refused_destination(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
    resolved: Any,
    kind: FailureKind,
    lookups: int,
) -> None:
    calls = []

    async def resolve(host: str, _port: int) -> list[str]:
        calls.append(host)
        if isinstance(resolved, Exception):
            raise resolved
        return resolved

    monkeypatch.setattr(tool_execution, "_resolve", resolve)
    server = Server(settings=_settings("http://validator:8000/v1"))

    outcome = server.validate()

    assert isinstance(outcome, ValidationFailure)
    assert outcome.kind is kind
    assert ("resolved" in outcome.reason) is (kind is FailureKind.UNAVAILABLE)
    assert len(calls) == lookups
    assert server.requests == []
    assert RESOLVER_DETAIL not in caplog.text + outcome.reason + _recorded(span_exporter)


def test_recovers_from_a_temporary_dns_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    results: list[Any] = [socket.gaierror(socket.EAI_AGAIN, "again"), ["10.0.0.5"]]

    async def resolve(_host: str, _port: int) -> list[str]:
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(tool_execution, "_resolve", resolve)

    server = Server(_respond(_answer("accept")), settings=_settings("http://validator:8000/v1"))
    assert server.validate() == ACCEPTED


# Failures before any request


def test_invalid_configuration_is_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_MODEL", "m")
    monkeypatch.setenv("VALIDATOR_MAX_TOKENS", "many")

    outcome = run_validator(
        _case(), INVESTIGATION_ID, Cancellation(), datetime.now(UTC) + timedelta(seconds=30)
    )

    assert outcome == ValidationFailure(
        FailureKind.CONFIGURATION, "VALIDATOR_MAX_TOKENS must be an integer."
    )


@pytest.mark.parametrize(
    ("overrides", "kind"),
    [
        ({"problem_description": "x" * 30_000}, FailureKind.CONTEXT_OVERFLOW),
        ({"problem_description": ""}, FailureKind.INVALID_INPUT),
        ({"customer_context": {"customer_id": str(uuid.UUID(int=2))}}, FailureKind.INVALID_INPUT),
    ],
)
def test_unusable_case_fails_without_a_request(
    overrides: dict[str, Any], kind: FailureKind
) -> None:
    server = Server()

    outcome = server.validate(_case(**overrides))

    assert isinstance(outcome, ValidationFailure)
    assert outcome.kind is kind
    assert server.requests == []


def test_deterministic_rejection_is_not_a_validator_outcome(
    span_exporter: InMemorySpanExporter,
) -> None:
    server = Server()

    with pytest.raises(DiagnosisRejectedError):
        server.validate(_case(evidence=[]))

    assert server.requests == []
    assert _validation_span(span_exporter)["validation.outcome"] == "candidate_rejected"


# Time and cancellation


@pytest.mark.parametrize("remaining", [0, -1])
def test_no_remaining_time_sends_nothing(remaining: float) -> None:
    server = Server()

    outcome = server.validate(remaining_seconds=remaining)

    assert isinstance(outcome, ValidationFailure)
    assert outcome.kind is FailureKind.TIMEOUT
    assert server.requests == []


def test_remaining_time_bounds_a_request_and_prevents_a_retry() -> None:
    server = Server(_sleep(10))
    started = time.monotonic()

    outcome = server.validate(remaining_seconds=0.3)

    assert time.monotonic() - started < 2
    assert isinstance(outcome, ValidationFailure)
    assert outcome.kind is FailureKind.TIMEOUT
    assert len(server.requests) == 1


def test_remaining_time_covers_both_attempts() -> None:
    # The first request uses up its own timeout; the retry gets only the time that is left.
    server = Server(_sleep(10), _sleep(10), settings=_settings(timeout_seconds=1))
    started = time.monotonic()

    outcome = server.validate(remaining_seconds=1.3)

    assert time.monotonic() - started < 1.9
    assert isinstance(outcome, ValidationFailure)
    assert outcome.reason == "the remaining time ran out"
    assert len(server.requests) == 2


def test_cancellation_interrupts_the_request(span_exporter: InMemorySpanExporter) -> None:
    server = Server(_sleep(10))
    started = time.monotonic()
    cancellation = Cancellation({"worker shutdown": lambda: bool(server.requests)})

    with pytest.raises(InvestigationCanceledError):
        server.validate(cancellation=cancellation)

    assert time.monotonic() - started < 2
    assert len(server.requests) == 1
    assert _validation_span(span_exporter)["validation.outcome"] == "canceled"


def test_cancellation_at_request_completion_prevents_a_verdict(
    span_exporter: InMemorySpanExporter,
) -> None:
    # The response arrives before cancellation is next checked, while the request is awaited.
    server = Server(_respond(_answer("accept")))
    cancellation = Cancellation({"lease lost": lambda: bool(server.requests)})

    with pytest.raises(InvestigationCanceledError):
        server.validate(cancellation=cancellation)

    attributes = _validation_span(span_exporter)
    assert attributes["validation.outcome"] == "canceled"
    assert SpanAttributes.OUTPUT_VALUE not in attributes


class _ControlledClock:
    """The validator's clock: fixed until a test moves it."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _deadline_passes_while_parsing(monkeypatch: pytest.MonkeyPatch, remaining: float) -> None:
    """Make the validator's clock pass its deadline while it parses the response."""
    clock = _ControlledClock()
    # Only the validator module's clock: the event loop's timers keep real time.
    monkeypatch.setattr(validator, "_now", clock)

    def parse_after_deadline(content: str, handles: dict[str, str]) -> ValidationVerdict:
        clock.advance(remaining + 1)
        return parse_verdict(content, handles)

    monkeypatch.setattr(validator, "parse_verdict", parse_after_deadline)


@pytest.mark.parametrize("verdict", ["revise_assessment", "investigate_further"])
def test_rejection_parsed_at_the_deadline_is_kept(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter, verdict: str
) -> None:
    _deadline_passes_while_parsing(monkeypatch, remaining=30)
    server = Server(_respond(_answer(verdict)), _respond(_answer("accept")))

    outcome = server.validate(remaining_seconds=30)

    # A rejection is never turned into a failure that would let the candidate be published.
    assert isinstance(outcome, ValidationVerdict)
    assert outcome.verdict == verdict
    assert len(server.requests) == 1
    assert _validation_span(span_exporter)["validation.outcome"] == verdict


def test_acceptance_parsed_after_the_deadline_is_a_timeout(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    _deadline_passes_while_parsing(monkeypatch, remaining=30)
    server = Server(_respond(_answer("accept")), _respond(_answer("accept")))

    outcome = server.validate(remaining_seconds=30)

    assert outcome == ValidationFailure(FailureKind.TIMEOUT, "the remaining time ran out")
    assert len(server.requests) == 1
    assert _validation_span(span_exporter)["validation.failure"] == "timeout"


def test_deadline_passed_during_parsing_prevents_a_verdict(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    def slow_parse(content: str, handles: dict[str, str]) -> ValidationVerdict:
        time.sleep(1.1)
        return parse_verdict(content, handles)

    monkeypatch.setattr(validator, "parse_verdict", slow_parse)
    server = Server(_respond(_answer("accept")))

    outcome = server.validate(remaining_seconds=1)

    assert outcome == ValidationFailure(FailureKind.TIMEOUT, "the remaining time ran out")
    assert len(server.requests) == 1
    assert _validation_span(span_exporter)["validation.failure"] == "timeout"


def _time_passes_before_dispatch(
    monkeypatch: pytest.MonkeyPatch, seconds: float, attempt: int = 1
) -> None:
    """Advance the validator's clock after the given attempt has checked the remaining time.

    The clock moves when the attempt enters its inference role, which is after
    the retry loop's check of the remaining time and before the request is sent.
    """
    clock = _ControlledClock()
    monkeypatch.setattr(validator, "_now", clock)
    entered = 0

    @contextmanager
    def role_entered_late(role: InferenceRole) -> Iterator[None]:
        nonlocal entered
        entered += 1
        if entered == attempt:
            clock.advance(seconds)
        with inference_role(role):
            yield

    monkeypatch.setattr(validator, "inference_role", role_entered_late)


def _chat_completions(exporter: InMemorySpanExporter) -> int:
    return sum(span.name == "chat_completion" for span in exporter.get_finished_spans())


def test_deadline_passed_before_the_first_request_is_sent_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    _time_passes_before_dispatch(monkeypatch, seconds=31)
    server = Server(_respond(_answer("accept")))

    outcome = server.validate(remaining_seconds=30)

    assert outcome == ValidationFailure(FailureKind.TIMEOUT, "the remaining time ran out")
    assert server.requests == []
    assert _validation_span(span_exporter)["validation.attempts"] == 0
    assert _chat_completions(span_exporter) == 0


def test_deadline_passed_before_the_retry_is_sent_sends_no_retry(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    _time_passes_before_dispatch(monkeypatch, seconds=31, attempt=2)
    server = Server(_status(503), _respond(_answer("accept")))

    outcome = server.validate(remaining_seconds=30)

    assert outcome == ValidationFailure(FailureKind.TIMEOUT, "the remaining time ran out")
    assert len(server.requests) == 1
    assert _validation_span(span_exporter)["validation.attempts"] == 1
    assert _chat_completions(span_exporter) == 1


def test_request_is_bounded_by_the_time_left_when_it_is_sent(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    # 29.7 of the 30 seconds pass before dispatch, so the request may take only 0.3 seconds.
    _time_passes_before_dispatch(monkeypatch, seconds=29.7)
    server = Server(_sleep(10), _respond(_answer("accept")))
    started = time.monotonic()

    outcome = server.validate(remaining_seconds=30)

    assert time.monotonic() - started < 2
    assert outcome == ValidationFailure(FailureKind.TIMEOUT, "the remaining time ran out")
    assert len(server.requests) == 1
    assert _validation_span(span_exporter)["validation.attempts"] == 1
    assert _chat_completions(span_exporter) == 1


def test_cancellation_prevents_the_first_request_and_a_retry() -> None:
    unsent = Server()
    with pytest.raises(InvestigationCanceledError):
        unsent.validate(cancellation=Cancellation({"lease lost": lambda: True}))
    assert unsent.requests == []

    failed = Server(_status(503))
    with pytest.raises(InvestigationCanceledError):
        failed.validate(cancellation=Cancellation({"lease lost": lambda: bool(failed.requests)}))
    assert len(failed.requests) == 1


# Logs and traces


def _recorded(exporter: InMemorySpanExporter) -> str:
    """Return everything the recorded spans contain."""
    return " ".join(span.to_json() for span in exporter.get_finished_spans())


def test_requests_are_attributed_to_the_validation_role(
    span_exporter: InMemorySpanExporter,
) -> None:
    server = Server(_respond("not json"), _respond(_answer("accept")))

    assert isinstance(server.validate(), ValidationVerdict)

    requests = [s for s in span_exporter.get_finished_spans() if s.name == "chat_completion"]
    assert [(s.attributes or {})["inference.role"] for s in requests] == ["validation"] * 2


def _spans(exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    return {span.name: span for span in exporter.get_finished_spans()}


def _validation_span(exporter: InMemorySpanExporter) -> dict[str, Any]:
    return dict(_spans(exporter)["semantic_validation"].attributes or {})


@pytest.mark.parametrize("capture", [True, False])
def test_traces_the_verdict_with_content_only_if_captured(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
    capture: bool,
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", str(capture).lower())
    caplog.set_level(logging.DEBUG)

    Server(_status(503), _respond()).validate()

    attributes = _validation_span(span_exporter)
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "GUARDRAIL"
    assert attributes["validation.outcome"] == "revise_assessment"
    assert attributes["validation.attempts"] == 2
    assert attributes["validation.evidence_references"] == 1
    assert attributes["validation.estimated_input_tokens"] > 0
    assert (attributes[SpanAttributes.OUTPUT_VALUE] == FEEDBACK) is capture
    spans = _spans(span_exporter)
    parent = spans["chat_completion"].parent
    context = spans["semantic_validation"].context
    assert parent is not None and context is not None
    assert parent.span_id == context.span_id
    recorded = _recorded(span_exporter)
    assert (PROBLEM in recorded) is capture
    assert (FEEDBACK in recorded) is capture
    assert API_KEY not in recorded
    assert f"investigation_id={INVESTIGATION_ID} verdict=revise_assessment" in caplog.text
    for content in (PROBLEM, FEEDBACK, API_KEY):
        assert content not in caplog.text


def test_failure_is_traced_and_logged_without_content(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "false")
    caplog.set_level(logging.DEBUG)

    Server(_respond(FEEDBACK), _respond(FEEDBACK)).validate()

    span = _spans(span_exporter)["semantic_validation"]
    attributes = _validation_span(span_exporter)
    assert span.status.status_code is StatusCode.ERROR
    assert attributes["validation.outcome"] == "failed"
    assert attributes["validation.failure"] == "malformed_response"
    assert "failure=malformed_response" in caplog.text
    for content in (PROBLEM, FEEDBACK):
        assert content not in _recorded(span_exporter) + caplog.text
