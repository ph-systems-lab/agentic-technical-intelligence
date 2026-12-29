import asyncio
import json
import logging
import time
from collections.abc import Callable, Coroutine
from typing import Any

import httpx2
import pytest
from openinference.semconv.trace import SpanAttributes
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agentic_technical_intelligence.inference.config import GenerationParameters, InferenceSettings
from agentic_technical_intelligence.inference.factory import (
    configured_inference,
    create_inference_provider,
)
from agentic_technical_intelligence.inference.openai_compatible import OpenAICompatibleProvider
from agentic_technical_intelligence.inference.provider import (
    ChatMessage,
    InferenceContextLengthError,
    InferenceOutputLimitError,
    InferenceRequestRejectedError,
    InferenceResult,
    InferenceTimeoutError,
    InferenceUnavailableError,
    InvalidInferenceResponseError,
    ModelNotAvailableError,
    UntrustedInferenceDestinationError,
)
from agentic_technical_intelligence.inference.tracing import (
    InferenceRole,
    current_inference_role,
    inference_role,
)
from agentic_technical_intelligence.investigations import tool_execution

MODEL = "Qwen/Qwen3-8B-AWQ"
API_KEY = "sk-test-secret"
PROMPT = "Customer Acme reports 401 errors with token tok_secret_123"
COMPLETION = "Likely cause: the API token expired."
MESSAGES = [ChatMessage("system", "You investigate support issues."), ChatMessage("user", PROMPT)]

Handler = Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]

# The test server's host name, allowed for plain HTTP, and the address it resolves to by default.
SERVER_HOST = "vllm"
SERVER_ADDRESS = "172.19.0.5"


@pytest.fixture(autouse=True)
def resolved_addresses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Resolve every host to the returned addresses, which tests may replace."""
    addresses = [SERVER_ADDRESS]

    async def resolve(_host: str, _port: int) -> list[str]:
        return list(addresses)

    monkeypatch.setattr(tool_execution, "_resolve", resolve)
    return addresses


def _settings(**overrides: Any) -> InferenceSettings:
    values: dict[str, Any] = {
        "provider": "vllm",
        "base_url": f"http://{SERVER_HOST}:8000/v1",
        "allowed_http_hosts": frozenset({SERVER_HOST}),
        "model": MODEL,
        "timeout_seconds": 5.0,
    }
    return InferenceSettings(**(values | overrides))


def _completion(content: Any = COMPLETION) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30},
    }


def _respond(status: int = 200, body: Any = None) -> Handler:
    async def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=_completion() if body is None else body)

    return handler


def _generate(handler: Handler, **overrides: Any) -> InferenceResult:
    provider = OpenAICompatibleProvider(_settings(**overrides), httpx2.MockTransport(handler))
    return asyncio.run(provider.generate(MESSAGES))


def test_sends_chat_completion_request() -> None:
    requests: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_completion())

    _generate(
        handler,
        api_key=API_KEY,
        generation=GenerationParameters(temperature=0.1, top_p=0.95, max_tokens=512),
    )

    [request] = requests
    assert request.method == "POST"
    # Sent to the checked address, with the logical Host header.
    assert str(request.url) == f"http://{SERVER_ADDRESS}:8000/v1/chat/completions"
    assert request.headers["Host"] == f"{SERVER_HOST}:8000"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert json.loads(request.content) == {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You investigate support issues."},
            {"role": "user", "content": PROMPT},
        ],
        "stream": False,
        "temperature": 0.1,
        "top_p": 0.95,
        "max_completion_tokens": 512,
    }


def test_omits_unset_generation_parameters_and_api_key() -> None:
    requests: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_completion())

    _generate(handler)

    [request] = requests
    assert "Authorization" not in request.headers
    assert set(json.loads(request.content)) == {"model", "messages", "stream"}


@pytest.mark.parametrize("thinking", [True, False])
def test_sends_thinking_mode_as_chat_template_argument(thinking: bool) -> None:
    requests: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_completion())

    _generate(handler, generation=GenerationParameters(max_tokens=512, thinking=thinking))

    [request] = requests
    payload = json.loads(request.content)
    assert payload["chat_template_kwargs"] == {"enable_thinking": thinking}
    assert payload["max_completion_tokens"] == 512


def test_omits_thinking_mode_for_other_providers() -> None:
    requests: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_completion())

    _generate(
        handler,
        provider="openai_compatible",
        generation=GenerationParameters(temperature=0.2),
    )

    [request] = requests
    assert set(json.loads(request.content)) == {"model", "messages", "stream", "temperature"}


def test_returns_completion() -> None:
    result = _generate(_respond())

    assert result == InferenceResult(
        content=COMPLETION,
        model=MODEL,
        finish_reason="stop",
        prompt_tokens=21,
        completion_tokens=9,
    )


def test_usage_is_optional() -> None:
    body = _completion()
    del body["usage"]
    del body["choices"][0]["finish_reason"]

    result = _generate(_respond(body=body))

    assert result == InferenceResult(content=COMPLETION, model=MODEL)


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (400, InferenceRequestRejectedError),
        (401, InferenceRequestRejectedError),
        (404, ModelNotAvailableError),
        (429, InferenceUnavailableError),
        (500, InferenceUnavailableError),
        (503, InferenceUnavailableError),
    ],
)
def test_error_status_raises(status: int, error: type[Exception]) -> None:
    body = {"error": {"message": f"echo of prompt: {PROMPT}", "code": status}}

    with pytest.raises(error) as raised:
        _generate(_respond(status, body))

    # Exactly this class: none is mistaken for a more specific failure.
    assert type(raised.value) is error
    assert PROMPT not in str(raised.value)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, {"error": {"code": "context_length_exceeded", "message": PROMPT}}),
        (400, {"error": {"code": 400, "type": "exceed_context_size_error", "message": PROMPT}}),
        (
            400,
            {
                "error": {
                    "message": "This model's maximum context length is 16384 tokens. However, "
                    f"your request has 20000 input tokens. {PROMPT}",
                    "code": 400,
                }
            },
        ),
        (
            400,
            {
                "error": {
                    "message": "'max_tokens' or 'max_completion_tokens' is too large: 4096. "
                    "This model's maximum context length is 16384 tokens and your request has "
                    f"15000 input tokens. {PROMPT}",
                }
            },
        ),
        (
            400,
            {
                "object": "error",
                "message": "The decoder prompt (length 20000) is longer than the maximum model "
                f"length of 16384. {PROMPT}",
            },
        ),
        (
            400,
            {
                "error": {
                    "message": "The decoder prompt (length 16384) plus the number of requested "
                    "output tokens (at least 1) is longer than the maximum model length of "
                    f"16384. {PROMPT}",
                }
            },
        ),
        (413, {"error": PROMPT}),
    ],
    ids=[
        "openai-code",
        "llama-cpp-type",
        "vllm-message",
        "vllm-max-tokens",
        "vllm-decoder-prompt",
        "vllm-no-room-for-output",
        "payload-too-large",
    ],
)
def test_context_length_rejection_is_distinguished(
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
    status: int,
    body: dict[str, Any],
) -> None:
    caplog.set_level(logging.DEBUG)

    # Callers that handle any rejected request still handle it, with the same reason.
    with pytest.raises(InferenceRequestRejectedError) as raised:
        _generate(_respond(status, body))

    assert type(raised.value) is InferenceContextLengthError
    assert raised.value.reason == f"request rejected (status {status})"
    assert PROMPT not in caplog.text
    assert PROMPT not in str(_only_span(span_exporter).status.description)


@pytest.mark.parametrize(
    ("status", "error"), [(401, InferenceRequestRejectedError), (503, InferenceUnavailableError)]
)
def test_context_length_is_recognized_only_in_bad_request_responses(
    status: int, error: type[Exception]
) -> None:
    with pytest.raises(error) as raised:
        _generate(_respond(status, {"error": {"code": "context_length_exceeded"}}))

    assert type(raised.value) is error


OVERFLOW_TEXT = "This model's maximum context length is 16384 tokens"


@pytest.mark.parametrize(
    "error",
    [
        {"type": "invalid_request_error", "message": "Invalid role.", "input": OVERFLOW_TEXT},
        {"type": "invalid_request_error", "message": f"Invalid message: {OVERFLOW_TEXT}"},
        {"message": "Invalid role.", "param": "context_length_exceeded"},
        {"code": ["context_length_exceeded"], "type": {}, "message": [OVERFLOW_TEXT]},
        OVERFLOW_TEXT,
        None,
    ],
    ids=["other-field", "within-message", "code-in-other-field", "wrong-types", "text", "null"],
)
def test_echoed_context_length_text_is_not_an_overflow(error: Any) -> None:
    with pytest.raises(InferenceRequestRejectedError) as raised:
        _generate(_respond(400, {"error": error, "echo": OVERFLOW_TEXT}))

    assert type(raised.value) is InferenceRequestRejectedError
    assert raised.value.reason == "request rejected (status 400)"


@pytest.mark.parametrize(
    "content",
    [b"", b"\xff<html>maximum context length</html>", b'["error"]', b"[" * 200_000],
    ids=["empty", "not-json", "not-an-object", "deeply-nested"],
)
def test_unrecognized_error_body_is_a_rejected_request(content: bytes) -> None:
    async def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, content=content)

    with pytest.raises(InferenceRequestRejectedError) as raised:
        _generate(handler)

    assert type(raised.value) is InferenceRequestRejectedError


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": "nope", "model": MODEL},
        _completion(content=None),
        _completion(content=""),
        _completion(content=" \n\t "),
        {"model": MODEL, "choices": [{"message": None}]},
    ],
    ids=[
        "empty",
        "no-choices",
        "malformed-choices",
        "null-content",
        "empty-content",
        "whitespace-content",
        "null-message",
    ],
)
def test_malformed_completion_raises(body: dict[str, Any]) -> None:
    with pytest.raises(InvalidInferenceResponseError):
        _generate(_respond(body=body))


def _finished(finish_reason: Any, message: Any) -> dict[str, Any]:
    body = _completion()
    body["choices"][0] = {"index": 0, "message": message, "finish_reason": finish_reason}
    return body


@pytest.mark.parametrize(
    "message",
    [
        {"content": None, "reasoning": PROMPT},
        {"content": "", "reasoning_content": PROMPT},
        {"content": " \n"},
        {"reasoning": PROMPT},
        None,
    ],
    ids=["null", "empty", "whitespace", "missing", "no-message"],
)
@pytest.mark.parametrize("capture", ["true", "false"])
def test_token_limit_before_any_text_is_reported_as_such(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
    message: Any,
    capture: str,
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", capture)
    caplog.set_level(logging.DEBUG)

    # Callers that handle any unusable response still handle it.
    with pytest.raises(InvalidInferenceResponseError) as raised:
        _generate(_respond(body=_finished("length", message)))

    assert type(raised.value) is InferenceOutputLimitError
    span = _only_span(span_exporter)
    attributes = span.attributes or {}
    assert attributes["error.type"] == "InferenceOutputLimitError"
    assert attributes["llm.finish_reason"] == "length"
    description = "InferenceOutputLimitError: token limit reached before any text content"
    assert span.status.description == description
    assert PROMPT not in caplog.text
    assert (PROMPT in _attribute_values(span)) is (capture == "true")  # The prompt message.


@pytest.mark.parametrize("finish_reason", ["stop", None, "", "max_tokens", ["length"]], ids=str)
def test_empty_response_without_a_reported_token_limit_is_not_one(
    span_exporter: InMemorySpanExporter, finish_reason: Any
) -> None:
    with pytest.raises(InvalidInferenceResponseError) as raised:
        _generate(_respond(body=_finished(finish_reason, {"content": None, "reasoning": "x"})))

    assert type(raised.value) is InvalidInferenceResponseError
    assert raised.value.reason == "response has no text content"
    assert "llm.finish_reason" not in (_only_span(span_exporter).attributes or {})


@pytest.mark.parametrize(
    "changes",
    [{"model": None}, {"model": 5}, {"usage": ["x"]}, {"usage": "x"}],
    ids=["no-model", "invalid-model", "usage-list", "usage-text"],
)
def test_reported_token_limit_takes_precedence_over_other_invalid_fields(
    changes: dict[str, Any],
) -> None:
    body = {**_finished("length", {"content": COMPLETION}), **changes}

    with pytest.raises(InferenceOutputLimitError, match="invalid completion"):
        _generate(_respond(body=body))

    # The same completion without a token limit is rejected as before.
    body["choices"][0]["finish_reason"] = "stop"
    with pytest.raises(InvalidInferenceResponseError) as raised:
        _generate(_respond(body=body))
    assert type(raised.value) is InvalidInferenceResponseError


def test_token_limit_of_another_choice_is_ignored() -> None:
    body = _finished("stop", {"content": None})
    body["choices"].append({"message": {"content": None}, "finish_reason": "length"})

    with pytest.raises(InvalidInferenceResponseError) as raised:
        _generate(_respond(body=body))

    assert type(raised.value) is InvalidInferenceResponseError


@pytest.mark.parametrize(
    ("reported", "recorded"),
    [
        ("stop", "stop"),
        ("tool_calls", "tool_calls"),
        (None, None),
        ("", "unrecognized"),
        (PROMPT, "unrecognized"),
        ([PROMPT], "unrecognized"),
        ({"reason": PROMPT}, "unrecognized"),
        (5, "unrecognized"),
        (False, "unrecognized"),
    ],
    ids=ascii,
)
def test_only_known_finish_reasons_are_passed_on(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
    reported: Any,
    recorded: str | None,
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "false")
    caplog.set_level(logging.DEBUG)

    result = _generate(_respond(body=_finished(reported, {"content": COMPLETION})))

    # The completion itself stays usable.
    assert (result.content, result.finish_reason) == (COMPLETION, recorded)
    span = _only_span(span_exporter)
    assert (span.attributes or {}).get("llm.finish_reason") == recorded
    assert PROMPT not in span.to_json() + caplog.text


def test_response_cut_off_after_some_text_is_still_returned() -> None:
    result = _generate(_respond(body=_finished("length", {"content": COMPLETION})))

    assert (result.content, result.finish_reason) == (COMPLETION, "length")


def test_non_json_response_raises() -> None:
    async def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, text="<html>gateway</html>")

    with pytest.raises(InvalidInferenceResponseError):
        _generate(handler)


def test_connection_failure_raises_unavailable() -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    with pytest.raises(InferenceUnavailableError, match="connection failed"):
        _generate(handler)


def test_http_client_timeout_raises_timeout() -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("read timed out", request=request)

    with pytest.raises(InferenceTimeoutError):
        _generate(handler)


def test_overall_deadline_raises_timeout() -> None:
    async def handler(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(10)
        return httpx2.Response(200, json=_completion())

    started = time.monotonic()
    with pytest.raises(InferenceTimeoutError):
        _generate(handler, timeout_seconds=0.1)

    assert time.monotonic() - started < 2


def test_cancellation_propagates_to_request() -> None:
    started = asyncio.Event()
    request_canceled = False

    async def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal request_canceled
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            request_canceled = True
            raise
        return httpx2.Response(200, json=_completion())

    async def scenario() -> None:
        provider = OpenAICompatibleProvider(_settings(), httpx2.MockTransport(handler))
        task = asyncio.create_task(provider.generate(MESSAGES))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert request_canceled


def test_concurrent_requests_do_not_block_each_other() -> None:
    delay = 0.3

    async def handler(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(delay)
        return httpx2.Response(200, json=_completion())

    async def scenario() -> list[InferenceResult]:
        provider = OpenAICompatibleProvider(_settings(), httpx2.MockTransport(handler))
        return await asyncio.gather(*(provider.generate(MESSAGES) for _ in range(5)))

    started = time.monotonic()
    results = asyncio.run(scenario())

    assert len(results) == 5
    assert time.monotonic() - started < delay * 3


def test_logs_metadata_without_sensitive_content(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    _generate(_respond(), api_key=API_KEY)

    assert "Inference completed" in caplog.text
    assert f"model={MODEL!r}" in caplog.text
    assert "duration_ms=" in caplog.text
    assert "completion_tokens=9" in caplog.text
    for secret in (PROMPT, COMPLETION, API_KEY):
        assert secret not in caplog.text


def test_logs_failures_without_sensitive_content(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    body = {"error": {"message": f"echo of prompt: {PROMPT}"}}

    with pytest.raises(ModelNotAvailableError):
        _generate(_respond(404, body), api_key=API_KEY)

    assert "Inference failed" in caplog.text
    assert "error=ModelNotAvailableError" in caplog.text
    assert "status 404" in caplog.text
    for secret in (PROMPT, API_KEY):
        assert secret not in caplog.text


@pytest.mark.parametrize(
    "addresses",
    [["8.8.8.8"], [SERVER_ADDRESS, "8.8.8.8"], ["169.254.169.254"], []],
    ids=["public", "mixed", "link-local", "unresolved"],
)
def test_plain_http_to_untrusted_address_is_never_sent(
    resolved_addresses: list[str], addresses: list[str]
) -> None:
    resolved_addresses[:] = addresses
    requests: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_completion())

    with pytest.raises(InferenceUnavailableError, match="untrusted destination") as raised:
        _generate(handler, api_key=API_KEY)

    assert type(raised.value) is UntrustedInferenceDestinationError
    assert requests == []


def test_https_is_not_resolved_or_pinned(resolved_addresses: list[str]) -> None:
    resolved_addresses[:] = ["8.8.8.8"]
    requests: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_completion())

    _generate(handler, provider="openai_compatible", base_url="https://inference.example.com/v1")

    [request] = requests
    assert str(request.url) == "https://inference.example.com/v1/chat/completions"


REASONING = "The key expired yesterday, so the 401 errors follow."


def _reasoning_completion(field: str) -> dict[str, Any]:
    body = _completion()
    body["choices"][0]["message"][field] = REASONING
    return body


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_returns_separately_exposed_reasoning(field: str) -> None:
    result = _generate(_respond(body=_reasoning_completion(field)))

    assert result.reasoning == REASONING
    assert result.content == COMPLETION


@pytest.mark.parametrize("reasoning", [None, "", "  ", 42])
def test_reasoning_is_none_unless_exposed_as_text(reasoning: Any) -> None:
    body = _completion()
    body["choices"][0]["message"]["reasoning"] = reasoning

    assert _generate(_respond(body=body)).reasoning is None


def _only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    [span] = exporter.get_finished_spans()
    return span


def _attribute_values(span: ReadableSpan) -> str:
    return " ".join(str(value) for value in (span.attributes or {}).values())


def test_traces_inference_with_content_and_reasoning(span_exporter: InMemorySpanExporter) -> None:
    _generate(_respond(body=_reasoning_completion("reasoning")), api_key=API_KEY)

    span = _only_span(span_exporter)
    attributes = span.attributes or {}
    assert span.name == "chat_completion"
    assert attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "LLM"
    assert attributes[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attributes[SpanAttributes.LLM_PROVIDER] == "vllm"
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT] == 21
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_COMPLETION] == 9
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 30
    assert attributes["llm.finish_reason"] == "stop"
    assert attributes["inference.reasoning_exposed"] is True
    assert attributes["llm.input_messages.1.message.content"] == PROMPT
    contents = "llm.output_messages.0.message.contents"
    assert attributes[f"{contents}.0.message_content.type"] == "reasoning"
    assert attributes[f"{contents}.0.message_content.text"] == REASONING
    assert attributes[f"{contents}.1.message_content.text"] == COMPLETION
    assert attributes[SpanAttributes.OUTPUT_VALUE] == COMPLETION
    assert API_KEY not in _attribute_values(span)


def test_traces_inference_metadata_only_without_content_capture(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "false")

    _generate(_respond(body=_reasoning_completion("reasoning")))

    span = _only_span(span_exporter)
    attributes = span.attributes or {}
    assert attributes[SpanAttributes.LLM_MODEL_NAME] == MODEL
    assert attributes[SpanAttributes.LLM_TOKEN_COUNT_TOTAL] == 30
    assert attributes["inference.reasoning_exposed"] is True
    recorded = _attribute_values(span)
    for content in (PROMPT, COMPLETION, REASONING):
        assert content not in recorded


@pytest.mark.parametrize(
    ("generation", "parameters"),
    [
        (GenerationParameters(), {}),
        (
            GenerationParameters(max_tokens=64, thinking=True),
            {"max_tokens": 64, "enable_thinking": True},
        ),
        (GenerationParameters(thinking=False), {"enable_thinking": False}),
    ],
)
def test_traces_generation_parameters(
    span_exporter: InMemorySpanExporter,
    generation: GenerationParameters,
    parameters: dict[str, Any],
) -> None:
    _generate(_respond(), generation=generation)

    attributes = _only_span(span_exporter).attributes or {}
    invocation = attributes[SpanAttributes.LLM_INVOCATION_PARAMETERS]
    assert isinstance(invocation, str)
    assert json.loads(invocation) == parameters


def test_traces_unexposed_reasoning_as_metadata(span_exporter: InMemorySpanExporter) -> None:
    _generate(_respond())

    attributes = _only_span(span_exporter).attributes or {}
    assert attributes["inference.reasoning_exposed"] is False
    assert "llm.output_messages.0.message.contents.0.message_content.type" in attributes
    assert attributes["llm.output_messages.0.message.contents.0.message_content.type"] == "text"


def test_traces_inference_failure_without_response_body(
    span_exporter: InMemorySpanExporter,
) -> None:
    with pytest.raises(InferenceUnavailableError):
        _generate(_respond(503, body={"error": PROMPT}))

    span = _only_span(span_exporter)
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "InferenceUnavailableError: provider error (status 503)"
    assert (span.attributes or {})["error.type"] == "InferenceUnavailableError"
    assert not span.events
    assert PROMPT not in str(span.status.description)


@pytest.mark.parametrize("role", list(InferenceRole))
def test_traces_and_logs_the_inference_role(
    span_exporter: InMemorySpanExporter, caplog: pytest.LogCaptureFixture, role: InferenceRole
) -> None:
    caplog.set_level(logging.INFO)

    with inference_role(role):
        _generate(_respond())

    assert (_only_span(span_exporter).attributes or {})["inference.role"] == role.value
    assert f"role={role.value}" in caplog.text


def test_request_outside_any_role_records_none(
    span_exporter: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    _generate(_respond())

    assert "inference.role" not in (_only_span(span_exporter).attributes or {})
    assert "role=None" in caplog.text


def test_failed_request_records_its_role(span_exporter: InMemorySpanExporter) -> None:
    with inference_role(InferenceRole.VALIDATION), pytest.raises(InferenceUnavailableError):
        _generate(_respond(status=503))

    assert (_only_span(span_exporter).attributes or {})["inference.role"] == "validation"


def test_overlapping_requests_keep_their_own_roles_without_recording_content(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "false")
    decision_prompt = "decision prompt with tok_decision_secret"
    validation_prompt = "validation prompt with tok_validation_secret"
    error_body = "upstream failure detail tok_error_secret"
    both_in_flight = asyncio.Event()
    arrived: list[str] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        prompt = json.loads(request.content)["messages"][-1]["content"]
        arrived.append(prompt)
        if len(arrived) == 2:
            both_in_flight.set()
        # Neither request is answered until both are in flight.
        await asyncio.wait_for(both_in_flight.wait(), timeout=2)
        if prompt == validation_prompt:
            return httpx2.Response(503, text=error_body)
        return httpx2.Response(200, json=_completion())

    provider = OpenAICompatibleProvider(_settings(api_key=API_KEY), httpx2.MockTransport(handler))

    roles_entered = asyncio.Event()
    entered: list[InferenceRole] = []
    seen: dict[InferenceRole, InferenceRole | None] = {}

    async def request(role: InferenceRole, prompt: str) -> InferenceResult:
        with inference_role(role):
            entered.append(role)
            if len(entered) == 2:
                roles_entered.set()
            # Both roles are entered, and stay entered, before either request reads its role.
            await asyncio.wait_for(roles_entered.wait(), timeout=2)
            seen[role] = current_inference_role()
            return await provider.generate([ChatMessage("user", prompt)])

    async def scenario() -> tuple[InferenceResult | BaseException, ...]:
        with inference_role(InferenceRole.ASSESSMENT):
            outcomes = await asyncio.gather(
                request(InferenceRole.DECISION, decision_prompt),
                request(InferenceRole.VALIDATION, validation_prompt),
                return_exceptions=True,
            )
            # Each request kept its own role while the other's was entered.
            assert seen == {
                InferenceRole.DECISION: InferenceRole.DECISION,
                InferenceRole.VALIDATION: InferenceRole.VALIDATION,
            }
            # The requests' own roles did not leak into the context that started them.
            assert current_inference_role() is InferenceRole.ASSESSMENT
            await provider.generate([ChatMessage("user", PROMPT)])
        return outcomes

    decision, validation = asyncio.run(scenario())

    assert isinstance(decision, InferenceResult)
    assert isinstance(validation, InferenceUnavailableError)
    assert sorted(arrived[:2]) == sorted([decision_prompt, validation_prompt])
    assert current_inference_role() is None
    spans = span_exporter.get_finished_spans()
    by_role = {(span.attributes or {})["inference.role"]: span for span in spans}
    assert len(spans) == len(by_role) == 3
    assert by_role["decision"].status.status_code is not StatusCode.ERROR
    assert by_role["validation"].status.status_code is StatusCode.ERROR
    assert (by_role["validation"].attributes or {})["error.type"] == "InferenceUnavailableError"
    assert by_role["assessment"].status.status_code is not StatusCode.ERROR
    recorded = " ".join(_attribute_values(span) + str(span.status.description) for span in spans)
    for content in (decision_prompt, validation_prompt, PROMPT, COMPLETION, error_body, API_KEY):
        assert content not in recorded


def test_inference_role_applies_only_within_its_block() -> None:
    with inference_role(InferenceRole.ASSESSMENT):
        with inference_role(InferenceRole.VALIDATION):
            assert current_inference_role() is InferenceRole.VALIDATION
        assert current_inference_role() is InferenceRole.ASSESSMENT
    assert current_inference_role() is None


def test_inference_role_is_restored_after_an_exception() -> None:
    with pytest.raises(RuntimeError), inference_role(InferenceRole.DECISION):
        raise RuntimeError

    assert current_inference_role() is None


def test_configured_inference_names_the_settings_of_a_created_provider() -> None:
    provider = create_inference_provider(_settings(model="served-model"))

    assert configured_inference(provider) == ("vllm", "served-model")


def test_configured_inference_of_another_provider_is_unknown() -> None:
    class OtherProvider:
        async def generate(self, messages: Any) -> InferenceResult:
            raise NotImplementedError

    assert configured_inference(OtherProvider()) is None
