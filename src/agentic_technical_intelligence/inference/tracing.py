"""Tracing of inference requests as OpenInference LLM spans.

Each request is a span with the provider, model, generation parameters,
duration, finish reason, and token counts, when the provider reports them.
With content capture enabled, the span also records the prompt messages, the
response, and the model's separately returned reasoning, as a ``reasoning``
content item of the output message. ``inference.reasoning_exposed`` records
whether the provider returned reasoning separately, so a model or server that
does not expose it is visible in traces even without content capture. Hidden
reasoning is never reconstructed.

Content attributes use OpenInference names, which the tracer from
``telemetry.get_tracer`` masks unless ``OTEL_CAPTURE_CONTENT`` is enabled.
Failures are recorded by error type and their safe ``reason`` only.

``inference.role`` records what a request is for, as set by ``inference_role``
around it: a decision about the investigation's next step, the assessment of
the evidence as a diagnosis, or the diagnosis's semantic validation. It lets
traces attribute models and tokens to each role. Requests made outside any
role, and those of traces written before roles were recorded, have no role.
"""

import asyncio
import json
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from enum import StrEnum

from openinference.semconv.trace import (
    MessageAttributes,
    MessageContentAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry.trace import Span, Status, StatusCode

from agentic_technical_intelligence.inference.config import InferenceSettings
from agentic_technical_intelligence.inference.provider import (
    OUTPUT_LIMIT_FINISH_REASON,
    ChatMessage,
    InferenceError,
    InferenceOutputLimitError,
    InferenceResult,
)
from agentic_technical_intelligence.telemetry import get_tracer

SPAN_NAME = "chat_completion"
REASONING_EXPOSED = "inference.reasoning_exposed"
FINISH_REASON = "llm.finish_reason"
CANCELED = "inference.canceled"
ROLE = "inference.role"

_OUTPUT_MESSAGE = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0"
_OUTPUT_CONTENTS = f"{_OUTPUT_MESSAGE}.{MessageAttributes.MESSAGE_CONTENTS}"


class InferenceRole(StrEnum):
    """What an inference request is for."""

    DECISION = "decision"
    ASSESSMENT = "assessment"
    VALIDATION = "validation"


_role: ContextVar[InferenceRole | None] = ContextVar("inference_role", default=None)


@contextmanager
def inference_role(role: InferenceRole) -> Generator[None]:
    """Attribute the inference requests made within the block to a role.

    The role is a context variable, so it also applies to requests awaited in
    tasks or event loops started within the block, such as those of
    ``cancellation.run_until_canceled``.

    Args:
        role: What the requests are for.

    Yields:
        Nothing; the role applies until the block exits.
    """
    token = _role.set(role)
    try:
        yield
    finally:
        _role.reset(token)


def current_inference_role() -> InferenceRole | None:
    """Return the role of inference requests made now, if one is set."""
    return _role.get()


def _request_attributes(
    settings: InferenceSettings, messages: Sequence[ChatMessage]
) -> dict[str, str | int]:
    generation = settings.generation
    parameters = {
        "temperature": generation.temperature,
        "top_p": generation.top_p,
        "max_tokens": generation.max_tokens,
        "enable_thinking": generation.thinking,
    }
    attributes: dict[str, str | int] = {
        SpanAttributes.LLM_PROVIDER: settings.provider,
        SpanAttributes.LLM_MODEL_NAME: settings.model,
        SpanAttributes.LLM_INVOCATION_PARAMETERS: json.dumps(
            {key: value for key, value in parameters.items() if value is not None}
        ),
        SpanAttributes.INPUT_VALUE: json.dumps(
            [{"role": m.role, "content": m.content} for m in messages]
        ),
        SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
    }
    role = current_inference_role()
    if role is not None:
        attributes[ROLE] = role.value
    for index, message in enumerate(messages):
        prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.{index}"
        attributes[f"{prefix}.{MessageAttributes.MESSAGE_ROLE}"] = message.role
        attributes[f"{prefix}.{MessageAttributes.MESSAGE_CONTENT}"] = message.content
    return attributes


@contextmanager
def inference_span(settings: InferenceSettings, messages: Sequence[ChatMessage]) -> Generator[Span]:
    """Trace an inference request as the current span.

    A failed request sets the span's status to an error with the error's type
    and safe reason; a canceled request is marked as canceled, not failed.

    Args:
        settings: The deployment's inference settings.
        messages: The conversation sent to the model.

    Yields:
        The request's span, for ``record_result``.
    """
    tracer = get_tracer(__name__)
    with tracer.start_as_current_span(
        SPAN_NAME,
        attributes=_request_attributes(settings, messages),
        record_exception=False,
        set_status_on_exception=False,
        openinference_span_kind=OpenInferenceSpanKindValues.LLM,
    ) as span:
        try:
            yield span
        except asyncio.CancelledError:
            span.set_attribute(CANCELED, True)
            raise
        except InferenceError as exc:
            span.set_attribute("error.type", type(exc).__name__)
            if isinstance(exc, InferenceOutputLimitError):
                span.set_attribute(FINISH_REASON, OUTPUT_LIMIT_FINISH_REASON)
            span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc.reason}"))
            raise


def record_result(span: Span, result: InferenceResult) -> None:
    """Record a model's response on its inference span.

    Args:
        span: The span from ``inference_span``.
        result: The model's response.
    """
    span.set_attribute(SpanAttributes.LLM_MODEL_NAME, result.model)
    span.set_attribute(REASONING_EXPOSED, result.reasoning is not None)
    if result.finish_reason is not None:
        span.set_attribute(FINISH_REASON, result.finish_reason)
    _record_token_counts(span, result)
    span.set_attribute(SpanAttributes.OUTPUT_VALUE, result.content)
    span.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.TEXT.value)
    span.set_attribute(f"{_OUTPUT_MESSAGE}.{MessageAttributes.MESSAGE_ROLE}", "assistant")
    contents = [("text", result.content)]
    if result.reasoning is not None:
        contents.insert(0, ("reasoning", result.reasoning))
    for index, (content_type, text) in enumerate(contents):
        prefix = f"{_OUTPUT_CONTENTS}.{index}"
        span.set_attribute(
            f"{prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TYPE}", content_type
        )
        span.set_attribute(f"{prefix}.{MessageContentAttributes.MESSAGE_CONTENT_TEXT}", text)


def _record_token_counts(span: Span, result: InferenceResult) -> None:
    if result.prompt_tokens is not None:
        span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_PROMPT, result.prompt_tokens)
    if result.completion_tokens is not None:
        span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, result.completion_tokens)
    if result.prompt_tokens is not None and result.completion_tokens is not None:
        span.set_attribute(
            SpanAttributes.LLM_TOKEN_COUNT_TOTAL, result.prompt_tokens + result.completion_tokens
        )
