"""Inference through an OpenAI-compatible chat completions API, such as vLLM's.

Requests are asynchronous, so concurrent investigations can await inference
without blocking the worker's event loop. Each request opens its own HTTP
client, so a provider can be used from any event loop; connection setup is
negligible next to generation time.

Each request is bounded by the configured timeout. Canceling the awaiting task
cancels the HTTP request and closes its connection; vLLM then aborts generation
and releases the request's resources.

Plain HTTP connections use the same safeguard as MCP tool calls: the host is
resolved once, every address must be a loopback or private network address, and
the request is sent to that checked address, so a DNS change between the check
and the connection cannot redirect it. HTTPS connections are authenticated by
TLS. Proxy environment variables are ignored and redirects are not followed.

Prompts, model responses, error bodies, and the API key are never logged. Logs
record the provider, model, inference role, duration, token counts, and failure
reasons.

Reasoning that the server returns separately from the answer, in the message's
``reasoning`` or ``reasoning_content`` field, is kept in
``InferenceResult.reasoning``. vLLM returns it only when it serves the model
with a reasoning parser; otherwise any reasoning stays in the answer text.

Each request is traced as an LLM span; see ``tracing``.
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import Sequence
from typing import Any

import httpx2

from agentic_technical_intelligence.inference.config import InferenceSettings
from agentic_technical_intelligence.inference.provider import (
    OUTPUT_LIMIT_FINISH_REASON,
    UNRECOGNIZED_FINISH_REASON,
    ChatMessage,
    InferenceContextLengthError,
    InferenceError,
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
    current_inference_role,
    inference_span,
    record_result,
)
from agentic_technical_intelligence.investigations.tool_execution import (
    TrustedPlaintextTransport,
    UntrustedDestinationError,
)

logger = logging.getLogger(__name__)

CHAT_COMPLETIONS_PATH = "/chat/completions"
# The HTTP client's own timeout is a backstop behind the overall request deadline.
_HTTP_TIMEOUT_MARGIN_SECONDS = 5.0
# Finish reasons of the OpenAI API and vLLM. Others are not passed on: they could be any text.
_FINISH_REASONS = frozenset(
    {
        "stop",
        OUTPUT_LIMIT_FINISH_REASON,
        "tool_calls",
        "function_call",
        "content_filter",
        "abort",
        "error",
    }
)
# How servers report, in a 400 response, a request that exceeds the model's context: OpenAI and
# llama.cpp by an error code or type, vLLM only by how its error message starts.
_CONTEXT_LENGTH_CODES = frozenset({"context_length_exceeded", "exceed_context_size_error"})
_CONTEXT_LENGTH_MESSAGE = re.compile(
    r"('max_tokens' or 'max_completion_tokens' is too large: \d+\. ?)?"
    r"This model's maximum context length is \d+ tokens"
    r"|The \w+ prompt \(length \d+\) "
    r"(plus the number of requested output tokens \(at least 1\) )?"
    r"is longer than the maximum model length of \d+"
)


class OpenAICompatibleProvider:
    """Generates chat completions through an OpenAI-compatible API.

    Args:
        settings: The deployment's inference settings.
        transport: The HTTP transport to send requests through, behind the
            plaintext destination check; for tests.
    """

    def __init__(
        self, settings: InferenceSettings, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        self._settings = settings
        self._transport = transport

    @property
    def settings(self) -> InferenceSettings:
        """The inference settings the provider was created with."""
        return self._settings

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        """Generate a response to a chat conversation.

        Args:
            messages: The conversation, oldest message first.

        Returns:
            The model's response.

        Raises:
            InferenceTimeoutError: If the request does not complete in time.
            InferenceUnavailableError: If the provider cannot be reached or reports
                a server-side failure, or, as ``UntrustedInferenceDestinationError``,
                if a plain HTTP destination is not trusted.
            ModelNotAvailableError: If the provider does not serve the model.
            InferenceRequestRejectedError: If the provider rejects the request; as
                ``InferenceContextLengthError`` if it exceeds the model's context.
            InvalidInferenceResponseError: If the response is not a usable
                chat completion; as ``InferenceOutputLimitError`` if the provider
                also reports that a token limit ended it.
            asyncio.CancelledError: If the awaiting task is canceled.
        """
        role = current_inference_role()
        trace = (
            f"provider={self._settings.provider} model={self._settings.model!r} "
            f"role={role.value if role else None}"
        )
        started = time.monotonic()
        logger.info("Inference started: %s messages=%d", trace, len(messages))
        try:
            with inference_span(self._settings, messages) as span:
                result = _parse_completion(await self._post(messages))
                record_result(span, result)
        except asyncio.CancelledError:
            logger.info("Inference canceled: %s duration_ms=%d", trace, _elapsed_ms(started))
            raise
        except InferenceError as exc:
            logger.warning(
                "Inference failed: %s duration_ms=%d error=%s reason=%s",
                trace,
                _elapsed_ms(started),
                type(exc).__name__,
                exc.reason,
            )
            raise
        logger.info(
            "Inference completed: %s duration_ms=%d finish_reason=%s prompt_tokens=%s "
            "completion_tokens=%s",
            trace,
            _elapsed_ms(started),
            result.finish_reason,
            result.prompt_tokens,
            result.completion_tokens,
        )
        return result

    async def _post(self, messages: Sequence[ChatMessage]) -> Any:
        settings = self._settings
        try:
            async with (
                asyncio.timeout(settings.timeout_seconds),
                httpx2.AsyncClient(
                    base_url=settings.base_url.rstrip("/"),
                    headers=self._headers(),
                    timeout=settings.timeout_seconds + _HTTP_TIMEOUT_MARGIN_SECONDS,
                    # Proxies from the environment could send prompts and the API key elsewhere.
                    trust_env=False,
                    transport=TrustedPlaintextTransport(self._transport),
                ) as client,
            ):
                response = await client.post(CHAT_COMPLETIONS_PATH, json=self._payload(messages))
                _check_status(response)
                return response.json()
        except (TimeoutError, httpx2.TimeoutException):
            raise InferenceTimeoutError("timed out") from None
        except UntrustedDestinationError:
            raise UntrustedInferenceDestinationError("untrusted destination") from None
        except httpx2.TransportError as exc:
            raise InferenceUnavailableError(f"connection failed ({type(exc).__name__})") from None
        except ValueError:
            raise InvalidInferenceResponseError("response is not JSON") from None

    def _headers(self) -> dict[str, str]:
        if self._settings.api_key is None:
            return {}
        return {"Authorization": f"Bearer {self._settings.api_key}"}

    def _payload(self, messages: Sequence[ChatMessage]) -> dict[str, Any]:
        generation = self._settings.generation
        payload: dict[str, Any] = {
            "model": self._settings.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
        }
        optional = {
            "temperature": generation.temperature,
            "top_p": generation.top_p,
            # The current OpenAI name, which vLLM and llama.cpp also accept; some hosted models
            # reject the deprecated ``max_tokens``.
            "max_completion_tokens": generation.max_tokens,
        }
        payload.update({key: value for key, value in optional.items() if value is not None})
        if generation.thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": generation.thinking}
        return payload


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _check_status(response: httpx2.Response) -> None:
    """Raise for an unsuccessful response without reading its body into the error.

    Error bodies can echo the prompt, so only the status code is reported. The
    body is only checked for a report that the request exceeds the model's context.
    """
    status = response.status_code
    if response.is_success:
        return
    if status == 404:
        raise ModelNotAvailableError(f"model or endpoint not found (status {status})")
    if status == 429 or status >= 500:
        raise InferenceUnavailableError(f"provider error (status {status})")
    if status == 413 or (status == 400 and _reports_context_length(response)):
        raise InferenceContextLengthError(f"request rejected (status {status})")
    raise InferenceRequestRejectedError(f"request rejected (status {status})")


def _reports_context_length(response: httpx2.Response) -> bool:
    """Return whether an error response's own code or message reports a context overflow.

    Other text, which can echo the prompt, is ignored, including within the message.
    """
    try:
        body = json.loads(response.content)
    except (ValueError, RecursionError):
        return False
    if not isinstance(body, dict):
        return False
    # Older vLLM versions return the error itself as the body.
    error = body if body.get("object") == "error" else body.get("error")
    if not isinstance(error, dict):
        return False
    codes = (error.get("code"), error.get("type"))
    if any(isinstance(code, str) and code in _CONTEXT_LENGTH_CODES for code in codes):
        return True
    message = error.get("message")
    return isinstance(message, str) and _CONTEXT_LENGTH_MESSAGE.match(message) is not None


def _parse_completion(body: Any) -> InferenceResult:
    """Return the first choice of a chat completion response.

    If the response is not usable, a token limit that the choice reports takes
    precedence over whatever else is wrong with it.
    """
    try:
        return _completion_result(body)
    except InvalidInferenceResponseError:
        choice = _token_limited_choice(body)
        if choice is None:
            raise
    if _has_text(choice):
        raise InferenceOutputLimitError("token limit reached in an invalid completion")
    raise InferenceOutputLimitError("token limit reached before any text content")


def _token_limited_choice(body: Any) -> dict[str, Any] | None:
    """Return a response's first choice if it reports that a token limit ended it."""
    try:
        choice = body["choices"][0]
        return choice if choice["finish_reason"] == OUTPUT_LIMIT_FINISH_REASON else None
    except (KeyError, IndexError, TypeError):
        return None


def _completion_result(body: Any) -> InferenceResult:
    try:
        choice = body["choices"][0]
        content = choice["message"]["content"]
        model = body["model"]
        finish_reason = choice.get("finish_reason")
        usage = body.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        reasoning = _reasoning(choice["message"])
    except (KeyError, IndexError, TypeError, AttributeError):
        raise InvalidInferenceResponseError("response is not a chat completion") from None
    if not isinstance(content, str) or not content.strip() or not isinstance(model, str):
        raise InvalidInferenceResponseError("response has no text content")
    return InferenceResult(
        content=content,
        model=model,
        finish_reason=_known_finish_reason(finish_reason),
        prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
        completion_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
        reasoning=reasoning,
    )


def _known_finish_reason(value: Any) -> str | None:
    if value is None or (isinstance(value, str) and value in _FINISH_REASONS):
        return value
    return UNRECOGNIZED_FINISH_REASON


def _has_text(choice: dict[str, Any]) -> bool:
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    return isinstance(content, str) and bool(content.strip())


def _reasoning(message: dict[str, Any]) -> str | None:
    """Return the reasoning a message carries separately from its content, if any.

    vLLM names the field ``reasoning``; older versions and other servers name it
    ``reasoning_content``.
    """
    for field in ("reasoning", "reasoning_content"):
        value = message.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None
