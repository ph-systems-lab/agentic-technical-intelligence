"""Provider-independent inference interface.

Investigation logic depends only on ``InferenceProvider`` and the types and
errors defined here, never on a specific model server or GPU vendor. A
deployment configures one provider and model; see ``config``.

Failures raise an ``InferenceError`` subclass whose ``reason`` is safe to log:
it never contains prompts, model responses, or credentials. Cancellation is not
an inference failure: canceling the task awaiting ``generate`` cancels the
in-flight request and raises ``asyncio.CancelledError`` to the caller.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

MessageRole = Literal["system", "user", "assistant"]
# The finish reason with which a provider reports that a token limit ended the response.
OUTPUT_LIMIT_FINISH_REASON = "length"
# Stands for any other finish reason than the known ones, including a malformed one.
UNRECOGNIZED_FINISH_REASON = "unrecognized"


@dataclass(frozen=True)
class ChatMessage:
    """A message in a chat conversation sent to the model.

    Attributes:
        role: Who the message is from.
        content: The message text.
    """

    role: MessageRole
    content: str


@dataclass(frozen=True)
class InferenceResult:
    """A model's response to a chat conversation.

    Attributes:
        content: The generated text.
        model: The model that generated it, as reported by the provider.
        finish_reason: Why generation stopped, such as ``stop`` or ``length``,
            or ``UNRECOGNIZED_FINISH_REASON``; ``None`` if the provider did not
            report it. Never other provider text, so it is safe to log.
        prompt_tokens: Tokens in the prompt, if the provider reported them.
        completion_tokens: Tokens generated, if the provider reported them.
        reasoning: The model's reasoning, if the provider returned it separately
            from ``content``. It is recorded only in traces: investigation logic
            uses ``content`` alone, and reasoning is never shown to users.
    """

    content: str
    model: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning: str | None = None


class InferenceError(Exception):
    """Raised when an inference request fails.

    Attributes:
        reason: Why the request failed; safe to log.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class InferenceTimeoutError(InferenceError):
    """Raised when the provider does not respond within the request timeout."""


class InferenceUnavailableError(InferenceError):
    """Raised when the provider cannot be reached or reports a server-side failure."""


class UntrustedInferenceDestinationError(InferenceUnavailableError):
    """Raised when a plain HTTP destination is not trusted, so the request is not sent."""


class ModelNotAvailableError(InferenceError):
    """Raised when the provider does not serve the configured model."""


class InferenceRequestRejectedError(InferenceError):
    """Raised when the provider rejects the request, for example its credential or size."""


class InferenceContextLengthError(InferenceRequestRejectedError):
    """Raised when the provider rejects the request because it exceeds the model's context."""


class InvalidInferenceResponseError(InferenceError):
    """Raised when the provider's response is not a usable chat completion."""


class InferenceOutputLimitError(InvalidInferenceResponseError):
    """Raised when the provider reports that a token limit ended a response that is not usable.

    This happens, for example, when the model's reasoning uses up the limit.
    """


class InferenceProvider(Protocol):
    """Generates chat completions with a deployment's configured model."""

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        """Generate a response to a chat conversation.

        Args:
            messages: The conversation, oldest message first.

        Returns:
            The model's response.

        Raises:
            InferenceError: If the request fails; see the subclasses.
        """
        ...
