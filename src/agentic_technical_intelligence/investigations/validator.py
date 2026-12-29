"""The semantic validator: asks a model whether evidence supports a candidate diagnosis.

``run_validator`` sends the request of ``semantic_validation`` with the
validator's own inference settings.

A technical failure is never a verdict: the outcome is either a
``ValidationVerdict`` or a ``ValidationFailure``, which says nothing about the
candidate. A response that was cut off is a failure, whatever it says.

The complete call makes at most ``MAX_ATTEMPTS`` inference requests, before
the caller's wall-clock deadline; the inference adapter does not retry. A
failure that may be temporary, or a malformed response, is retried once with
the same request, so a retry cannot exceed the input budget. Invalid inputs,
context overflow, reported token-limit exhaustion, and configuration errors
are not retried. The deadline is checked immediately before each request is
sent, and the time then left bounds the request, as well as the validator's
own request timeout. An acceptance reached only after the deadline is a
timeout; a rejection reached then still counts, so it is never discarded.

The validation is traced as a guardrail span, with its inference requests
nested under it and attributed to the ``validation`` inference role. Logs,
failure reasons, and span metadata contain no prompts, evidence, or model
output; the span records the feedback only when content capture is enabled.
"""

import asyncio
import logging
import socket
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

import httpx2
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry.trace import Span, Status, StatusCode

from agentic_technical_intelligence.inference.config import (
    ValidatorConfigurationError,
    ValidatorSettings,
    get_validator_settings,
)
from agentic_technical_intelligence.inference.factory import create_inference_provider
from agentic_technical_intelligence.inference.provider import (
    OUTPUT_LIMIT_FINISH_REASON,
    InferenceContextLengthError,
    InferenceError,
    InferenceOutputLimitError,
    InferenceProvider,
    InferenceRequestRejectedError,
    InferenceResult,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelNotAvailableError,
    UntrustedInferenceDestinationError,
)
from agentic_technical_intelligence.inference.tracing import InferenceRole, inference_role
from agentic_technical_intelligence.investigations.cancellation import (
    Cancellation,
    InvestigationCanceledError,
    run_until_canceled,
)
from agentic_technical_intelligence.investigations.diagnosis import DiagnosisRejectedError
from agentic_technical_intelligence.investigations.semantic_validation import (
    InvalidVerdictError,
    ValidationCase,
    ValidationContextLimitError,
    ValidationInputError,
    ValidationRequest,
    ValidationVerdict,
    Verdict,
    build_validation_request,
    parse_verdict,
)
from agentic_technical_intelligence.telemetry import get_tracer

logger = logging.getLogger(__name__)

# Inference requests of one validation: the first, and one retry.
MAX_ATTEMPTS = 2

SPAN_NAME = "semantic_validation"
OUTCOME = "validation.outcome"
FAILURE = "validation.failure"
ATTEMPTS = "validation.attempts"
ESTIMATED_TOKENS = "validation.estimated_input_tokens"
EVIDENCE_REFERENCES = "validation.evidence_references"


class FailureKind(StrEnum):
    """Why a validation technically failed."""

    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    MALFORMED_RESPONSE = "malformed_response"
    CONTEXT_OVERFLOW = "context_overflow"
    OUTPUT_LIMIT = "output_limit"
    CONFIGURATION = "configuration"
    INVALID_INPUT = "invalid_input"


@dataclass(frozen=True)
class ValidationFailure:
    """A technical failure of the validator, which is neither acceptance nor rejection.

    Attributes:
        kind: What failed.
        reason: Why; written by the application and safe to log.
        retryable: Whether another attempt may succeed.
    """

    kind: FailureKind
    reason: str
    retryable: bool = False


def run_validator(
    case: ValidationCase,
    investigation_id: uuid.UUID,
    cancellation: Cancellation,
    deadline: datetime,
    settings: ValidatorSettings | None = None,
    provider: InferenceProvider | None = None,
) -> ValidationVerdict | ValidationFailure:
    """Judge whether the evidence supports a candidate diagnosis.

    Args:
        case: The candidate and the facts to judge it by.
        investigation_id: The investigation, for logs.
        cancellation: Stops the validation when cancellation is requested.
        deadline: When the complete validation, including a retry, must
            end; a timezone-aware wall-clock time.
        settings: The validator's settings; by default, from the environment.
        provider: Sends the requests; by default, created from the settings.

    Returns:
        The verdict, or the technical failure that prevented one.

    Raises:
        DiagnosisRejectedError: If the candidate fails the deterministic checks.
        InvestigationCanceledError: If cancellation is requested.
    """
    with get_tracer(__name__).start_as_current_span(
        SPAN_NAME,
        record_exception=False,
        set_status_on_exception=False,
        openinference_span_kind=OpenInferenceSpanKindValues.GUARDRAIL,
    ) as span:
        try:
            cancellation.raise_if_canceled()
            outcome = _validate(
                case, investigation_id, cancellation, deadline, settings, provider, span
            )
            # Either may have happened since the last request was checked, such as during parsing.
            cancellation.raise_if_canceled()
            if _is_late_acceptance(outcome, deadline):
                outcome = ValidationFailure(FailureKind.TIMEOUT, "the remaining time ran out")
        except InvestigationCanceledError:
            span.set_attribute(OUTCOME, "canceled")
            raise
        except DiagnosisRejectedError:
            span.set_attribute(OUTCOME, "candidate_rejected")
            raise
        _record_outcome(span, outcome)
    if isinstance(outcome, ValidationFailure):
        logger.warning(
            "Semantic validation failed: investigation_id=%s failure=%s reason=%s",
            investigation_id,
            outcome.kind,
            outcome.reason,
        )
    else:
        logger.info(
            "Semantic validation completed: investigation_id=%s verdict=%s evidence_references=%d",
            investigation_id,
            outcome.verdict,
            len(outcome.evidence_ids),
        )
    return outcome


def _now() -> datetime:
    """Return the current time, against which the caller's deadline is checked."""
    return datetime.now(UTC)


def _remaining_seconds(deadline: datetime) -> float:
    return (deadline - _now()).total_seconds()


def _is_late_acceptance(outcome: ValidationVerdict | ValidationFailure, deadline: datetime) -> bool:
    """Return whether an acceptance was reached only after the deadline, so it does not count.

    A late rejection still counts: turning it into a timeout could let the
    rejected candidate be published as not validated.
    """
    return (
        isinstance(outcome, ValidationVerdict)
        and outcome.verdict is Verdict.ACCEPT
        and _remaining_seconds(deadline) <= 0
    )


def _validate(
    case: ValidationCase,
    investigation_id: uuid.UUID,
    cancellation: Cancellation,
    deadline: datetime,
    settings: ValidatorSettings | None,
    provider: InferenceProvider | None,
    span: Span,
) -> ValidationVerdict | ValidationFailure:
    try:
        settings = settings or get_validator_settings()
        request = build_validation_request(case, settings)
    except ValidatorConfigurationError as exc:
        return ValidationFailure(FailureKind.CONFIGURATION, str(exc))
    except ValidationContextLimitError as exc:
        return ValidationFailure(FailureKind.CONTEXT_OVERFLOW, str(exc))
    except ValidationInputError as exc:
        return ValidationFailure(FailureKind.INVALID_INPUT, str(exc))
    span.set_attributes({ESTIMATED_TOKENS: request.estimated_tokens, ATTEMPTS: 0})
    provider = provider or create_inference_provider(settings.inference)
    outcome: ValidationVerdict | ValidationFailure = ValidationFailure(
        FailureKind.TIMEOUT, "no time remained for the validation"
    )
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if not _remaining_seconds(deadline) > 0:
            break
        outcome = _attempt(request, provider, cancellation, deadline, span, attempt)
        if isinstance(outcome, ValidationVerdict) or not outcome.retryable:
            break
        logger.info(
            "Semantic validation attempt failed: investigation_id=%s attempt=%d failure=%s "
            "reason=%s",
            investigation_id,
            attempt,
            outcome.kind,
            outcome.reason,
        )
    return outcome


def _attempt(
    request: ValidationRequest,
    provider: InferenceProvider,
    cancellation: Cancellation,
    deadline: datetime,
    span: Span,
    attempt: int,
) -> ValidationVerdict | ValidationFailure:
    """Send the request once and return the verdict, or why there is none."""
    try:
        with inference_role(InferenceRole.VALIDATION):
            result = run_until_canceled(
                lambda: _generate_before(deadline, provider, request, span, attempt),
                cancellation,
            )
        return _verdict(result, request)
    except InvalidVerdictError as exc:
        return ValidationFailure(FailureKind.MALFORMED_RESPONSE, exc.reason, retryable=True)
    except InferenceError as exc:
        return _inference_failure(exc)
    except TimeoutError:
        return ValidationFailure(FailureKind.TIMEOUT, "the remaining time ran out")
    except socket.gaierror as exc:
        # The adapter lets a failed lookup of a plain HTTP host through.
        temporary = exc.errno == socket.EAI_AGAIN
        reason = "the host name could not be resolved"
        return ValidationFailure(FailureKind.UNAVAILABLE, reason, retryable=temporary)
    except (httpx2.HTTPError, RecursionError):
        # The adapter lets a response it cannot decode through.
        reason = "the response could not be decoded"
        return ValidationFailure(FailureKind.MALFORMED_RESPONSE, reason, retryable=True)


async def _generate_before(
    deadline: datetime,
    provider: InferenceProvider,
    request: ValidationRequest,
    span: Span,
    attempt: int,
) -> InferenceResult:
    """Send the request unless the deadline has passed, bounded by the time then left.

    Only a request that is sent is counted, as ``attempt`` on the validation span.

    Raises:
        TimeoutError: If the deadline passes before the request is sent or answered.
    """
    remaining = _remaining_seconds(deadline)
    if not remaining > 0:
        raise TimeoutError
    span.set_attribute(ATTEMPTS, attempt)
    async with asyncio.timeout(remaining):
        return await provider.generate(request.messages)


def _verdict(result: InferenceResult, request: ValidationRequest) -> ValidationVerdict:
    # Only a response that ended by itself is complete. Not every server reports how it ended.
    if result.finish_reason == OUTPUT_LIMIT_FINISH_REASON:
        raise InferenceOutputLimitError("token limit reached during the answer")
    if result.finish_reason not in (None, "stop"):
        raise InvalidVerdictError("the response did not end normally")
    return parse_verdict(result.content, request.evidence_handles)


def _inference_failure(error: InferenceError) -> ValidationFailure:
    """Classify an inference failure; one that is not recognized as permanent is retryable."""
    match error:
        case InferenceContextLengthError():
            return ValidationFailure(FailureKind.CONTEXT_OVERFLOW, error.reason)
        case (
            UntrustedInferenceDestinationError()
            | ModelNotAvailableError()
            | InferenceRequestRejectedError()
        ):
            return ValidationFailure(FailureKind.CONFIGURATION, error.reason)
        case InferenceOutputLimitError():
            return ValidationFailure(FailureKind.OUTPUT_LIMIT, error.reason)
        case InferenceTimeoutError():
            return ValidationFailure(FailureKind.TIMEOUT, error.reason, retryable=True)
        case InvalidInferenceResponseError():
            return ValidationFailure(FailureKind.MALFORMED_RESPONSE, error.reason, retryable=True)
        case _:
            return ValidationFailure(FailureKind.UNAVAILABLE, error.reason, retryable=True)


def _record_outcome(span: Span, outcome: ValidationVerdict | ValidationFailure) -> None:
    if isinstance(outcome, ValidationFailure):
        span.set_attributes({OUTCOME: "failed", FAILURE: str(outcome.kind)})
        span.set_status(Status(StatusCode.ERROR, f"{outcome.kind}: {outcome.reason}"))
        return
    span.set_attributes(
        {OUTCOME: str(outcome.verdict), EVIDENCE_REFERENCES: len(outcome.evidence_ids)}
    )
    # Masked unless content capture is enabled.
    span.set_attribute(SpanAttributes.OUTPUT_VALUE, outcome.feedback)
    span.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.TEXT.value)
