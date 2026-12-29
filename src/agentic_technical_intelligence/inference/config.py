"""Inference configuration read from the environment.

A deployment uses one explicitly configured provider and model. There is no
automatic fallback to another provider. The diagnosis validator uses the same
provider and model unless ``VALIDATOR_*`` variables override them; see
``get_validator_settings``.

Providers:

- ``vllm`` (default): a vLLM server's OpenAI-compatible API, for example on an
  AMD ROCm, NVIDIA CUDA, or CPU deployment. Hardware, quantization, and
  speculative decoding are configured on the vLLM server, not here.
- ``openai_compatible``: another server implementing the OpenAI chat
  completions API, such as a hosted provider. Its URL must be set explicitly.

Thinking mode (``INFERENCE_THINKING``) is sent as vLLM's chat template argument
``enable_thinking``, which models such as Qwen3 and Gemma 4 read; it is
accepted only for the ``vllm`` provider, because other servers may reject it.

Requests carry prompts with customer data and possibly an API key, so the base
URL must use HTTPS. Plain HTTP is accepted only for loopback hosts and hosts
explicitly listed in ``INFERENCE_ALLOWED_HTTP_HOSTS``, such as a vLLM Docker
Compose service; the adapter additionally connects only if the host resolves to
loopback or private network addresses.
"""

import math
import os
import re
from dataclasses import dataclass, field, replace
from typing import Literal, get_args
from urllib.parse import urlsplit

import httpx2

from agentic_technical_intelligence.identity.config import is_loopback_host

INFERENCE_PROVIDER_ENV_VAR = "INFERENCE_PROVIDER"
INFERENCE_BASE_URL_ENV_VAR = "INFERENCE_BASE_URL"
INFERENCE_MODEL_ENV_VAR = "INFERENCE_MODEL"
INFERENCE_API_KEY_ENV_VAR = "INFERENCE_API_KEY"
INFERENCE_TIMEOUT_ENV_VAR = "INFERENCE_TIMEOUT_SECONDS"
INFERENCE_TEMPERATURE_ENV_VAR = "INFERENCE_TEMPERATURE"
INFERENCE_TOP_P_ENV_VAR = "INFERENCE_TOP_P"
INFERENCE_MAX_TOKENS_ENV_VAR = "INFERENCE_MAX_TOKENS"
INFERENCE_THINKING_ENV_VAR = "INFERENCE_THINKING"
INFERENCE_ALLOWED_HTTP_HOSTS_ENV_VAR = "INFERENCE_ALLOWED_HTTP_HOSTS"

ProviderName = Literal["vllm", "openai_compatible"]
PROVIDER_NAMES: tuple[str, ...] = get_args(ProviderName)
DEFAULT_PROVIDER: ProviderName = "vllm"
# Local development default: vLLM's default address.
DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8000/v1"
# Bounds each request; local generation of long responses can take minutes.
DEFAULT_TIMEOUT_SECONDS = 120.0

VALIDATOR_PROVIDER_ENV_VAR = "VALIDATOR_PROVIDER"
VALIDATOR_BASE_URL_ENV_VAR = "VALIDATOR_BASE_URL"
VALIDATOR_MODEL_ENV_VAR = "VALIDATOR_MODEL"
VALIDATOR_API_KEY_ENV_VAR = "VALIDATOR_API_KEY"
VALIDATOR_TIMEOUT_ENV_VAR = "VALIDATOR_TIMEOUT_SECONDS"
VALIDATOR_TEMPERATURE_ENV_VAR = "VALIDATOR_TEMPERATURE"
VALIDATOR_TOP_P_ENV_VAR = "VALIDATOR_TOP_P"
VALIDATOR_MAX_TOKENS_ENV_VAR = "VALIDATOR_MAX_TOKENS"
VALIDATOR_THINKING_ENV_VAR = "VALIDATOR_THINKING"
VALIDATOR_ALLOWED_HTTP_HOSTS_ENV_VAR = "VALIDATOR_ALLOWED_HTTP_HOSTS"
VALIDATOR_MAX_INPUT_TOKENS_ENV_VAR = "VALIDATOR_MAX_INPUT_TOKENS"
VALIDATOR_CONTEXT_WINDOW_ENV_VAR = "VALIDATOR_CONTEXT_WINDOW_TOKENS"

# The validator's defaults suit local models served with a 16k window. The response allowance
# includes any reasoning: with Gemma 4 thinking, verdicts took up to about 3,800 tokens, and a
# hard case exceeded 4,096 twice. The largest synthetic request is an estimated 7,000 tokens.
DEFAULT_VALIDATOR_CONTEXT_WINDOW_TOKENS = 16384
DEFAULT_VALIDATOR_MAX_INPUT_TOKENS = 8000
DEFAULT_VALIDATOR_MAX_TOKENS = 8192
# Long enough for the full response allowance with several investigations sharing a local GPU:
# a full allowance took about 97 seconds alone, and requests ran up to 2.8 times slower with six
# investigations at once.
DEFAULT_VALIDATOR_TIMEOUT_SECONDS = 300.0

_MALFORMED_VALIDATOR_URL = (
    "The validator's base URL is malformed; it must have no query, fragment, or spaces."
)
_AMBIGUOUS_URL_CHARACTERS = re.compile(r"[?#\\\s]")
# A host name, as encoded for a request, or an IP address; empty hosts are rejected separately.
_HOST = re.compile(r"[A-Za-z0-9._:-]*")


@dataclass(frozen=True)
class GenerationParameters:
    """Generation settings sent with every request.

    Unset values are omitted, so the server's defaults apply.

    Attributes:
        temperature: Sampling temperature, at least zero.
        top_p: Nucleus sampling probability, greater than zero and at most one.
        max_tokens: Maximum tokens to generate, at least one.
        thinking: Whether the model should think before answering, for models
            whose chat template reads ``enable_thinking``; ``None`` leaves the
            model's default. Supported by the ``vllm`` provider only.

    Raises:
        ValueError: If a value is out of range.
    """

    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    thinking: bool | None = None

    def __post_init__(self) -> None:
        if self.temperature is not None and not (
            math.isfinite(self.temperature) and self.temperature >= 0
        ):
            raise ValueError("The temperature must be a finite number of at least zero.")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError("top_p must be greater than zero and at most one.")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be at least one.")


@dataclass(frozen=True)
class InferenceSettings:
    """Settings for the deployment's inference provider.

    Attributes:
        provider: Which provider serves the model.
        base_url: The provider's OpenAI-compatible API base URL, such as
            ``http://127.0.0.1:8000/v1``.
        model: The model identifier, as the provider serves it.
        api_key: The provider's API key, if it requires one. Never logged.
        timeout_seconds: How long a request may take, including connecting.
        generation: Generation settings sent with every request.
        allowed_http_hosts: Hosts, as ``host`` or ``host:port``, that the base
            URL may reach over plain HTTP in addition to loopback hosts.

    Raises:
        ValueError: If a value is invalid, including a base URL that would use
            plain HTTP to a host that is neither loopback nor allowed.
    """

    provider: ProviderName
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    generation: GenerationParameters = field(default_factory=GenerationParameters)
    allowed_http_hosts: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.provider not in PROVIDER_NAMES:
            raise ValueError(f"The inference provider must be one of {', '.join(PROVIDER_NAMES)}.")
        if not self.model.strip():
            raise ValueError("The inference model must not be empty.")
        if not (math.isfinite(self.timeout_seconds) and self.timeout_seconds > 0):
            raise ValueError("The inference timeout must be a positive number of seconds.")
        if self.generation.thinking is not None and self.provider != "vllm":
            # Hosted providers may reject the vLLM-specific chat template argument.
            raise ValueError(
                f"{INFERENCE_THINKING_ENV_VAR} is supported only by the vllm provider; "
                f"leave it empty for {self.provider}."
            )
        _check_base_url(self.base_url, self.allowed_http_hosts)


def _check_base_url(url: str, allowed_http_hosts: frozenset[str]) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{INFERENCE_BASE_URL_ENV_VAR} must be an absolute http or https URL.")
    if parts.username is not None or parts.password is not None:
        raise ValueError(
            f"{INFERENCE_BASE_URL_ENV_VAR} must not contain credentials; "
            f"use {INFERENCE_API_KEY_ENV_VAR}."
        )
    if parts.scheme == "https" or is_loopback_host(parts.hostname):
        return
    allowed = {host.lower() for host in allowed_http_hosts}
    if parts.hostname in allowed or parts.netloc.lower() in allowed:
        return
    raise ValueError(
        f"{INFERENCE_BASE_URL_ENV_VAR} must use HTTPS; plain HTTP is allowed only for loopback "
        f"hosts and hosts listed in {INFERENCE_ALLOWED_HTTP_HOSTS_ENV_VAR}."
    )


def _optional(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def _parse_float(name: str, raw: str) -> float:
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from None


def _parse_int(name: str, raw: str) -> int:
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from None


def _parse_thinking(raw: str | None) -> bool | None:
    if raw is None:
        return None
    value = raw.lower()
    if value in ("true", "false"):
        return value == "true"
    raise ValueError(f"{INFERENCE_THINKING_ENV_VAR} must be true, false, or empty, got {raw!r}.")


def _parse_provider(raw: str | None) -> ProviderName:
    if raw is None:
        return DEFAULT_PROVIDER
    for name in get_args(ProviderName):
        if raw == name:
            return name
    raise ValueError(
        f"{INFERENCE_PROVIDER_ENV_VAR} must be one of {', '.join(PROVIDER_NAMES)}, got {raw!r}."
    )


def _base_url(provider: ProviderName) -> str:
    url = _optional(INFERENCE_BASE_URL_ENV_VAR)
    if url:
        return url
    if provider == "vllm":
        return DEFAULT_VLLM_BASE_URL
    # No default for other providers, so requests never go anywhere unintended.
    raise RuntimeError(
        f"The {INFERENCE_BASE_URL_ENV_VAR} environment variable is required for the "
        f"{provider} provider."
    )


def _allowed_http_hosts(name: str = INFERENCE_ALLOWED_HTTP_HOSTS_ENV_VAR) -> frozenset[str]:
    raw = os.environ.get(name, "")
    return frozenset(host.strip().lower() for host in raw.split(",") if host.strip())


def get_inference_settings() -> InferenceSettings:
    """Return the inference settings configured in the environment.

    ``INFERENCE_PROVIDER`` defaults to ``vllm``, whose ``INFERENCE_BASE_URL``
    defaults to ``http://127.0.0.1:8000/v1``. ``INFERENCE_MODEL`` is required.
    ``INFERENCE_TIMEOUT_SECONDS`` defaults to 120. ``INFERENCE_API_KEY``,
    ``INFERENCE_TEMPERATURE``, ``INFERENCE_TOP_P``, ``INFERENCE_MAX_TOKENS``,
    ``INFERENCE_THINKING`` (``true`` or ``false``; ``vllm`` only), and
    ``INFERENCE_ALLOWED_HTTP_HOSTS`` (comma-separated) are optional.

    Returns:
        The inference settings.

    Raises:
        RuntimeError: If ``INFERENCE_MODEL`` is not set, or ``INFERENCE_BASE_URL``
            is not set for a provider other than ``vllm``.
        ValueError: If a configured value is invalid.
    """
    provider = _parse_provider(_optional(INFERENCE_PROVIDER_ENV_VAR))
    model = _optional(INFERENCE_MODEL_ENV_VAR)
    if model is None:
        raise RuntimeError(f"The {INFERENCE_MODEL_ENV_VAR} environment variable is not set.")
    raw_timeout = _optional(INFERENCE_TIMEOUT_ENV_VAR)
    raw_temperature = _optional(INFERENCE_TEMPERATURE_ENV_VAR)
    raw_top_p = _optional(INFERENCE_TOP_P_ENV_VAR)
    raw_max_tokens = _optional(INFERENCE_MAX_TOKENS_ENV_VAR)
    return InferenceSettings(
        provider=provider,
        base_url=_base_url(provider),
        model=model,
        api_key=_optional(INFERENCE_API_KEY_ENV_VAR),
        timeout_seconds=_parse_float(INFERENCE_TIMEOUT_ENV_VAR, raw_timeout)
        if raw_timeout
        else DEFAULT_TIMEOUT_SECONDS,
        generation=GenerationParameters(
            temperature=_parse_float(INFERENCE_TEMPERATURE_ENV_VAR, raw_temperature)
            if raw_temperature
            else None,
            top_p=_parse_float(INFERENCE_TOP_P_ENV_VAR, raw_top_p) if raw_top_p else None,
            max_tokens=_parse_int(INFERENCE_MAX_TOKENS_ENV_VAR, raw_max_tokens)
            if raw_max_tokens
            else None,
            thinking=_parse_thinking(_optional(INFERENCE_THINKING_ENV_VAR)),
        ),
        allowed_http_hosts=_allowed_http_hosts(),
    )


class ValidatorConfigurationError(ValueError):
    """Raised when the diagnosis validator's settings are invalid or incomplete.

    Retrying cannot succeed until the configuration is corrected. Neither the
    message nor a chained exception contains a configured URL, credential, or
    value that could not be parsed.
    """


@dataclass(frozen=True)
class ValidatorSettings:
    """Settings for the diagnosis validator's inference.

    The base URL, API key, and model are checked here, whether inherited or
    not, so that creating a request cannot fail because of them.

    Attributes:
        inference: The validator's inference settings. ``generation.max_tokens``
            is its response allowance, including any reasoning, and is always set.
        max_input_tokens: Estimated tokens a complete validator request may contain.
        context_window_tokens: The context window the validator's model is served with.

    Raises:
        ValidatorConfigurationError: If a value is invalid, or the input budget
            and the response allowance do not fit the context window together.
    """

    inference: InferenceSettings
    max_input_tokens: int = DEFAULT_VALIDATOR_MAX_INPUT_TOKENS
    context_window_tokens: int = DEFAULT_VALIDATOR_CONTEXT_WINDOW_TOKENS

    def __post_init__(self) -> None:
        if not _is_usable_base_url(self.inference.base_url):
            raise ValidatorConfigurationError(_MALFORMED_VALIDATOR_URL)
        if self.inference.api_key is not None and not _is_usable_api_key(self.inference.api_key):
            raise ValidatorConfigurationError(
                "The validator's API key must contain only printable ASCII characters, "
                "without surrounding spaces."
            )
        if not self.inference.model.isprintable():
            raise ValidatorConfigurationError(
                "The validator's model must contain only printable characters."
            )
        response_tokens = self.inference.generation.max_tokens
        if response_tokens is None:
            raise ValidatorConfigurationError("The validator's response allowance must be set.")
        if self.max_input_tokens < 1:
            raise ValidatorConfigurationError(
                f"{VALIDATOR_MAX_INPUT_TOKENS_ENV_VAR} must be at least one."
            )
        if self.max_input_tokens + response_tokens > self.context_window_tokens:
            raise ValidatorConfigurationError(
                f"{VALIDATOR_MAX_INPUT_TOKENS_ENV_VAR} ({self.max_input_tokens}) plus "
                f"{VALIDATOR_MAX_TOKENS_ENV_VAR} ({response_tokens}) must not exceed "
                f"{VALIDATOR_CONTEXT_WINDOW_ENV_VAR} ({self.context_window_tokens})."
            )


def _is_usable_base_url(url: str) -> bool:
    """Return whether the HTTP client sends requests to exactly the endpoint a base URL names.

    Queries and fragments are refused: the client would not append the request
    path after them, and a query can carry a credential that the client logs.
    """
    if _AMBIGUOUS_URL_CHARACTERS.search(url):
        return False
    try:
        host = httpx2.URL(url).raw_host.decode("ascii")
        # Unlike the HTTP client, this also rejects ports that are out of range.
        port = urlsplit(url).port
    except (httpx2.InvalidURL, ValueError):
        return False
    return port != 0 and _HOST.fullmatch(host) is not None


def _is_usable_api_key(key: str) -> bool:
    """Return whether the HTTP client can send an API key in a header."""
    return bool(key) and key.isascii() and key.isprintable() and key == key.strip()


def get_validator_settings() -> ValidatorSettings:
    """Return the diagnosis validator's settings configured in the environment.

    Without ``VALIDATOR_*`` variables, the validator uses the primary provider,
    endpoint, credential, model, and sampling settings. Each can be
    overridden by its ``VALIDATOR_`` counterpart; an empty variable counts as
    unset. ``VALIDATOR_ALLOWED_HTTP_HOSTS``
    applies only to an isolated validator.

    A ``VALIDATOR_BASE_URL`` that differs from the primary base URL in anything
    but trailing slashes, including only its path, or a different
    ``VALIDATOR_PROVIDER``, isolates the validator: except for the provider
    name, it inherits nothing, in particular no credential and no allowed HTTP
    hosts. ``VALIDATOR_BASE_URL`` and ``VALIDATOR_MODEL`` are then required, and
    other unset values have the same defaults as unset primary values.

    ``VALIDATOR_MAX_TOKENS`` (the response allowance, including reasoning),
    ``VALIDATOR_MAX_INPUT_TOKENS``, ``VALIDATOR_CONTEXT_WINDOW_TOKENS``, and
    ``VALIDATOR_TIMEOUT_SECONDS`` are never inherited; they default to 8192,
    8000, 16384, and 300 seconds, because the validator's longer responses need
    a longer timeout than the primary requests.

    Returns:
        The validator's settings.

    Raises:
        ValidatorConfigurationError: If the validator's settings, or the primary
            settings they start from, are invalid or incomplete.
    """
    try:
        return _validator_settings(_primary_settings())
    except ValidatorConfigurationError:
        raise
    except ValueError as exc:
        # The shared checks name primary variables, and end with a value they cannot parse.
        # Name the variable to correct instead, and leave the value out: it may be a secret.
        message = str(exc).partition(", got ")[0].rstrip(".") + "."
        message = message.replace("INFERENCE_", "VALIDATOR_")
    # Raised outside the handler, so the original exception is not chained.
    raise ValidatorConfigurationError(message)


def _primary_settings() -> InferenceSettings:
    """Return the primary settings, with failures that repeat no configured value."""
    try:
        return get_inference_settings()
    except RuntimeError as exc:
        # A required variable is not set; the message only names it.
        message = str(exc)
    except ValueError:
        message = "The primary INFERENCE_* settings, which the validator starts from, are invalid."
    raise ValidatorConfigurationError(message)


def _validator_settings(primary: InferenceSettings) -> ValidatorSettings:
    inherited = _validator_base(primary)
    generation = inherited.generation
    raw_timeout = _optional(VALIDATOR_TIMEOUT_ENV_VAR)
    raw_temperature = _optional(VALIDATOR_TEMPERATURE_ENV_VAR)
    raw_top_p = _optional(VALIDATOR_TOP_P_ENV_VAR)
    raw_thinking = _optional(VALIDATOR_THINKING_ENV_VAR)
    inference = replace(
        inherited,
        model=_optional(VALIDATOR_MODEL_ENV_VAR) or inherited.model,
        api_key=_optional(VALIDATOR_API_KEY_ENV_VAR) or inherited.api_key,
        timeout_seconds=_parse_float(VALIDATOR_TIMEOUT_ENV_VAR, raw_timeout)
        if raw_timeout
        else DEFAULT_VALIDATOR_TIMEOUT_SECONDS,
        generation=GenerationParameters(
            temperature=_parse_float(VALIDATOR_TEMPERATURE_ENV_VAR, raw_temperature)
            if raw_temperature
            else generation.temperature,
            top_p=_parse_float(VALIDATOR_TOP_P_ENV_VAR, raw_top_p)
            if raw_top_p
            else generation.top_p,
            max_tokens=_int_or_default(VALIDATOR_MAX_TOKENS_ENV_VAR, DEFAULT_VALIDATOR_MAX_TOKENS),
            thinking=_parse_thinking(raw_thinking) if raw_thinking else generation.thinking,
        ),
    )
    return ValidatorSettings(
        inference=inference,
        max_input_tokens=_int_or_default(
            VALIDATOR_MAX_INPUT_TOKENS_ENV_VAR, DEFAULT_VALIDATOR_MAX_INPUT_TOKENS
        ),
        context_window_tokens=_int_or_default(
            VALIDATOR_CONTEXT_WINDOW_ENV_VAR, DEFAULT_VALIDATOR_CONTEXT_WINDOW_TOKENS
        ),
    )


def _validator_base(primary: InferenceSettings) -> InferenceSettings:
    """Return the settings the validator starts from: the primary's, or isolated ones."""
    raw_provider = _optional(VALIDATOR_PROVIDER_ENV_VAR)
    base_url = _optional(VALIDATOR_BASE_URL_ENV_VAR)
    provider = _parse_provider(raw_provider) if raw_provider else primary.provider
    same_endpoint = base_url is None or base_url.rstrip("/") == primary.base_url.rstrip("/")
    if provider == primary.provider and same_endpoint:
        return primary
    model = _optional(VALIDATOR_MODEL_ENV_VAR)
    if base_url is None or model is None:
        raise ValidatorConfigurationError(
            f"The {VALIDATOR_BASE_URL_ENV_VAR} and {VALIDATOR_MODEL_ENV_VAR} environment variables "
            "are required when the validator uses another provider or endpoint."
        )
    # Checked first: the settings' own URL check can repeat parts of a malformed URL.
    if not _is_usable_base_url(base_url):
        raise ValidatorConfigurationError(_MALFORMED_VALIDATOR_URL)
    return InferenceSettings(
        provider=provider,
        base_url=base_url,
        model=model,
        allowed_http_hosts=_allowed_http_hosts(VALIDATOR_ALLOWED_HTTP_HOSTS_ENV_VAR),
    )


def _int_or_default(name: str, default: int) -> int:
    raw = _optional(name)
    return _parse_int(name, raw) if raw else default
