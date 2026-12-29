import asyncio
import json
import logging

import httpx2
import pytest

from agentic_technical_intelligence.inference.config import (
    DEFAULT_VALIDATOR_TIMEOUT_SECONDS,
    GenerationParameters,
    InferenceSettings,
    ValidatorConfigurationError,
    ValidatorSettings,
    get_inference_settings,
    get_validator_settings,
)
from agentic_technical_intelligence.inference.openai_compatible import OpenAICompatibleProvider
from agentic_technical_intelligence.inference.provider import (
    ChatMessage,
    UntrustedInferenceDestinationError,
)
from agentic_technical_intelligence.investigations import tool_execution

PRIMARY_URL = "https://inference.example.com/team-a/v1"
PRIMARY_KEY = "sk-primary"
VALIDATOR_KEY = "sk-validator"


@pytest.fixture(autouse=True)
def primary_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure every primary setting; conftest removes any others."""
    _set(
        monkeypatch,
        INFERENCE_PROVIDER="vllm",
        INFERENCE_BASE_URL=PRIMARY_URL,
        INFERENCE_MODEL="primary-model",
        INFERENCE_API_KEY=PRIMARY_KEY,
        INFERENCE_TIMEOUT_SECONDS="45",
        INFERENCE_TEMPERATURE="0.3",
        INFERENCE_TOP_P="0.95",
        INFERENCE_MAX_TOKENS="999",
        INFERENCE_THINKING="true",
        INFERENCE_ALLOWED_HTTP_HOSTS="vllm",
    )


@pytest.fixture(autouse=True)
def resolved_addresses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Resolve every plain HTTP host to the returned addresses, which tests may replace."""
    addresses = ["172.19.0.5"]

    async def resolve(_host: str, _port: int) -> list[str]:
        return list(addresses)

    monkeypatch.setattr(tool_execution, "_resolve", resolve)
    return addresses


def _set(monkeypatch: pytest.MonkeyPatch, **variables: str) -> None:
    for name, value in variables.items():
        monkeypatch.setenv(name, value)


def _sent_request(settings: InferenceSettings) -> httpx2.Request:
    """Return the request the real adapter sends with the settings."""
    requests: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        body = {"model": "m", "choices": [{"message": {"content": "ok"}}]}
        return httpx2.Response(200, json=body)

    provider = OpenAICompatibleProvider(settings, httpx2.MockTransport(handler))
    asyncio.run(provider.generate([ChatMessage("user", "hello")]))
    [request] = requests
    return request


def test_defaults_to_primary_settings_with_its_own_token_limits_and_timeout() -> None:
    settings = get_validator_settings()

    assert settings == ValidatorSettings(
        inference=InferenceSettings(
            provider="vllm",
            base_url=PRIMARY_URL,
            model="primary-model",
            api_key=PRIMARY_KEY,
            # Never the primary timeout of 45 seconds.
            timeout_seconds=300,
            generation=GenerationParameters(
                temperature=0.3, top_p=0.95, max_tokens=8192, thinking=True
            ),
            allowed_http_hosts=frozenset({"vllm"}),
        ),
        max_input_tokens=8000,
        context_window_tokens=16384,
    )
    assert DEFAULT_VALIDATOR_TIMEOUT_SECONDS == 300


def test_default_token_limits_fit_the_default_window() -> None:
    settings = ValidatorSettings(
        inference=InferenceSettings(
            provider="vllm",
            base_url=PRIMARY_URL,
            model="m",
            generation=GenerationParameters(max_tokens=8192),
        )
    )

    assert settings.max_input_tokens + 8192 <= settings.context_window_tokens


def test_validator_variables_do_not_change_primary_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = get_inference_settings()
    _set(
        monkeypatch,
        VALIDATOR_PROVIDER="openai_compatible",
        VALIDATOR_BASE_URL="https://validator.example.com/v1",
        VALIDATOR_MODEL="validator-model",
        VALIDATOR_API_KEY=VALIDATOR_KEY,
        VALIDATOR_MAX_TOKENS="100",
        VALIDATOR_TIMEOUT_SECONDS="invalid",
    )

    assert get_inference_settings() == before
    assert before.generation.max_tokens == 999


def test_overrides_on_the_primary_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(
        monkeypatch,
        VALIDATOR_MODEL="validator-model",
        VALIDATOR_API_KEY=VALIDATOR_KEY,
        VALIDATOR_TIMEOUT_SECONDS="60",
        VALIDATOR_TEMPERATURE="0",
        VALIDATOR_TOP_P="1",
        VALIDATOR_MAX_TOKENS="2048",
        VALIDATOR_THINKING="false",
        VALIDATOR_MAX_INPUT_TOKENS="30000",
        VALIDATOR_CONTEXT_WINDOW_TOKENS="32768",
    )

    settings = get_validator_settings()

    assert settings.max_input_tokens == 30000
    assert settings.context_window_tokens == 32768
    assert settings.inference.timeout_seconds == 60
    request = _sent_request(settings.inference)
    assert str(request.url) == f"{PRIMARY_URL}/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {VALIDATOR_KEY}"
    payload = json.loads(request.content)
    del payload["messages"]
    assert payload == {
        "model": "validator-model",
        "stream": False,
        "temperature": 0,
        "top_p": 1,
        "max_completion_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
    }


@pytest.mark.parametrize("url", [None, "", PRIMARY_URL, f"{PRIMARY_URL}/"])
def test_primary_credential_is_sent_to_the_primary_endpoint(
    monkeypatch: pytest.MonkeyPatch, url: str | None
) -> None:
    if url is not None:
        monkeypatch.setenv("VALIDATOR_BASE_URL", url)

    request = _sent_request(get_validator_settings().inference)

    assert str(request.url) == f"{PRIMARY_URL}/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {PRIMARY_KEY}"


OTHER_ENDPOINTS = {
    "host": {"VALIDATOR_BASE_URL": "https://validator.example.com/team-a/v1"},
    "path": {"VALIDATOR_BASE_URL": "https://inference.example.com/team-b/v1"},
    "path-case": {"VALIDATOR_BASE_URL": "https://inference.example.com/Team-A/v1"},
    "subpath": {"VALIDATOR_BASE_URL": f"{PRIMARY_URL}/validator"},
    "port": {"VALIDATOR_BASE_URL": "https://inference.example.com:8443/team-a/v1"},
    "scheme": {
        "VALIDATOR_BASE_URL": "http://inference.example.com/team-a/v1",
        "VALIDATOR_ALLOWED_HTTP_HOSTS": "inference.example.com",
    },
    "provider": {"VALIDATOR_BASE_URL": PRIMARY_URL, "VALIDATOR_PROVIDER": "openai_compatible"},
}


@pytest.mark.parametrize("endpoint", OTHER_ENDPOINTS.values(), ids=OTHER_ENDPOINTS)
def test_another_endpoint_inherits_no_endpoint_settings(
    monkeypatch: pytest.MonkeyPatch, endpoint: dict[str, str]
) -> None:
    _set(monkeypatch, VALIDATOR_MODEL="validator-model", **endpoint)

    settings = get_validator_settings().inference

    assert settings.api_key is None
    assert settings.timeout_seconds == DEFAULT_VALIDATOR_TIMEOUT_SECONDS
    assert settings.generation == GenerationParameters(max_tokens=8192)
    own_hosts = endpoint.get("VALIDATOR_ALLOWED_HTTP_HOSTS")
    assert settings.allowed_http_hosts == (frozenset({own_hosts}) if own_hosts else frozenset())
    request = _sent_request(settings)
    destination = httpx2.URL(f"{endpoint['VALIDATOR_BASE_URL']}/chat/completions")
    assert request.headers["Host"] == destination.netloc.decode()
    # Plain HTTP is sent to the checked address; HTTPS to the host itself.
    if destination.scheme == "http":
        destination = destination.copy_with(host="172.19.0.5")
    assert request.url == destination
    assert "Authorization" not in request.headers
    assert PRIMARY_KEY not in str(request.headers.raw)
    payload = json.loads(request.content)
    assert set(payload) == {"model", "messages", "stream", "max_completion_tokens"}
    assert payload["max_completion_tokens"] == 8192
    assert payload["model"] == "validator-model"


@pytest.mark.parametrize("primary_provider", ["vllm", "openai_compatible"])
def test_another_endpoint_keeps_the_primary_provider_unless_overridden(
    monkeypatch: pytest.MonkeyPatch, primary_provider: str
) -> None:
    _set(
        monkeypatch,
        INFERENCE_PROVIDER=primary_provider,
        INFERENCE_THINKING="",
        VALIDATOR_BASE_URL="https://validator.example.com/v1",
        VALIDATOR_MODEL="validator-model",
    )

    settings = get_validator_settings().inference

    assert settings.provider == primary_provider
    assert settings.api_key is None
    assert settings.generation == GenerationParameters(max_tokens=8192)


def test_another_endpoint_uses_its_own_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(
        monkeypatch,
        VALIDATOR_BASE_URL="https://inference.example.com/team-b/v1",
        VALIDATOR_MODEL="validator-model",
        VALIDATOR_API_KEY=VALIDATOR_KEY,
    )

    settings = get_validator_settings()

    request = _sent_request(settings.inference)
    assert str(request.url) == "https://inference.example.com/team-b/v1/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {VALIDATOR_KEY}"
    assert VALIDATOR_KEY not in repr(settings)


@pytest.mark.parametrize(
    "variables",
    [
        {"VALIDATOR_BASE_URL": "https://validator.example.com/v1"},
        {"VALIDATOR_PROVIDER": "openai_compatible", "VALIDATOR_MODEL": "validator-model"},
    ],
    ids=["no-model", "no-url"],
)
def test_another_endpoint_requires_its_url_and_model(
    monkeypatch: pytest.MonkeyPatch, variables: dict[str, str]
) -> None:
    _set(monkeypatch, **variables)

    with pytest.raises(ValidatorConfigurationError, match="VALIDATOR_BASE_URL and VALIDATOR_MODEL"):
        get_validator_settings()


def test_another_endpoint_does_not_use_the_primary_http_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, VALIDATOR_BASE_URL="http://vllm:9000/v1", VALIDATOR_MODEL="m")

    # The error names the variable that must be corrected, not the primary one.
    with pytest.raises(ValidatorConfigurationError, match="listed in VALIDATOR_ALLOWED_HTTP_HOSTS"):
        get_validator_settings()


def test_allowed_http_endpoint_must_resolve_to_a_trusted_address(
    monkeypatch: pytest.MonkeyPatch, resolved_addresses: list[str]
) -> None:
    resolved_addresses[:] = ["8.8.8.8"]
    _set(
        monkeypatch,
        VALIDATOR_BASE_URL="http://validator:9000/v1",
        VALIDATOR_MODEL="m",
        VALIDATOR_ALLOWED_HTTP_HOSTS="validator:9000",
    )

    with pytest.raises(UntrustedInferenceDestinationError):
        _sent_request(get_validator_settings().inference)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("VALIDATOR_PROVIDER", "ollama"),
        ("VALIDATOR_TIMEOUT_SECONDS", "0"),
        ("VALIDATOR_TIMEOUT_SECONDS", "inf"),
        ("VALIDATOR_TEMPERATURE", "warm"),
        ("VALIDATOR_TOP_P", "1.5"),
        ("VALIDATOR_THINKING", "yes"),
        ("VALIDATOR_MAX_TOKENS", "0"),
        ("VALIDATOR_MAX_INPUT_TOKENS", "0"),
        ("VALIDATOR_MAX_INPUT_TOKENS", "many"),
        ("VALIDATOR_CONTEXT_WINDOW_TOKENS", "-1"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidatorConfigurationError) as raised:
        get_validator_settings()

    assert "INFERENCE_" not in str(raised.value)


@pytest.mark.parametrize(("response_tokens", "fits"), [("8384", True), ("8385", False)])
def test_input_budget_and_response_allowance_must_fit_the_window(
    monkeypatch: pytest.MonkeyPatch, response_tokens: str, fits: bool
) -> None:
    monkeypatch.setenv("VALIDATOR_MAX_TOKENS", response_tokens)

    if fits:
        assert get_validator_settings().inference.generation.max_tokens == 8384
    else:
        with pytest.raises(ValidatorConfigurationError, match="VALIDATOR_CONTEXT_WINDOW_TOKENS"):
            get_validator_settings()


def test_older_input_budget_without_a_response_allowance_no_longer_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VALIDATOR_MAX_INPUT_TOKENS", "12000")

    with pytest.raises(ValidatorConfigurationError) as raised:
        get_validator_settings()

    assert str(raised.value) == (
        "VALIDATOR_MAX_INPUT_TOKENS (12000) plus VALIDATOR_MAX_TOKENS (8192) must not exceed "
        "VALIDATOR_CONTEXT_WINDOW_TOKENS (16384)."
    )


@pytest.mark.parametrize(
    ("reconciliation", "budget"),
    [
        ({}, (8000, 8192, 16384)),
        (
            {"VALIDATOR_MAX_INPUT_TOKENS": "8000", "VALIDATOR_MAX_TOKENS": "8192"},
            (8000, 8192, 16384),
        ),
        (
            {"VALIDATOR_MAX_INPUT_TOKENS": "12000", "VALIDATOR_MAX_TOKENS": "4096"},
            (12000, 4096, 16384),
        ),
        (
            {"VALIDATOR_MAX_INPUT_TOKENS": "12000", "VALIDATOR_CONTEXT_WINDOW_TOKENS": "24576"},
            (12000, 8192, 24576),
        ),
    ],
    ids=["both-empty", "new-defaults", "old-budget", "larger-window"],
)
def test_documented_reconciliations_of_an_older_input_budget_fit(
    monkeypatch: pytest.MonkeyPatch,
    reconciliation: dict[str, str],
    budget: tuple[int, int, int],
) -> None:
    _set(monkeypatch, **reconciliation)

    settings = get_validator_settings()

    effective = (
        settings.max_input_tokens,
        settings.inference.generation.max_tokens,
        settings.context_window_tokens,
    )
    assert effective == budget


SECRET = "s3cr3t"
MALFORMED_URLS = {
    "nonnumeric-port": f"https://{SECRET}:port/v1",
    "port-out-of-range": f"https://{SECRET}:99999/v1",
    "port-zero": f"https://{SECRET}:0/v1",
    "bracket": f"https://[{SECRET}/v1",
    "control-character": f"https://{SECRET}\x01/v1",
    "nfkc": f"https://user:{SECRET}\u2100@example.com/v1",
    "query": f"https://example.com/v1?api_key={SECRET}",
    "empty-query": f"https://example.com/{SECRET}/v1?",
    "fragment": f"https://example.com/v1#{SECRET}",
    "empty-fragment": f"https://example.com/{SECRET}/v1#",
    "space-in-host": f"https://{SECRET} host/v1",
    "space-in-path": f"https://example.com/{SECRET} /v1",
    "backslash": f"https://example.com\\{SECRET}/v1",
    "encoded-host": f"https://{SECRET}%2eexample.com/v1",
    "undecodable": f"https://example.com/{SECRET}\udc80/v1",
}


def _assert_rejected_without_exposure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> str:
    """Check that the configuration fails before any request, exposing no secret."""
    caplog.set_level(logging.DEBUG)
    requests: list[object] = []

    async def post(*args: object, **_kwargs: object) -> None:
        requests.append(args)

    monkeypatch.setattr(httpx2.AsyncClient, "post", post)

    with pytest.raises(ValidatorConfigurationError) as raised:
        provider = OpenAICompatibleProvider(get_validator_settings().inference)
        asyncio.run(provider.generate([ChatMessage("user", "hello")]))

    assert requests == []
    error = raised.value
    # Nothing is chained, not even suppressed: error reporters may read it anyway.
    assert error.__cause__ is None
    assert error.__context__ is None
    assert SECRET not in repr(error)
    assert SECRET not in caplog.text
    return str(error)


@pytest.mark.parametrize("url", MALFORMED_URLS.values(), ids=MALFORMED_URLS)
@pytest.mark.parametrize("inherited", [False, True], ids=["explicit", "inherited"])
def test_malformed_base_url_is_rejected_without_exposure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, inherited: bool, url: str
) -> None:
    if inherited:
        monkeypatch.setenv("INFERENCE_BASE_URL", url)
    else:
        _set(monkeypatch, VALIDATOR_BASE_URL=url, VALIDATOR_MODEL="validator-model")

    message = _assert_rejected_without_exposure(monkeypatch, caplog)

    # The primary loader itself rejects some inherited URLs.
    assert "base URL is malformed" in message or (inherited and "primary INFERENCE_*" in message)


@pytest.mark.parametrize("name", ["VALIDATOR_BASE_URL", "INFERENCE_BASE_URL"])
def test_credentials_in_base_url_are_rejected_without_exposure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str
) -> None:
    _set(monkeypatch, VALIDATOR_MODEL="validator-model")
    monkeypatch.setenv(name, f"https://user:{SECRET}@example.com/v1")

    _assert_rejected_without_exposure(monkeypatch, caplog)


@pytest.mark.parametrize("name", ["VALIDATOR_API_KEY", "INFERENCE_API_KEY"])
@pytest.mark.parametrize("suffix", ["é", "\nx", "\x7f", "\udc80"])
def test_unusable_api_key_is_rejected_without_exposure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str, suffix: str
) -> None:
    monkeypatch.setenv(name, SECRET + suffix)

    assert "printable ASCII" in _assert_rejected_without_exposure(monkeypatch, caplog)


@pytest.mark.parametrize("name", ["VALIDATOR_MODEL", "INFERENCE_MODEL"])
def test_unencodable_model_is_rejected(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str
) -> None:
    monkeypatch.setenv(name, "model\udc80")

    assert "validator's model" in _assert_rejected_without_exposure(monkeypatch, caplog)


PARSED_SETTINGS = ("PROVIDER", "TIMEOUT_SECONDS", "TEMPERATURE", "TOP_P", "THINKING", "MAX_TOKENS")


@pytest.mark.parametrize(
    "name",
    [
        *(f"INFERENCE_{setting}" for setting in PARSED_SETTINGS),
        *(f"VALIDATOR_{setting}" for setting in PARSED_SETTINGS),
        "VALIDATOR_MAX_INPUT_TOKENS",
        "VALIDATOR_CONTEXT_WINDOW_TOKENS",
    ],
)
def test_unparsable_value_is_rejected_without_exposure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str
) -> None:
    # A secret pasted into the wrong variable, including one that resembles the message.
    monkeypatch.setenv(name, f"{SECRET}, got {SECRET}")

    message = _assert_rejected_without_exposure(monkeypatch, caplog)

    assert (name if name.startswith("VALIDATOR_") else "primary INFERENCE_*") in message


def test_missing_primary_setting_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("INFERENCE_MODEL")

    assert "INFERENCE_MODEL" in _assert_rejected_without_exposure(monkeypatch, caplog)


def test_primary_loader_behavior_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    for url in ("https://inference.example.com:port/v1", "https://inference.example.com/v1?a=b"):
        monkeypatch.setenv("INFERENCE_BASE_URL", url)
        assert get_inference_settings().base_url == url

    monkeypatch.setenv("INFERENCE_TIMEOUT_SECONDS", "soon")
    with pytest.raises(ValueError, match="INFERENCE_TIMEOUT_SECONDS must be a number, got 'soon'"):
        get_inference_settings()
    monkeypatch.delenv("INFERENCE_MODEL")
    with pytest.raises(RuntimeError, match="INFERENCE_MODEL"):
        get_inference_settings()


@pytest.mark.parametrize(
    "url",
    [
        "https://bücher.example/v1",
        "https://xn--bcher-kva.example/v1",
        "https://gpu_host.example:8443/a-b/v1/",
        "http://[::1]:8000/v1",
        "http://127.0.0.1:8002/v1",
        "http://localhost:8002",
    ],
)
def test_valid_base_urls_are_accepted(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    _set(monkeypatch, VALIDATOR_BASE_URL=url, VALIDATOR_MODEL="validator-model")

    assert get_validator_settings().inference.base_url == url
