import pytest

from agentic_technical_intelligence.inference.config import (
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_VLLM_BASE_URL,
    GenerationParameters,
    InferenceSettings,
    ProviderName,
    get_inference_settings,
)
from agentic_technical_intelligence.inference.factory import create_inference_provider
from agentic_technical_intelligence.inference.openai_compatible import OpenAICompatibleProvider

ENV_VARS = [
    "INFERENCE_PROVIDER",
    "INFERENCE_BASE_URL",
    "INFERENCE_MODEL",
    "INFERENCE_API_KEY",
    "INFERENCE_TIMEOUT_SECONDS",
    "INFERENCE_TEMPERATURE",
    "INFERENCE_TOP_P",
    "INFERENCE_MAX_TOKENS",
    "INFERENCE_THINKING",
    "INFERENCE_ALLOWED_HTTP_HOSTS",
]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_vllm_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_MODEL", "Qwen/Qwen3-8B-AWQ")

    settings = get_inference_settings()

    assert settings == InferenceSettings(
        provider="vllm",
        base_url=DEFAULT_VLLM_BASE_URL,
        model="Qwen/Qwen3-8B-AWQ",
        api_key=None,
        timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
        generation=GenerationParameters(),
    )


def test_all_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_PROVIDER", "openai_compatible")
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://inference.example.com/v1")
    monkeypatch.setenv("INFERENCE_MODEL", "hosted-model")
    monkeypatch.setenv("INFERENCE_API_KEY", "sk-secret")
    monkeypatch.setenv("INFERENCE_TIMEOUT_SECONDS", "30.5")
    monkeypatch.setenv("INFERENCE_TEMPERATURE", "0.2")
    monkeypatch.setenv("INFERENCE_TOP_P", "0.9")
    monkeypatch.setenv("INFERENCE_MAX_TOKENS", "2048")

    settings = get_inference_settings()

    assert settings == InferenceSettings(
        provider="openai_compatible",
        base_url="https://inference.example.com/v1",
        model="hosted-model",
        api_key="sk-secret",
        timeout_seconds=30.5,
        generation=GenerationParameters(temperature=0.2, top_p=0.9, max_tokens=2048),
    )


def test_api_key_is_not_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_MODEL", "model")
    monkeypatch.setenv("INFERENCE_API_KEY", "sk-secret")

    assert "sk-secret" not in repr(get_inference_settings())


def test_model_is_required() -> None:
    with pytest.raises(RuntimeError, match="INFERENCE_MODEL"):
        get_inference_settings()


def test_alternative_provider_requires_explicit_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_PROVIDER", "openai_compatible")
    monkeypatch.setenv("INFERENCE_MODEL", "model")

    with pytest.raises(RuntimeError, match="INFERENCE_BASE_URL"):
        get_inference_settings()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("INFERENCE_PROVIDER", "ollama"),
        ("INFERENCE_TIMEOUT_SECONDS", "soon"),
        ("INFERENCE_TIMEOUT_SECONDS", "0"),
        ("INFERENCE_TIMEOUT_SECONDS", "inf"),
        ("INFERENCE_TEMPERATURE", "-0.1"),
        ("INFERENCE_TEMPERATURE", "nan"),
        ("INFERENCE_TOP_P", "0"),
        ("INFERENCE_TOP_P", "1.5"),
        ("INFERENCE_MAX_TOKENS", "0"),
        ("INFERENCE_MAX_TOKENS", "1.5"),
        ("INFERENCE_THINKING", "yes"),
        ("INFERENCE_THINKING", "1"),
        ("INFERENCE_BASE_URL", "127.0.0.1:8000/v1"),
        ("INFERENCE_BASE_URL", "ftp://127.0.0.1/v1"),
        ("INFERENCE_BASE_URL", "http://user:pass@127.0.0.1:8000/v1"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv("INFERENCE_MODEL", "model")
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError):
        get_inference_settings()


@pytest.mark.parametrize("provider", ["vllm", "openai_compatible"])
@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://inference.example.com/v1", True),
        ("http://localhost:8000/v1", True),
        ("http://127.0.0.1:8000/v1", True),
        ("http://[::1]:8000/v1", True),
        ("http://vllm:8000/v1", True),
        ("http://gpu-host.internal:9000/v1", True),
        ("http://VLLM:8000/v1", True),
        ("http://inference.example.com/v1", False),
        ("http://8.8.8.8:8000/v1", False),
        ("http://vllm:9999/v1", True),
        ("http://gpu-host.internal:8000/v1", False),
    ],
)
def test_plain_http_requires_loopback_or_allowed_host(
    provider: ProviderName, url: str, allowed: bool
) -> None:
    # "vllm" is allowed on any port; "gpu-host.internal" only on port 9000.
    allowed_hosts = frozenset({"vllm", "gpu-host.internal:9000"})

    def build() -> InferenceSettings:
        return InferenceSettings(
            provider=provider, base_url=url, model="model", allowed_http_hosts=allowed_hosts
        )

    if allowed:
        assert build().base_url == url
    else:
        with pytest.raises(ValueError, match="HTTPS"):
            build()


def test_public_http_url_is_rejected_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_MODEL", "model")
    monkeypatch.setenv("INFERENCE_BASE_URL", "http://vllm:8000/v1")

    with pytest.raises(ValueError, match="INFERENCE_ALLOWED_HTTP_HOSTS"):
        get_inference_settings()


def test_allowed_http_hosts_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_MODEL", "model")
    monkeypatch.setenv("INFERENCE_BASE_URL", "http://vllm:8000/v1")
    monkeypatch.setenv("INFERENCE_ALLOWED_HTTP_HOSTS", " VLLM:8000 , other ,")

    settings = get_inference_settings()

    assert settings.allowed_http_hosts == frozenset({"vllm:8000", "other"})


@pytest.mark.parametrize(
    ("provider", "url"),
    [("vllm", DEFAULT_VLLM_BASE_URL), ("openai_compatible", "https://inference.example.com/v1")],
)
def test_factory_creates_provider_for_each_supported_provider(
    provider: ProviderName, url: str
) -> None:
    settings = InferenceSettings(provider=provider, base_url=url, model="model")

    assert isinstance(create_inference_provider(settings), OpenAICompatibleProvider)


@pytest.mark.parametrize(
    ("raw", "thinking"), [("true", True), ("FALSE", False), (" false ", False), ("", None)]
)
def test_thinking_from_environment(
    monkeypatch: pytest.MonkeyPatch, raw: str, thinking: bool | None
) -> None:
    monkeypatch.setenv("INFERENCE_MODEL", "model")
    monkeypatch.setenv("INFERENCE_THINKING", raw)

    assert get_inference_settings().generation.thinking is thinking


def test_thinking_is_unset_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_MODEL", "model")

    assert get_inference_settings().generation.thinking is None


@pytest.mark.parametrize("thinking", [True, False])
def test_thinking_is_rejected_for_other_providers(thinking: bool) -> None:
    with pytest.raises(ValueError, match="INFERENCE_THINKING"):
        InferenceSettings(
            provider="openai_compatible",
            base_url="https://inference.example.com/v1",
            model="model",
            generation=GenerationParameters(thinking=thinking),
        )


def test_thinking_from_environment_is_rejected_for_other_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERENCE_PROVIDER", "openai_compatible")
    monkeypatch.setenv("INFERENCE_BASE_URL", "https://inference.example.com/v1")
    monkeypatch.setenv("INFERENCE_MODEL", "model")
    monkeypatch.setenv("INFERENCE_THINKING", "true")

    with pytest.raises(ValueError, match="vllm provider"):
        get_inference_settings()
