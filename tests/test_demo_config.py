from collections.abc import Iterator

import pytest

from agentic_technical_intelligence.demo.config import DemoSettings, get_demo_settings
from agentic_technical_intelligence.environment import AppEnvironment, get_app_environment


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    get_demo_settings.cache_clear()
    get_app_environment.cache_clear()
    yield
    get_demo_settings.cache_clear()
    get_app_environment.cache_clear()


@pytest.mark.parametrize("raw", [None, "", " "])
def test_environment_defaults_to_production(
    monkeypatch: pytest.MonkeyPatch, raw: str | None
) -> None:
    if raw is None:
        monkeypatch.delenv("APP_ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("APP_ENVIRONMENT", raw)

    assert get_app_environment() is AppEnvironment.PRODUCTION


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("development", AppEnvironment.DEVELOPMENT),
        (" Development ", AppEnvironment.DEVELOPMENT),
        ("production", AppEnvironment.PRODUCTION),
    ],
)
def test_environment_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: AppEnvironment
) -> None:
    monkeypatch.setenv("APP_ENVIRONMENT", raw)

    assert get_app_environment() is expected


@pytest.mark.parametrize("raw", ["dev", "demo", "staging", "local"])
def test_environment_rejects_unknown_values(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("APP_ENVIRONMENT", raw)

    with pytest.raises(ValueError, match="APP_ENVIRONMENT must be one of development, production"):
        get_app_environment()


def test_demo_mode_is_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEMO_MODE_ENABLED", raising=False)
    monkeypatch.setenv("APP_ENVIRONMENT", "development")

    assert get_demo_settings() == DemoSettings(enabled=False)
    assert DemoSettings().enabled is False


@pytest.mark.parametrize("raw", ["", " ", "false", "0", "No"])
def test_demo_mode_stays_disabled_unless_enabled(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("DEMO_MODE_ENABLED", raw)
    monkeypatch.setenv("APP_ENVIRONMENT", "development")

    assert get_demo_settings().enabled is False


def test_demo_mode_can_be_enabled_in_development(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE_ENABLED", "true")
    monkeypatch.setenv("APP_ENVIRONMENT", "development")

    assert get_demo_settings() == DemoSettings(enabled=True)


@pytest.mark.parametrize("environment", [None, "", "production"])
def test_demo_mode_cannot_be_enabled_in_production(
    monkeypatch: pytest.MonkeyPatch, environment: str | None
) -> None:
    monkeypatch.setenv("DEMO_MODE_ENABLED", "true")
    if environment is None:
        monkeypatch.delenv("APP_ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("APP_ENVIRONMENT", environment)

    with pytest.raises(ValueError, match="requires APP_ENVIRONMENT=development, got production"):
        get_demo_settings()


def test_demo_mode_cannot_be_enabled_with_an_unknown_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEMO_MODE_ENABLED", "true")
    monkeypatch.setenv("APP_ENVIRONMENT", "staging")

    with pytest.raises(ValueError, match="APP_ENVIRONMENT must be one of"):
        get_demo_settings()


def test_demo_mode_rejects_a_value_that_is_not_a_boolean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE_ENABLED", "enabled")
    monkeypatch.setenv("APP_ENVIRONMENT", "development")

    with pytest.raises(ValueError, match="DEMO_MODE_ENABLED must be true or false"):
        get_demo_settings()
