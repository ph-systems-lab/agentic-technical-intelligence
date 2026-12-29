from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.demo.api import require_demo_operator, router
from agentic_technical_intelligence.demo.config import get_demo_settings
from agentic_technical_intelligence.environment import get_app_environment


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    get_demo_settings.cache_clear()
    get_app_environment.cache_clear()
    yield
    get_demo_settings.cache_clear()
    get_app_environment.cache_clear()


def test_demo_router_requires_a_demo_operator_for_every_endpoint() -> None:
    # Router dependencies apply to every endpoint on the router, including future ones.
    assert [dependency.dependency for dependency in router.dependencies] == [require_demo_operator]
    assert [getattr(route, "path", None) for route in router.routes] == [
        "/demo/access",
        "/demo/worker-recovery/{investigation_id}/interruption",
        "/demo/worker-recovery/{investigation_id}",
        "/demo/sse-replay/{investigation_id}",
    ]


@pytest.mark.parametrize("environment", [None, "production"])
def test_api_refuses_to_start_with_demo_mode_outside_development(
    monkeypatch: pytest.MonkeyPatch, environment: str | None
) -> None:
    monkeypatch.setenv("DEMO_MODE_ENABLED", "true")
    if environment is None:
        monkeypatch.delenv("APP_ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("APP_ENVIRONMENT", environment)

    with pytest.raises(ValueError, match="requires APP_ENVIRONMENT=development"), TestClient(app):
        pass


def test_api_refuses_to_start_with_an_unknown_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEMO_MODE_ENABLED", raising=False)
    monkeypatch.setenv("APP_ENVIRONMENT", "staging")

    with pytest.raises(ValueError, match="APP_ENVIRONMENT must be one of"), TestClient(app):
        pass


@pytest.mark.parametrize(
    ("environment", "demo_mode"), [("production", "false"), ("development", "true")]
)
def test_api_starts_with_valid_settings(
    monkeypatch: pytest.MonkeyPatch, environment: str, demo_mode: str
) -> None:
    monkeypatch.setenv("APP_ENVIRONMENT", environment)
    monkeypatch.setenv("DEMO_MODE_ENABLED", demo_mode)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
