import logging
import socket
import urllib.request
import uuid
from collections.abc import Iterator
from typing import cast

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY, CollectorRegistry
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity.dependencies import require_engineer
from agentic_technical_intelligence.identity.sessions import AuthenticatedEngineer
from agentic_technical_intelligence.investigations import metrics, processing
from agentic_technical_intelligence.investigations.metrics import (
    WORKER_REGISTRY,
    InvestigationStateCollector,
    execution_attempt,
    record_claim,
)
from agentic_technical_intelligence.worker import main as worker_main
from agentic_technical_intelligence.worker.main import (
    METRICS_PORT_ENV_VAR,
    get_metrics_port,
    start_metrics_server,
)

ENGINEER = AuthenticatedEngineer(id=uuid.uuid4(), email=None, display_name=None)


def _worker_value(name: str, **labels: str) -> float:
    return WORKER_REGISTRY.get_sample_value(name, labels) or 0.0


def _api_value(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _UnavailableDatabase:
    """A session factory whose sessions cannot be opened."""

    def begin(self) -> None:
        raise ConnectionError("database unavailable")


UNAVAILABLE_DATABASE = cast(sessionmaker[Session], _UnavailableDatabase())


@pytest.fixture
def unavailable_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the API's state collector fail fast instead of reaching a configured database."""
    monkeypatch.setattr(metrics, "get_session_factory", _UnavailableDatabase)


# Worker metrics


def test_every_worker_label_value_is_exported_before_its_first_event() -> None:
    # Prometheus's increase() and rate() miss a series' first event unless it starts at zero.
    for kind in metrics.CLAIM_KINDS:
        assert (
            WORKER_REGISTRY.get_sample_value("ati_worker_job_claims_total", {"kind": kind})
            is not None
        )
    for outcome in (*metrics.EXECUTED_OUTCOMES, metrics.OUTCOME_UNAUTHORIZED):
        labels = {"outcome": outcome}
        assert WORKER_REGISTRY.get_sample_value("ati_worker_job_attempts_total", labels) is not None
    for outcome in metrics.EXECUTED_OUTCOMES:
        labels = {"outcome": outcome}
        assert (
            WORKER_REGISTRY.get_sample_value("ati_worker_job_execution_seconds_count", labels)
            is not None
        )


def test_executed_outcomes_match_the_processing_outcomes() -> None:
    assert set(metrics.EXECUTED_OUTCOMES) == {
        processing.ATTEMPT_COMPLETED,
        processing.ATTEMPT_FAILED,
        processing.ATTEMPT_CANCELED,
        processing.ATTEMPT_LEASE_LOST,
        metrics.OUTCOME_ERROR,
    }


def test_execution_attempt_records_outcome_duration_and_active_job() -> None:
    attempts = _worker_value("ati_worker_job_attempts_total", outcome="completed")
    timed = _worker_value("ati_worker_job_execution_seconds_count", outcome="completed")

    with execution_attempt() as attempt:
        assert _worker_value("ati_worker_active_jobs") == 1
        attempt.outcome = "completed"

    assert _worker_value("ati_worker_active_jobs") == 0
    assert _worker_value("ati_worker_job_attempts_total", outcome="completed") == attempts + 1
    assert _worker_value("ati_worker_job_execution_seconds_count", outcome="completed") == (
        timed + 1
    )


def test_execution_attempt_that_raises_is_recorded_as_error() -> None:
    errors = _worker_value("ati_worker_job_attempts_total", outcome="error")

    with pytest.raises(RuntimeError), execution_attempt():
        raise RuntimeError("handler failed")

    assert _worker_value("ati_worker_active_jobs") == 0
    assert _worker_value("ati_worker_job_attempts_total", outcome="error") == errors + 1


def test_record_claim_observes_queue_wait_of_first_claims_only() -> None:
    new = _worker_value("ati_worker_job_claims_total", kind="new")
    recovered = _worker_value("ati_worker_job_claims_total", kind="recovered")
    waits = _worker_value("ati_worker_job_queue_wait_seconds_count")

    record_claim(recovered=False, queue_wait_seconds=2.5)
    record_claim(recovered=True, queue_wait_seconds=None)

    assert _worker_value("ati_worker_job_claims_total", kind="new") == new + 1
    assert _worker_value("ati_worker_job_claims_total", kind="recovered") == recovered + 1
    assert _worker_value("ati_worker_job_queue_wait_seconds_count") == waits + 1


def test_processing_errors_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    errors = _worker_value("ati_worker_processing_errors_total")

    def failing_process_next_job(*_args: object, **_kwargs: object) -> bool:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(worker_main, "process_next_job", failing_process_next_job)
    assert worker_main._process_next_job_safely(sessionmaker(), worker_main.ShutdownFlag(), 30) is (
        False
    )

    assert _worker_value("ati_worker_processing_errors_total") == errors + 1


# Worker metrics endpoint


@pytest.mark.parametrize("value", ["", "  "])
def test_metrics_port_is_optional(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(METRICS_PORT_ENV_VAR, value)
    assert get_metrics_port() is None


def test_metrics_port_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(METRICS_PORT_ENV_VAR, "9101")
    assert get_metrics_port() == 9101


@pytest.mark.parametrize("value", ["0", "65536", "-1", "abc", "9101.5"])
def test_invalid_metrics_port_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(METRICS_PORT_ENV_VAR, value)
    with pytest.raises(ValueError, match=METRICS_PORT_ENV_VAR):
        get_metrics_port()


def test_worker_serves_only_worker_metrics_on_loopback() -> None:
    port = _free_port()
    start_metrics_server(port)

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        body = response.read().decode()

    assert response.status == 200
    assert "ati_worker_active_jobs" in body
    assert "ati_worker_job_attempts_total" in body
    assert "ati_api_requests" not in body
    assert "ati_jobs" not in body


def test_worker_continues_without_metrics_if_the_port_is_taken(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with caplog.at_level(logging.WARNING):
            start_metrics_server(port)

    assert f"Cannot serve metrics on 127.0.0.1:{port}; continuing without them" in caplog.text


# Investigation state collector


def test_state_collector_does_not_query_the_database_when_registered() -> None:
    CollectorRegistry().register(InvestigationStateCollector(UNAVAILABLE_DATABASE))


def test_state_collector_reports_only_that_it_is_down_when_the_database_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = CollectorRegistry()
    registry.register(InvestigationStateCollector(UNAVAILABLE_DATABASE))

    with caplog.at_level(logging.WARNING):
        families = list(registry.collect())

    assert [family.name for family in families] == ["ati_investigation_state_up"]
    assert registry.get_sample_value("ati_investigation_state_up") == 0
    # Logged by type only: database errors can contain connection details.
    assert "ConnectionError" in caplog.text
    assert "database unavailable" not in caplog.text


# API metrics


class _UnusedSession:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"Database session was used unexpectedly: {name}")


@pytest.fixture
def client(unavailable_database: None) -> Iterator[TestClient]:
    # Requests with malformed IDs are rejected before reaching the database.
    app.dependency_overrides[get_session] = _UnusedSession
    app.dependency_overrides[require_engineer] = lambda: ENGINEER
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def test_api_serves_metrics_in_prometheus_format(client: TestClient) -> None:
    client.get("/health")

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert 'ati_api_requests_total{method="GET",route="/health",status="200"}' in response.text
    assert "ati_investigation_state_up 0.0" in response.text
    assert "ati_worker_" not in response.text


def test_api_metrics_are_not_in_the_openapi_schema(client: TestClient) -> None:
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_api_request_metrics_label_routes_by_template_not_by_path(client: TestClient) -> None:
    template = "/investigations/{investigation_id}"
    before = _api_value("ati_api_requests_total", method="GET", route=template, status="422")

    client.get("/investigations/not-a-uuid")
    client.get("/investigations/also-not-a-uuid")

    after = _api_value("ati_api_requests_total", method="GET", route=template, status="422")
    assert after == before + 2
    assert "not-a-uuid" not in client.get("/metrics").text


def test_api_request_metrics_bound_unmatched_paths_and_unknown_methods(client: TestClient) -> None:
    unmatched = _api_value("ati_api_requests_total", method="GET", route="unmatched", status="404")
    other = _api_value("ati_api_requests_total", method="other", route="/health", status="405")

    client.get("/no-such-path/12345")
    client.request("PROPFIND", "/health")

    assert (
        _api_value("ati_api_requests_total", method="GET", route="unmatched", status="404")
        == unmatched + 1
    )
    assert (
        _api_value("ati_api_requests_total", method="other", route="/health", status="405")
        == other + 1
    )
    assert "no-such-path" not in client.get("/metrics").text
