import logging
import os
from collections.abc import Iterator

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentic_technical_intelligence.identity import config as identity_config
from agentic_technical_intelligence.identity.oidc import get_oidc_client
from agentic_technical_intelligence.investigations.feedback_publication import (
    PHOENIX_BASE_URL_ENV_VAR,
)
from agentic_technical_intelligence.logging_config import APP_LOGGER_NAME
from agentic_technical_intelligence.telemetry import CAPTURE_CONTENT_ENV_VAR, ENDPOINT_ENV_VARS

# The prefixes of the inference settings a developer's .env may set, such as INFERENCE_PROVIDER.
INFERENCE_ENV_VAR_PREFIXES = ("INFERENCE_", "VALIDATOR_")

# Authentication settings a developer's .env may set; tests that need one set it themselves.
AUTH_ENV_VARS = (
    identity_config.OIDC_ISSUER_ENV_VAR,
    identity_config.OIDC_CLIENT_ID_ENV_VAR,
    identity_config.OIDC_CLIENT_SECRET_ENV_VAR,
    identity_config.OIDC_REDIRECT_URI_ENV_VAR,
    identity_config.OIDC_ALLOW_LOOPBACK_HTTP_ENV_VAR,
    identity_config.OIDC_POST_LOGOUT_REDIRECT_URI_ENV_VAR,
    identity_config.SESSION_LIFETIME_ENV_VAR,
    identity_config.SESSION_COOKIE_SECURE_ENV_VAR,
    identity_config.POST_LOGIN_REDIRECT_PATH_ENV_VAR,
    identity_config.LOGIN_ERROR_REDIRECT_PATH_ENV_VAR,
)


@pytest.fixture(autouse=True)
def default_auth_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run every test with the default authentication settings, whatever the local .env sets."""
    for name in AUTH_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    cached = (
        identity_config.get_oidc_settings,
        identity_config.get_session_settings,
        get_oidc_client,
    )
    for settings in cached:
        settings.cache_clear()
    yield
    for settings in cached:
        settings.cache_clear()


@pytest.fixture(autouse=True)
def restore_application_logger() -> Iterator[None]:
    """Undo configure_logging after tests that start an entry point in-process.

    configure_logging stops application records from propagating to the root logger,
    where pytest's caplog handler listens, so leaving it configured would hide them
    from later tests.
    """
    logger = logging.getLogger(APP_LOGGER_NAME)
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    try:
        yield
    finally:
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


@pytest.fixture(autouse=True)
def default_tracing_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test without trace export, feedback publication, or a content capture setting."""
    for name in (*ENDPOINT_ENV_VARS, CAPTURE_CONTENT_ENV_VAR, PHOENIX_BASE_URL_ENV_VAR):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def default_inference_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test, and the subprocesses it starts, without the local inference settings.

    Tests that need inference settings set them themselves.
    """
    for name in [name for name in os.environ if name.startswith(INFERENCE_ENV_VAR_PREFIXES)]:
        monkeypatch.delenv(name)


# OpenTelemetry allows setting the global tracer provider only once per process.
_SPAN_EXPORTER = InMemorySpanExporter()
_TRACER_PROVIDER = TracerProvider()
_TRACER_PROVIDER.add_span_processor(SimpleSpanProcessor(_SPAN_EXPORTER))


@pytest.fixture
def span_exporter() -> Iterator[InMemorySpanExporter]:
    """Record the spans ended during the test in memory."""
    if trace.get_tracer_provider() is not _TRACER_PROVIDER:
        trace.set_tracer_provider(_TRACER_PROVIDER)
    _SPAN_EXPORTER.clear()
    yield _SPAN_EXPORTER
    _SPAN_EXPORTER.clear()
