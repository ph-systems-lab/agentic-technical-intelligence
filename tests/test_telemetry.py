import socket
import time

import pytest
from openinference.instrumentation import using_session
from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import SpanAttributes
from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentic_technical_intelligence import telemetry


@pytest.mark.parametrize(("value", "expected"), [("", True), ("true", True), (" FALSE ", False)])
def test_capture_content_reads_the_switch(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", value)

    assert telemetry.capture_content() is expected


def test_capture_content_defaults_to_true_for_the_synthetic_demo() -> None:
    assert telemetry.capture_content() is True


@pytest.mark.parametrize("value", ["1", "yes", "off"])
def test_capture_content_rejects_other_values(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", value)

    with pytest.raises(ValueError, match="OTEL_CAPTURE_CONTENT must be true or false"):
        telemetry.capture_content()


def _record_content_span() -> None:
    tracer = telemetry.get_tracer(__name__)
    with tracer.start_as_current_span("llm") as span:
        span.set_attribute(SpanAttributes.INPUT_VALUE, "customer prompt")
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, "model response")
        span.set_attribute(SpanAttributes.LLM_MODEL_NAME, "test-model")


def test_tracer_records_content_when_capture_is_enabled(
    span_exporter: InMemorySpanExporter,
) -> None:
    _record_content_span()

    [span] = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[SpanAttributes.INPUT_VALUE] == "customer prompt"
    assert span.attributes[SpanAttributes.OUTPUT_VALUE] == "model response"


def test_tracer_records_only_metadata_when_capture_is_disabled(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "false")

    _record_content_span()

    [span] = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert "customer prompt" not in span.attributes.values()
    assert "model response" not in span.attributes.values()
    assert span.attributes[SpanAttributes.LLM_MODEL_NAME] == "test-model"


@pytest.mark.parametrize("capture", ["true", "false"])
def test_trace_config_hides_all_content_only_when_capture_is_disabled(
    monkeypatch: pytest.MonkeyPatch, capture: str
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", capture)
    hidden = capture == "false"

    config = telemetry.get_trace_config()

    assert config.hide_inputs is hidden
    assert config.hide_outputs is hidden
    assert config.hide_input_messages is hidden
    assert config.hide_output_messages is hidden
    assert config.hide_retrieval_documents is hidden


def test_tracer_adds_the_session_id_from_context(span_exporter: InMemorySpanExporter) -> None:
    with using_session("investigation-1"):
        _record_content_span()

    [span] = span_exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes[SpanAttributes.SESSION_ID] == "investigation-1"


def test_configure_tracing_is_disabled_without_an_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_provider(*_args: object) -> None:
        raise AssertionError("No tracer provider may be set without an endpoint.")

    monkeypatch.setattr(trace, "set_tracer_provider", unexpected_provider)

    assert telemetry.configure_tracing("ati-test") is False


def test_configure_tracing_rejects_an_invalid_switch_even_without_an_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "maybe")

    with pytest.raises(ValueError, match="OTEL_CAPTURE_CONTENT"):
        telemetry.configure_tracing("ati-test")


def test_configure_tracing_sets_a_provider_when_an_endpoint_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    providers: list[object] = []
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:6006")
    monkeypatch.setattr(trace, "set_tracer_provider", providers.append)

    assert telemetry.configure_tracing("ati-test") is True

    assert len(providers) == 1


def test_tracer_provider_identifies_the_service_and_phoenix_project() -> None:
    provider = telemetry.create_tracer_provider("ati-test")
    try:
        attributes = provider.resource.attributes
        assert attributes[SERVICE_NAME] == "ati-test"
        assert attributes[ResourceAttributes.PROJECT_NAME] == "agentic-technical-intelligence"
    finally:
        provider.shutdown()


def _unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_export_to_an_unavailable_collector_does_not_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Nothing listens on the port, so every export fails.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", f"http://127.0.0.1:{_unused_port()}")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    provider = telemetry.create_tracer_provider("ati-test")

    started = time.monotonic()
    with provider.get_tracer(__name__).start_as_current_span("attempt"):
        pass
    span_ended = time.monotonic()
    provider.shutdown()

    assert span_ended - started < 0.5, "Ending a span must not wait for export."
    assert time.monotonic() - span_ended < 10
