"""OpenTelemetry tracing shared by the worker and MCP server processes.

Traces are exported over OTLP/HTTP to the endpoint configured with the standard
``OTEL_EXPORTER_OTLP_ENDPOINT`` or ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``
variables, such as the local Arize Phoenix service. Without either, tracing is
disabled and spans are no-ops.

Export is best effort. Spans are exported in batches from a background thread,
so a slow or unavailable collector never blocks or fails an investigation;
export failures are logged by the OpenTelemetry SDK, and spans that cannot be
exported are dropped.

``OTEL_CAPTURE_CONTENT`` is the single switch for recording content: prompts,
responses, tool inputs and outputs, and model-exposed reasoning. It defaults to
``true`` because the local demo uses only synthetic data. With ``false``, spans
record only explicitly selected metadata. Instrumentation must create spans
through ``get_tracer`` and pass ``get_trace_config`` to OpenInference
instrumentors, so the switch applies to both custom and automatic spans.

LangGraph workflows are traced automatically by the OpenInference LangChain
instrumentor; see ``instrument_langgraph``. Its spans are not made current
while a step runs, so steps that create spans of their own are wrapped with
``within_langgraph_step``, which nests those spans under the step's span.
"""

import functools
import logging
import os
from collections.abc import Callable

from openinference.instrumentation import OITracer, TraceConfig
from openinference.instrumentation.langchain import LangChainInstrumentor, get_current_span
from openinference.semconv.resource import ResourceAttributes
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

logger = logging.getLogger(__name__)

CAPTURE_CONTENT_ENV_VAR = "OTEL_CAPTURE_CONTENT"
ENDPOINT_ENV_VARS = ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT")

# The Phoenix project that receives traces from every process.
PHOENIX_PROJECT_NAME = "agentic-technical-intelligence"


def capture_content() -> bool:
    """Return whether spans may record content, as configured by ``OTEL_CAPTURE_CONTENT``.

    Returns:
        ``True`` if the variable is unset, empty, or ``true``; ``False`` if it is ``false``.

    Raises:
        ValueError: If the variable has any other value.
    """
    raw = os.environ.get(CAPTURE_CONTENT_ENV_VAR, "").strip().lower()
    if raw in ("", "true"):
        return True
    if raw == "false":
        return False
    raise ValueError(f"{CAPTURE_CONTENT_ENV_VAR} must be true or false, got {raw!r}.")


def get_trace_config() -> TraceConfig:
    """Return the OpenInference configuration that applies ``OTEL_CAPTURE_CONTENT``.

    Pass it to OpenInference instrumentors, so automatic spans follow the same
    switch as spans from ``get_tracer``.

    Returns:
        A configuration that hides every kind of content unless content capture is enabled.

    Raises:
        ValueError: If ``OTEL_CAPTURE_CONTENT`` is invalid.
    """
    hide = not capture_content()
    return TraceConfig(
        hide_inputs=hide,
        hide_outputs=hide,
        hide_input_messages=hide,
        hide_output_messages=hide,
        hide_input_images=hide,
        hide_input_text=hide,
        hide_output_text=hide,
        hide_prompts=hide,
        hide_choices=hide,
        hide_embeddings_text=hide,
        hide_retrieval_documents=hide,
    )


def get_tracer(name: str) -> OITracer:
    """Return a tracer whose spans mask content according to ``OTEL_CAPTURE_CONTENT``.

    Its spans also carry the OpenInference context attributes, such as the
    session ID set with ``openinference.instrumentation.using_session``.

    Args:
        name: The instrumenting module's name.

    Returns:
        The tracer; a no-op tracer if tracing is not configured.

    Raises:
        ValueError: If ``OTEL_CAPTURE_CONTENT`` is invalid.
    """
    return OITracer(trace.get_tracer(name), config=get_trace_config())


def tracing_endpoint_configured() -> bool:
    """Return whether an OTLP endpoint is configured for trace export."""
    return any(os.environ.get(name, "").strip() for name in ENDPOINT_ENV_VARS)


def create_tracer_provider(service_name: str) -> TracerProvider:
    """Return a tracer provider that exports batches of spans over OTLP/HTTP.

    The exporter reads its endpoint, headers, and timeout from the standard
    ``OTEL_EXPORTER_OTLP_*`` variables. The provider flushes and shuts down
    when the process exits.

    Args:
        service_name: The ``service.name`` resource attribute of every span.

    Returns:
        The tracer provider.
    """
    resource = Resource.create(
        {SERVICE_NAME: service_name, ResourceAttributes.PROJECT_NAME: PHOENIX_PROJECT_NAME}
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    return provider


def configure_tracing(service_name: str) -> bool:
    """Export this process's spans if an OTLP endpoint is configured.

    Call once at process startup, after logging is configured.

    Args:
        service_name: The ``service.name`` resource attribute of every span.

    Returns:
        Whether spans are exported.

    Raises:
        ValueError: If ``OTEL_CAPTURE_CONTENT`` is invalid.
    """
    content = capture_content()
    if not tracing_endpoint_configured():
        logger.info("Tracing disabled: no OTLP endpoint configured.")
        return False
    trace.set_tracer_provider(create_tracer_provider(service_name))
    logger.info("Tracing enabled: service_name=%s capture_content=%s", service_name, content)
    return True


def instrument_langgraph() -> None:
    """Trace LangGraph workflows with automatic OpenInference spans.

    Each workflow run and step becomes a span whose inputs and outputs follow
    ``OTEL_CAPTURE_CONTENT``. Call once at process startup, after
    ``configure_tracing`` has enabled tracing.

    Raises:
        ValueError: If ``OTEL_CAPTURE_CONTENT`` is invalid.
    """
    LangChainInstrumentor().instrument(config=get_trace_config())
    logger.info("LangGraph tracing enabled.")


def within_langgraph_step[**P, R](step: Callable[P, R]) -> Callable[P, R]:
    """Wrap a LangGraph step so the spans it creates nest under the step's span.

    Without LangGraph instrumentation, the step runs unchanged.

    Args:
        step: The step function.

    Returns:
        The wrapped step, with the same signature.
    """

    @functools.wraps(step)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        span = (
            get_current_span() if LangChainInstrumentor().is_instrumented_by_opentelemetry else None
        )
        if span is None:
            return step(*args, **kwargs)
        # The instrumentor records the step's errors on its span itself.
        with trace.use_span(span, record_exception=False, set_status_on_exception=False):
            return step(*args, **kwargs)

    return wrapper
