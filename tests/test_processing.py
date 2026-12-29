import threading
import time
import uuid

import pytest
from openinference.semconv.trace import SpanAttributes
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import (
    INVALID_SPAN,
    NonRecordingSpan,
    Span,
    SpanContext,
    StatusCode,
    TraceFlags,
)
from sqlalchemy.orm import sessionmaker

from agentic_technical_intelligence.investigations import processing
from agentic_technical_intelligence.investigations.cancellation import Cancellation
from agentic_technical_intelligence.investigations.diagnosis import (
    InvestigationOutcome,
    RunMetadata,
)

# Unbound sessions never connect unless SQL runs, and these tests replace the renewal.
UNBOUND_SESSION_FACTORY = sessionmaker()


def _stub_renew_lease(
    monkeypatch: pytest.MonkeyPatch, results: list[bool | Exception]
) -> list[int]:
    calls: list[int] = []

    def fake_renew_lease(*_args: object) -> bool:
        calls.append(len(calls) + 1)
        result = results[min(len(calls), len(results)) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(processing, "_renew_lease_with_timeouts", fake_renew_lease)
    return calls


def _heartbeat_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("lease-heartbeat-")]


def test_heartbeat_reports_lost_lease_and_stops_renewing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_renew_lease(monkeypatch, [True, False])

    with processing._lease_heartbeat(UNBOUND_SESSION_FACTORY, 1, uuid.uuid4(), 0.03) as lease_lost:
        assert lease_lost.wait(timeout=5), "Heartbeat did not report the lost lease."
        renewals_when_lost = len(calls)
        threading.Event().wait(0.1)

    assert renewals_when_lost == 2
    assert len(calls) == 2, "Heartbeat kept renewing after losing the lease."


def test_heartbeat_keeps_renewing_after_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_renew_lease(monkeypatch, [RuntimeError("connection reset"), True])

    with processing._lease_heartbeat(UNBOUND_SESSION_FACTORY, 1, uuid.uuid4(), 0.03) as lease_lost:
        threading.Event().wait(0.2)

    assert len(calls) >= 3
    assert not lease_lost.is_set()


def test_heartbeat_thread_stops_when_execution_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_renew_lease(monkeypatch, [True])

    with processing._lease_heartbeat(UNBOUND_SESSION_FACTORY, 1, uuid.uuid4(), 30):
        assert len(_heartbeat_threads()) == 1

    assert _heartbeat_threads() == []


def test_heartbeat_cleanup_is_bounded_when_renewal_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    renewal_started = threading.Event()
    release_renewal = threading.Event()

    def blocked_renewal(*_args: object) -> bool:
        # Simulates stalled database communication that no server-side timeout ends.
        renewal_started.set()
        release_renewal.wait(timeout=30)
        return True

    monkeypatch.setattr(processing, "_renew_lease_with_timeouts", blocked_renewal)
    lease_seconds = 0.3
    try:
        started = time.monotonic()
        with processing._lease_heartbeat(
            UNBOUND_SESSION_FACTORY, 1, uuid.uuid4(), lease_seconds
        ) as lease_lost:
            assert renewal_started.wait(timeout=5)
        elapsed = time.monotonic() - started

        assert lease_lost.is_set(), "An unresolved renewal must count as a lost lease."
        assert elapsed < 2, f"Heartbeat cleanup took {elapsed:.1f}s."
    finally:
        release_renewal.set()
        for thread in _heartbeat_threads():
            thread.join(timeout=5)
    assert _heartbeat_threads() == []


INVESTIGATION_ID = uuid.UUID("00000000-0000-0000-0000-0000000000a1")


def test_attempt_span_starts_a_trace_in_the_investigation_session(
    span_exporter: InMemorySpanExporter,
) -> None:
    tracer = trace.get_tracer(__name__)
    with (
        tracer.start_as_current_span("caller") as caller,
        processing._attempt_span(7, INVESTIGATION_ID, 3),
    ):
        pass

    attempt = next(s for s in span_exporter.get_finished_spans() if s.name != "caller")
    assert attempt.parent is None
    assert attempt.context is not None
    assert attempt.context.trace_id != caller.get_span_context().trace_id
    assert attempt.attributes == {
        SpanAttributes.SESSION_ID: str(INVESTIGATION_ID),
        SpanAttributes.OPENINFERENCE_SPAN_KIND: "CHAIN",
        "investigation.id": str(INVESTIGATION_ID),
        "job.id": 7,
        "job.attempt": 3,
        "customer_access.verified": True,
    }


def test_attempt_span_records_only_the_type_of_an_exception(
    span_exporter: InMemorySpanExporter,
) -> None:
    lease_token = str(uuid.uuid4())

    with pytest.raises(RuntimeError), processing._attempt_span(7, INVESTIGATION_ID, 1):
        raise RuntimeError(f"UPDATE failed [parameters: {lease_token}]")

    [attempt] = span_exporter.get_finished_spans()
    assert attempt.status.status_code == StatusCode.ERROR
    assert attempt.status.description == "RuntimeError"
    assert attempt.events == ()


def _span(trace_flags: TraceFlags) -> NonRecordingSpan:
    return NonRecordingSpan(
        SpanContext(
            trace_id=0x0123456789ABCDEF0123456789ABCDEF,
            span_id=0x0123456789ABCDEF,
            is_remote=False,
            trace_flags=trace_flags,
        )
    )


def _handler(outcome: InvestigationOutcome | None) -> processing.JobHandler:
    # Handlers are typed to return an outcome, but processing also accepts none.
    return lambda _job_id, _investigation_id, _cancellation: outcome  # type: ignore[bad-return]


def test_outcome_of_an_exported_attempt_names_its_root_span() -> None:
    run = RunMetadata(workflow_version=1, configured_inference_model="model")
    handler = processing._recording_attempt_trace(
        _handler(InvestigationOutcome("Done.", run=run)), _span(TraceFlags(TraceFlags.SAMPLED))
    )

    outcome = handler(1, uuid.uuid4(), Cancellation())

    assert outcome.run == RunMetadata(
        workflow_version=1,
        configured_inference_model="model",
        trace_id="0123456789abcdef0123456789abcdef",
        span_id="0123456789abcdef",
    )


@pytest.mark.parametrize(
    "span",
    [INVALID_SPAN, _span(TraceFlags(TraceFlags.DEFAULT))],
    ids=["untraced", "not-sampled"],
)
def test_outcome_of_an_unexported_attempt_names_no_span(span: Span) -> None:
    handler = processing._recording_attempt_trace(_handler(InvestigationOutcome("Done.")), span)

    assert handler(1, uuid.uuid4(), Cancellation()).run == RunMetadata()


def test_attempt_without_an_outcome_still_has_none() -> None:
    handler = processing._recording_attempt_trace(
        _handler(None), _span(TraceFlags(TraceFlags.SAMPLED))
    )

    assert handler(1, uuid.uuid4(), Cancellation()) is None
