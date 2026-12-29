import json
import threading
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import httpx2
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.investigations.cancellation import Cancellation
from agentic_technical_intelligence.investigations.diagnosis import (
    InvestigationOutcome,
    insufficient_evidence_diagnosis,
)
from agentic_technical_intelligence.investigations.feedback import save_feedback
from agentic_technical_intelligence.investigations.feedback_publication import (
    FeedbackPublisher,
    PublicationStatus,
    get_feedback_publisher,
)
from agentic_technical_intelligence.investigations.models import (
    DiagnosisRecord,
    FeedbackRating,
    FeedbackRecord,
    Investigation,
    InvestigationStatus,
    Job,
)
from agentic_technical_intelligence.investigations.processing import process_next_job

from .access_helpers import grant_customer_access
from .api_helpers import ApiClient, add_investigation

pytestmark = pytest.mark.integration

ALICE = uuid.UUID("00000000-0000-0000-0000-00000000f001")
BEN = uuid.UUID("00000000-0000-0000-0000-00000000f002")
SPAN_ID = "0123456789abcdef"
PHOENIX_URL = "http://phoenix.test:6006"


class FakePhoenix:
    """Records the annotations sent to Phoenix and answers with ``respond``."""

    def __init__(self) -> None:
        self.annotations: list[dict[str, Any]] = []
        self.respond: Callable[[httpx2.Request], httpx2.Response] = lambda _request: (
            httpx2.Response(200, json={"data": [{"id": "1"}]})
        )

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        [data] = json.loads(request.read())["data"]
        self.annotations.append(data)
        return self.respond(request)

    def publisher(self) -> FeedbackPublisher:
        return FeedbackPublisher(PHOENIX_URL, httpx2.MockTransport(self.handle))

    def labels(self) -> list[tuple[str, str]]:
        return [(a["identifier"], a["result"]["label"]) for a in self.annotations]


@pytest.fixture
def phoenix() -> FakePhoenix:
    return FakePhoenix()


@pytest.fixture
def api(session_factory: sessionmaker[Session], phoenix: FakePhoenix) -> Iterator[ApiClient]:
    client = ApiClient(session_factory)
    app.dependency_overrides[get_feedback_publisher] = phoenix.publisher
    try:
        yield client
    finally:
        app.dependency_overrides.clear()


def _completed(session_factory: sessionmaker[Session], span_id: str | None = SPAN_ID) -> uuid.UUID:
    customer_id = grant_customer_access(session_factory, ALICE)
    investigation_id = add_investigation(
        session_factory, customer_id, ALICE, InvestigationStatus.COMPLETED
    )
    with session_factory.begin() as session:
        session.add(
            DiagnosisRecord(
                investigation_id=investigation_id,
                confidence="low",
                content={},
                trace_id=None if span_id is None else "0123456789abcdef0123456789abcdef",
                span_id=span_id,
            )
        )
    return investigation_id


def _rate(api: ApiClient, investigation_id: uuid.UUID, rating: str) -> dict[str, Any]:
    response = api.client.put(
        f"/investigations/{investigation_id}/feedback", json={"rating": rating}
    )
    assert response.status_code == 200
    return response.json()


def _stored(session_factory: sessionmaker[Session], engineer_id: uuid.UUID) -> FeedbackRecord:
    with session_factory() as session:
        return session.scalars(
            select(FeedbackRecord).where(FeedbackRecord.engineer_id == engineer_id)
        ).one()


def test_saved_rating_is_published_on_the_stored_span(
    api: ApiClient, session_factory: sessionmaker[Session], phoenix: FakePhoenix
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)

    body = _rate(api, investigation_id, "partially_correct")

    assert body["rating"] == "partially_correct"
    [sent] = phoenix.annotations
    stored = _stored(session_factory, ALICE)
    assert sent == {
        "span_id": SPAN_ID,
        "name": "engineer_accuracy",
        "annotator_kind": "HUMAN",
        "identifier": f"engineer:{ALICE}",
        "result": {"label": "partially_correct", "score": 0.5},
        "metadata": {
            "source": "engineer_feedback",
            "data_origin": "unknown",
            "feedback_id": str(stored.id),
            "investigation_id": str(investigation_id),
        },
    }
    assert (stored.publication_status, stored.publication_error) == ("published", None)
    assert stored.published_rating == "partially_correct"
    assert stored.published_at is not None
    # Publication status is for operators, not part of the engineer's response.
    assert set(body) == {"rating", "created_at", "updated_at"}


def test_changed_rating_updates_the_engineers_annotation(
    api: ApiClient, session_factory: sessionmaker[Session], phoenix: FakePhoenix
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)

    _rate(api, investigation_id, "correct")
    _rate(api, investigation_id, "incorrect")

    # The same identifier, so Phoenix replaces the annotation instead of adding one.
    assert phoenix.labels() == [
        (f"engineer:{ALICE}", "correct"),
        (f"engineer:{ALICE}", "incorrect"),
    ]
    assert phoenix.annotations[1]["result"]["score"] == 0.0
    assert _stored(session_factory, ALICE).published_rating == "incorrect"


def test_each_engineer_has_their_own_annotation(
    api: ApiClient, session_factory: sessionmaker[Session], phoenix: FakePhoenix
) -> None:
    investigation_id = _completed(session_factory)
    grant_customer_access(session_factory, BEN)
    api.act_as(ALICE)
    _rate(api, investigation_id, "correct")
    api.act_as(BEN)
    _rate(api, investigation_id, "incorrect")

    assert phoenix.labels() == [(f"engineer:{ALICE}", "correct"), (f"engineer:{BEN}", "incorrect")]
    assert {a["span_id"] for a in phoenix.annotations} == {SPAN_ID}


def test_rating_without_a_stored_span_is_saved_but_not_published(
    api: ApiClient, session_factory: sessionmaker[Session], phoenix: FakePhoenix
) -> None:
    investigation_id = _completed(session_factory, span_id=None)
    api.act_as(ALICE)

    _rate(api, investigation_id, "correct")

    assert phoenix.annotations == []
    stored = _stored(session_factory, ALICE)
    assert (stored.rating, stored.publication_status) == ("correct", "no_trace")
    assert stored.published_rating is None


def test_rating_of_an_investigation_without_a_diagnosis_is_not_published(
    api: ApiClient, session_factory: sessionmaker[Session], phoenix: FakePhoenix
) -> None:
    customer_id = grant_customer_access(session_factory, ALICE)
    investigation_id = add_investigation(
        session_factory, customer_id, ALICE, InvestigationStatus.COMPLETED
    )
    api.act_as(ALICE)

    _rate(api, investigation_id, "correct")

    assert phoenix.annotations == []
    assert _stored(session_factory, ALICE).publication_status == "no_trace"


def test_rating_is_saved_when_publication_is_disabled(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id = _completed(session_factory)
    api = ApiClient(session_factory)
    try:
        api.act_as(ALICE)
        _rate(api, investigation_id, "correct")
    finally:
        app.dependency_overrides.clear()

    stored = _stored(session_factory, ALICE)
    assert (stored.rating, stored.publication_status) == ("correct", "disabled")


def _unreachable(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("Phoenix is down.", request=request)


@pytest.mark.parametrize(
    ("respond", "error"),
    [
        (lambda _request: httpx2.Response(500), "http_500"),
        (lambda _request: httpx2.Response(404, json={"detail": "Span not found"}), "http_404"),
        (_unreachable, "connection"),
    ],
    ids=["server-error", "unknown-span", "unreachable"],
)
def test_failed_publication_keeps_the_saved_rating_and_records_the_failure(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    phoenix: FakePhoenix,
    respond: Callable[[httpx2.Request], httpx2.Response],
    error: str,
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)
    _rate(api, investigation_id, "correct")
    phoenix.respond = respond

    body = _rate(api, investigation_id, "incorrect")

    assert body["rating"] == "incorrect"
    stored = _stored(session_factory, ALICE)
    assert stored.rating == "incorrect"
    assert (stored.publication_status, stored.publication_error) == ("failed", error)
    # Phoenix still holds the earlier rating.
    assert stored.published_rating == "correct"
    assert api.client.get(f"/investigations/{investigation_id}/feedback").json()["rating"] == (
        "incorrect"
    )


def test_publication_that_cannot_be_recorded_still_returns_the_saved_rating(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    phoenix: FakePhoenix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)

    def fail(*_args: object) -> PublicationStatus:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(FeedbackPublisher, "_publish", fail)

    body = _rate(api, investigation_id, "correct")

    assert body["rating"] == "correct"
    assert _stored(session_factory, ALICE).rating == "correct"


def _save_and_commit(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID, rating: FeedbackRating
) -> uuid.UUID:
    with session_factory.begin() as session:
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None
        return save_feedback(session, investigation, ALICE, rating).id


def test_late_publication_sends_the_latest_stored_rating(
    session_factory: sessionmaker[Session], phoenix: FakePhoenix
) -> None:
    investigation_id = _completed(session_factory)
    # The first save's publication runs only after a second save and its publication.
    feedback_id = _save_and_commit(session_factory, investigation_id, FeedbackRating.CORRECT)
    _save_and_commit(session_factory, investigation_id, FeedbackRating.INCORRECT)
    with session_factory() as session:
        phoenix.publisher().publish(session, feedback_id)
    with session_factory() as session:
        phoenix.publisher().publish(session, feedback_id)

    assert [label for _, label in phoenix.labels()] == ["incorrect", "incorrect"]
    assert _stored(session_factory, ALICE).published_rating == "incorrect"


def test_a_save_waits_for_a_publication_in_progress_so_phoenix_ends_with_it(
    session_factory: sessionmaker[Session], phoenix: FakePhoenix
) -> None:
    investigation_id = _completed(session_factory)
    sending, release = threading.Event(), threading.Event()
    second_saved = threading.Event()
    errors: list[BaseException] = []

    def slow_first(request: httpx2.Request) -> httpx2.Response:
        if len(phoenix.annotations) == 1:
            sending.set()
            assert release.wait(10)
        return httpx2.Response(200, json={"data": [{"id": "1"}]})

    phoenix.respond = slow_first

    def save_and_publish(rating: FeedbackRating, saved: threading.Event | None) -> None:
        try:
            feedback_id = _save_and_commit(session_factory, investigation_id, rating)
            if saved is not None:
                saved.set()
            with session_factory() as session:
                phoenix.publisher().publish(session, feedback_id)
        except BaseException as exc:
            errors.append(exc)

    first = threading.Thread(target=save_and_publish, args=(FeedbackRating.CORRECT, None))
    first.start()
    assert sending.wait(10)
    second = threading.Thread(
        target=save_and_publish, args=(FeedbackRating.INCORRECT, second_saved)
    )
    second.start()
    # The second save waits for the first publication, which holds the feedback row.
    assert not second_saved.wait(0.5)
    release.set()
    first.join(10)
    second.join(10)

    assert errors == []
    assert [label for _, label in phoenix.labels()] == ["correct", "incorrect"]
    stored = _stored(session_factory, ALICE)
    assert (stored.rating, stored.published_rating) == ("incorrect", "incorrect")


def test_recovered_investigation_rating_annotates_the_completing_attempt(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    phoenix: FakePhoenix,
    span_exporter: InMemorySpanExporter,
) -> None:
    grant_customer_access(session_factory, ALICE)
    api.act_as(ALICE)
    created = api.client.post(
        "/investigations",
        json={"customer_reference": "CUST-1001", "problem_description": "Imports fail."},
    ).json()
    with session_factory() as session:
        job_id = session.scalars(
            select(Job.id).where(Job.investigation_id == uuid.UUID(created["id"]))
        ).one()
    diagnosis = insufficient_evidence_diagnosis({}, "No tool was called.")

    def current_owner(_job_id: int, _id: uuid.UUID, _cancel: Cancellation) -> InvestigationOutcome:
        return InvestigationOutcome("Recovered.", diagnosis)

    def stale_worker(_job_id: int, _id: uuid.UUID, _cancel: Cancellation) -> InvestigationOutcome:
        with session_factory.begin() as session:
            session.execute(
                update(Job)
                .where(Job.id == job_id)
                .values(lease_expires_at=text("now() - interval '1 second'"))
            )
        assert process_next_job(session_factory, current_owner) is True
        return InvestigationOutcome("Stale.", diagnosis)

    assert process_next_job(session_factory, stale_worker) is True
    attempts = [s for s in span_exporter.get_finished_spans() if s.name == "investigation_attempt"]
    [completing] = [s for s in attempts if s.attributes and s.attributes["job.attempt"] == 2]
    assert completing.context is not None

    _rate(api, uuid.UUID(created["id"]), "correct")

    [sent] = phoenix.annotations
    assert sent["span_id"] == format(completing.context.span_id, "016x")


def test_unacknowledged_success_is_recorded_as_a_failure(
    api: ApiClient, session_factory: sessionmaker[Session], phoenix: FakePhoenix
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)
    _rate(api, investigation_id, "correct")
    phoenix.respond = lambda _request: httpx2.Response(200, json={"data": []})

    _rate(api, investigation_id, "incorrect")

    stored = _stored(session_factory, ALICE)
    assert (stored.publication_status, stored.publication_error) == ("failed", "invalid_response")
    assert stored.published_rating == "correct"


def test_failed_outcome_write_after_acknowledgement_keeps_the_rating_and_frees_its_row(
    session_factory: sessionmaker[Session], phoenix: FakePhoenix, monkeypatch: pytest.MonkeyPatch
) -> None:
    investigation_id = _completed(session_factory)
    feedback_id = _save_and_commit(session_factory, investigation_id, FeedbackRating.CORRECT)

    def lost_connection() -> None:
        raise OperationalError("COMMIT", {}, Exception("connection lost"))

    with session_factory() as session:
        monkeypatch.setattr(session, "commit", lost_connection)
        assert phoenix.publisher().publish(session, feedback_id) is None

    # Phoenix acknowledged the annotation, but its outcome was not recorded.
    assert phoenix.labels() == [(f"engineer:{ALICE}", "correct")]
    stored = _stored(session_factory, ALICE)
    assert stored.rating == "correct"
    assert (stored.publication_status, stored.published_rating, stored.published_at) == (
        None,
        None,
        None,
    )
    # The row lock was released, so the next save does not wait for it.
    with session_factory.begin() as session:
        session.execute(text("SET LOCAL lock_timeout = '1s'"))
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None
        save_feedback(session, investigation, ALICE, FeedbackRating.INCORRECT)
    assert _stored(session_factory, ALICE).rating == "incorrect"
