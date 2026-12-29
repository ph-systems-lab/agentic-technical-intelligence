import uuid
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Any

import pytest
from sqlalchemy import delete, update
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity.models import EngineerSession
from agentic_technical_intelligence.investigations import api as investigations_api
from agentic_technical_intelligence.investigations.diagnosis import (
    Confidence,
    Diagnosis,
    Escalation,
    Finding,
)
from agentic_technical_intelligence.investigations.models import (
    DiagnosisRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
)
from agentic_technical_intelligence.investigations.progress import Progress

from .access_helpers import grant_customer_access, revoke_customer_access
from .api_helpers import (
    ApiClient,
    StreamEvent,
    add_activity,
    add_evidence,
    add_investigation,
    at,
    parse_events,
)

pytestmark = pytest.mark.integration

ADA = uuid.UUID("00000000-0000-0000-0000-00000000a0a0")
GRACE = uuid.UUID("00000000-0000-0000-0000-00000000b0b0")


@pytest.fixture
def api(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> Iterator[ApiClient]:
    monkeypatch.setattr(investigations_api, "PROGRESS_POLL_INTERVAL_SECONDS", 0.01)
    try:
        yield ApiClient(session_factory)
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def customer_id(session_factory: sessionmaker[Session]) -> uuid.UUID:
    return grant_customer_access(session_factory, ADA, "CUST-1001")


def _set_status(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID, status: InvestigationStatus
) -> None:
    result = "Done." if status == InvestigationStatus.COMPLETED else None
    with session_factory.begin() as session:
        session.execute(
            update(Investigation)
            .where(Investigation.id == investigation_id)
            .values(status=status, result=result)
        )


def _on_poll(monkeypatch: pytest.MonkeyPatch, *steps: Callable[[], None]) -> None:
    """Run one step after each progress check, simulating the worker between checks."""
    remaining = list(steps)
    original = investigations_api.read_progress

    def read_progress(*args: Any) -> Progress | None:
        progress = original(*args)
        if remaining:
            remaining.pop(0)()
        return progress

    monkeypatch.setattr(investigations_api, "read_progress", read_progress)


def _stream(
    api: ApiClient,
    investigation_id: uuid.UUID,
    last_event_id: str | None = None,
    *,
    resume_after: str | None = None,
) -> list[StreamEvent]:
    """Stream events, resuming from ``last_event_id`` as a header or ``resume_after`` as a query."""
    headers = {"Last-Event-ID": last_event_id} if last_event_id is not None else {}
    params = {"last_event_id": resume_after} if resume_after is not None else {}
    response = api.client.get(
        f"/investigations/{investigation_id}/events", headers=headers, params=params
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_events(response.text)


def _kinds(events: list[StreamEvent]) -> list[str]:
    def label(event: StreamEvent) -> str:
        return event.data["status"] if event.event in ("status", "end") else event.data["id"]

    return [f"{event.event}:{label(event)}" for event in events]


def test_stream_follows_a_running_investigation_until_it_completes(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    investigation_id = add_investigation(session_factory, customer_id, ADA)
    evidence_ids: list[uuid.UUID] = []

    def start() -> None:
        _set_status(session_factory, investigation_id, InvestigationStatus.RUNNING)

    def gather() -> None:
        evidence_ids.append(add_evidence(session_factory, investigation_id, customer_id, at(1)))

    def complete() -> None:
        evidence_ids.append(add_evidence(session_factory, investigation_id, customer_id, at(2)))
        _set_status(session_factory, investigation_id, InvestigationStatus.COMPLETED)

    _on_poll(monkeypatch, start, gather, complete)
    api.act_as(ADA)

    events = _stream(api, investigation_id)

    first, second = (str(item) for item in evidence_ids)
    assert _kinds(events) == [
        "status:pending",
        "status:running",
        f"evidence:{first}",
        f"evidence:{second}",
        "status:completed",
        "end:completed",
    ]
    assert [event.id for event in events if event.event == "evidence"] == [first, second]
    evidence = events[2].data
    assert set(evidence) == {"id", "source", "outcome", "summary", "observed_at"}
    assert (evidence["source"], evidence["outcome"]) == ("mcp:get_customer", "observed")


def test_reconnecting_client_receives_only_missed_evidence(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    # Stored out of ID order, in two transactions, the second with two rows.
    first = add_evidence(session_factory, investigation_id, customer_id, at(1))
    second = add_evidence(session_factory, investigation_id, customer_id, at(2))
    third = add_evidence(session_factory, investigation_id, customer_id, at(2))
    later = sorted([second, third])
    api.act_as(ADA)

    replayed = _stream(api, investigation_id)
    resumed = _stream(api, investigation_id, last_event_id=str(first))
    caught_up = _stream(api, investigation_id, last_event_id=str(later[-1]))

    assert [event.id for event in replayed if event.event == "evidence"] == [
        str(first),
        *(str(item) for item in later),
    ]
    assert _kinds(resumed) == [
        *(f"evidence:{item}" for item in later),
        "status:completed",
        "end:completed",
    ]
    assert _kinds(caught_up) == ["status:completed", "end:completed"]


def test_stream_reports_a_verification_recorded_without_another_change(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As when a recovery claim fills in a missing verification time.
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.RUNNING
    )
    evidence_id = add_evidence(session_factory, investigation_id, customer_id, at(1))

    def verify() -> None:
        with session_factory.begin() as session:
            session.execute(
                update(Investigation).values(
                    customer_access_verified_at=at(2), updated_at=Investigation.updated_at
                )
            )

    def unchanged() -> None:
        pass

    def complete() -> None:
        _set_status(session_factory, investigation_id, InvestigationStatus.COMPLETED)

    _on_poll(monkeypatch, verify, unchanged, complete)
    api.act_as(ADA)

    events = _stream(api, investigation_id)

    # Sent once, without replaying evidence or repeating an unchanged status.
    assert _kinds(events) == [
        f"evidence:{evidence_id}",
        "status:running",
        "status:running",
        "status:completed",
        "end:completed",
    ]
    before, after = events[1], events[2]
    assert before.data["customer_access_verified_at"] is None
    assert datetime.fromisoformat(after.data["customer_access_verified_at"]) == at(2)
    assert after.data["updated_at"] == before.data["updated_at"]
    assert after.id is None


def test_every_stream_reports_the_customer_access_verification(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    evidence_id = add_evidence(session_factory, investigation_id, customer_id, at(2))
    with session_factory.begin() as session:
        session.execute(update(Investigation).values(customer_access_verified_at=at(1)))
    api.act_as(ADA)

    detail = api.client.get(f"/investigations/{investigation_id}").json()
    for cursor in (None, str(evidence_id)):
        *_, status, end = _stream(api, investigation_id, last_event_id=cursor)
        for event in (status, end):
            reported = event.data["customer_access_verified_at"]
            assert datetime.fromisoformat(reported) == at(1)
            assert reported == detail["customer_access_verified_at"]


@pytest.mark.parametrize("via", ["header", "query"])
@pytest.mark.parametrize("cursor", ["not-a-uuid", "other-investigation", "unknown"])
def test_unrecognized_last_event_id_replays_all_evidence(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID,
    cursor: str,
    via: str,
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.FAILED
    )
    evidence_id = add_evidence(session_factory, investigation_id, customer_id, at(1))
    other = add_investigation(session_factory, customer_id, ADA)
    other_evidence = add_evidence(session_factory, other, customer_id, at(5))
    last_event_id = {
        "not-a-uuid": cursor,
        "other-investigation": str(other_evidence),
        "unknown": str(uuid.uuid4()),
    }[cursor]
    api.act_as(ADA)

    if via == "header":
        events = _stream(api, investigation_id, last_event_id=last_event_id)
    else:
        events = _stream(api, investigation_id, resume_after=last_event_id)

    assert _kinds(events) == [f"evidence:{evidence_id}", "status:failed", "end:failed"]


@pytest.mark.parametrize("via", ["header", "query"])
def test_cursor_recorded_for_another_customer_is_not_a_cursor(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID, via: str
) -> None:
    # A row of this investigation recorded for another customer is never read, so it must not
    # position the cursor either: the stream replays the customer's own evidence from the start.
    other_customer = grant_customer_access(session_factory, GRACE, "CUST-2001")
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    own = add_evidence(session_factory, investigation_id, customer_id, at(1))
    foreign = add_evidence(session_factory, investigation_id, other_customer, at(2))
    later = add_evidence(session_factory, investigation_id, customer_id, at(3))
    api.act_as(ADA)

    if via == "header":
        events = _stream(api, investigation_id, last_event_id=str(foreign))
    else:
        events = _stream(api, investigation_id, resume_after=str(foreign))

    assert _kinds(events) == [
        f"evidence:{own}",
        f"evidence:{later}",
        "status:completed",
        "end:completed",
    ]


def test_new_stream_resumes_from_the_last_event_id_query_parameter(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    first = add_evidence(session_factory, investigation_id, customer_id, at(1))
    second = add_evidence(session_factory, investigation_id, customer_id, at(2))
    api.act_as(ADA)

    resumed = _stream(api, investigation_id, resume_after=str(first))
    caught_up = _stream(api, investigation_id, resume_after=str(second))

    assert _kinds(resumed) == [f"evidence:{second}", "status:completed", "end:completed"]
    assert [event.id for event in resumed if event.event == "evidence"] == [str(second)]
    assert _kinds(caught_up) == ["status:completed", "end:completed"]


def test_last_event_id_header_takes_precedence_over_the_query_parameter(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    # A stream opened with the query parameter keeps it in its URL. When the browser later
    # reconnects it on its own, the header carries the later evidence it received since.
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    first = add_evidence(session_factory, investigation_id, customer_id, at(1))
    second = add_evidence(session_factory, investigation_id, customer_id, at(2))
    third = add_evidence(session_factory, investigation_id, customer_id, at(3))
    api.act_as(ADA)

    reconnected = _stream(api, investigation_id, last_event_id=str(second), resume_after=str(first))
    # An unrecognized header is not replaced by the query parameter: it replays everything.
    unrecognized = _stream(
        api, investigation_id, last_event_id="not-a-uuid", resume_after=str(first)
    )

    assert _kinds(reconnected) == [f"evidence:{third}", "status:completed", "end:completed"]
    assert _kinds(unrecognized)[:3] == [f"evidence:{item}" for item in (first, second, third)]


def test_resumed_stream_sends_missed_evidence_before_its_first_status(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The evidence before a resumed stream's first status event is exactly the evidence stored
    # after the cursor when the stream opened; evidence stored later follows that status.
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.RUNNING
    )
    received = add_evidence(session_factory, investigation_id, customer_id, at(1))
    missed = [
        add_evidence(session_factory, investigation_id, customer_id, at(2)),
        add_evidence(session_factory, investigation_id, customer_id, at(3)),
    ]
    later: list[uuid.UUID] = []

    def gather() -> None:
        later.append(add_evidence(session_factory, investigation_id, customer_id, at(4)))

    def complete() -> None:
        _set_status(session_factory, investigation_id, InvestigationStatus.COMPLETED)

    _on_poll(monkeypatch, gather, complete)
    api.act_as(ADA)

    events = _stream(api, investigation_id, resume_after=str(received))

    assert _kinds(events) == [
        *(f"evidence:{item}" for item in missed),
        "status:running",
        f"evidence:{later[0]}",
        "status:completed",
        "end:completed",
    ]


def test_overlong_last_event_id_query_parameter_is_rejected(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(session_factory, customer_id, ADA)
    api.act_as(ADA)

    response = api.client.get(
        f"/investigations/{investigation_id}/events", params={"last_event_id": "x" * 65}
    )

    assert response.status_code == 422


def test_stream_excludes_evidence_recorded_for_another_customer(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    other_customer = grant_customer_access(session_factory, GRACE, "CUST-2001")
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    add_evidence(session_factory, investigation_id, other_customer, at(1))
    api.act_as(ADA)

    assert _kinds(_stream(api, investigation_id)) == ["status:completed", "end:completed"]


@pytest.mark.parametrize("assigned", [True, False], ids=["other-customer", "no-access"])
def test_engineer_without_access_cannot_stream_or_tell_investigations_apart(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID, assigned: bool
) -> None:
    investigation_id = add_investigation(session_factory, customer_id, ADA)
    if assigned:
        grant_customer_access(session_factory, GRACE, "CUST-2001")
    api.act_as(GRACE)

    hidden = api.client.get(f"/investigations/{investigation_id}/events")
    unknown = api.client.get(f"/investigations/{uuid.uuid4()}/events")

    assert (hidden.status_code, hidden.json()) == (404, {"detail": "Investigation not found."})
    assert (unknown.status_code, unknown.json()) == (hidden.status_code, hidden.json())


def test_stream_closes_without_events_when_access_is_revoked(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.RUNNING
    )

    def revoke_and_gather() -> None:
        revoke_customer_access(session_factory, ADA, customer_id)
        add_evidence(session_factory, investigation_id, customer_id, at(1))

    _on_poll(monkeypatch, revoke_and_gather)
    api.act_as(ADA)

    events = _stream(api, investigation_id)

    # Nothing gathered after the revocation is sent, and reconnecting is rejected.
    assert _kinds(events) == ["status:running"]
    assert api.client.get(f"/investigations/{investigation_id}/events").status_code == 404


def test_stream_closes_when_the_session_ends(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.RUNNING
    )
    current = api.act_as(ADA)

    def log_out() -> None:
        with session_factory.begin() as session:
            session.execute(delete(EngineerSession).where(EngineerSession.id == current.id))

    _on_poll(monkeypatch, log_out)

    assert _kinds(_stream(api, investigation_id)) == ["status:running"]


def test_cited_evidence_is_described_meaningfully(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    result = {
        "customer_id": str(customer_id),
        "reference": "CUST-1001",
        "name": "Example Analytics Ltd",
        "customer_since": "2024-01-15T09:00:00+00:00",
    }
    evidence_id = add_evidence(session_factory, investigation_id, customer_id, at(1), data=result)
    diagnosis = Diagnosis(
        confidence=Confidence.LOW,
        root_cause=Finding(statement="The account exists.", evidence_ids=[str(evidence_id)]),
        escalation=Escalation(recommended=False),
    )
    with session_factory.begin() as session:
        session.add(
            DiagnosisRecord(
                investigation_id=investigation_id,
                confidence=diagnosis.confidence.value,
                content=diagnosis.model_dump(mode="json"),
            )
        )
    api.act_as(ADA)

    response = api.client.get(f"/investigations/{investigation_id}")
    events = _stream(api, investigation_id)

    assert response.status_code == 200
    [cited] = response.json()["diagnosis"]["supporting_evidence"]
    expected = "Customer account CUST-1001 (Example Analytics Ltd), customer since 2024-01-15."
    assert (cited["id"], cited["summary"]) == (str(evidence_id), expected)
    assert "data" not in cited
    assert events[0].data == cited


def test_historical_verification_evidence_is_still_cited_and_replayed_in_order(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    # As stored by workflow version 1: the verification is evidence, and diagnoses may cite it.
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    summary = "Investigation context verified against the assigned customer."
    with session_factory.begin() as session:
        verification = EvidenceRecord(
            id=uuid.uuid4(),
            investigation_id=investigation_id,
            customer_id=customer_id,
            source="investigation",
            summary=summary,
            created_at=at(1),
        )
        session.add(verification)
        verification_id = str(verification.id)
    tool_result = str(add_evidence(session_factory, investigation_id, customer_id, at(2)))
    diagnosis = Diagnosis(
        confidence=Confidence.LOW,
        root_cause=Finding(
            statement="The account exists.", evidence_ids=[verification_id, tool_result]
        ),
        escalation=Escalation(recommended=False),
    )
    with session_factory.begin() as session:
        session.add(
            DiagnosisRecord(
                investigation_id=investigation_id,
                confidence=diagnosis.confidence.value,
                content=diagnosis.model_dump(mode="json"),
            )
        )
    api.act_as(ADA)

    detail = api.client.get(f"/investigations/{investigation_id}").json()
    ended = ["status:completed", "end:completed"]

    assert detail["customer_access_verified_at"] is None
    assert detail["diagnosis"]["root_cause"]["evidence_ids"] == [verification_id, tool_result]
    cited = detail["diagnosis"]["supporting_evidence"]
    assert [item["id"] for item in cited] == [verification_id, tool_result]
    assert (cited[0]["source"], cited[0]["summary"]) == ("investigation", summary)
    assert _kinds(_stream(api, investigation_id)) == [
        f"evidence:{verification_id}",
        f"evidence:{tool_result}",
        *ended,
    ]
    # The verification is still a valid cursor.
    resumed = _stream(api, investigation_id, last_event_id=verification_id)
    assert _kinds(resumed) == [f"evidence:{tool_result}", *ended]


# --- Activity ----------------------------------------------------------------------------------


def _activity(events: list[StreamEvent]) -> list[str]:
    return [event.data["kind"] for event in events if event.event == "activity"]


def test_stream_sends_all_activity_without_event_ids(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    evidence = add_evidence(session_factory, investigation_id, customer_id, at(1))
    # Stored in storage order: by time, then insertion within one transaction time.
    review = add_activity(session_factory, investigation_id, customer_id, at(3), "review_started")
    diagnosis = add_activity(
        session_factory, investigation_id, customer_id, at(2), "diagnosis_started"
    )
    revision = add_activity(
        session_factory, investigation_id, customer_id, at(3), "revision_started"
    )
    api.act_as(ADA)

    events = _stream(api, investigation_id)

    assert _kinds(events) == [
        f"evidence:{evidence}",
        f"activity:{diagnosis}",
        f"activity:{review}",
        f"activity:{revision}",
        "status:completed",
        "end:completed",
    ]
    # Activity never moves the evidence cursor.
    assert [event.id for event in events] == [str(evidence), None, None, None, None, None]
    assert events[1].data == {
        "id": str(diagnosis),
        "kind": "diagnosis_started",
        "created_at": at(2).isoformat().replace("+00:00", "Z"),
    }


@pytest.mark.parametrize("via", ["header", "query"])
def test_reconnecting_client_receives_only_missed_evidence_and_all_activity(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID, via: str
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    first = add_evidence(session_factory, investigation_id, customer_id, at(1))
    second = add_evidence(session_factory, investigation_id, customer_id, at(2))
    add_activity(session_factory, investigation_id, customer_id, at(3), "diagnosis_started")
    add_activity(session_factory, investigation_id, customer_id, at(4), "review_started")
    api.act_as(ADA)

    if via == "header":
        resumed = _stream(api, investigation_id, last_event_id=str(first))
        caught_up = _stream(api, investigation_id, last_event_id=str(second))
    else:
        resumed = _stream(api, investigation_id, resume_after=str(first))
        caught_up = _stream(api, investigation_id, resume_after=str(second))

    # The evidence cursor keeps its meaning; activity is replayed in full every time.
    assert [event.id for event in resumed if event.event == "evidence"] == [str(second)]
    assert [event.event for event in caught_up if event.event == "evidence"] == []
    assert _activity(resumed) == _activity(caught_up) == ["diagnosis_started", "review_started"]


def test_activity_id_is_not_an_evidence_cursor(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    evidence = add_evidence(session_factory, investigation_id, customer_id, at(1))
    activity = add_activity(session_factory, investigation_id, customer_id, at(2))
    api.act_as(ADA)

    events = _stream(api, investigation_id, last_event_id=str(activity))

    # Like any ID that is not this investigation's evidence, it replays all evidence.
    assert _kinds(events) == [
        f"evidence:{evidence}",
        f"activity:{activity}",
        "status:completed",
        "end:completed",
    ]


def test_activity_stored_while_streaming_is_sent_once(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.RUNNING
    )
    diagnosis = add_activity(
        session_factory, investigation_id, customer_id, at(1), "diagnosis_started"
    )
    stored: list[uuid.UUID] = []

    def review() -> None:
        stored.append(
            add_activity(session_factory, investigation_id, customer_id, at(2), "review_started")
        )

    def idle() -> None:
        pass

    def complete() -> None:
        _set_status(session_factory, investigation_id, InvestigationStatus.COMPLETED)

    _on_poll(monkeypatch, review, idle, complete)
    api.act_as(ADA)

    events = _stream(api, investigation_id)

    # Each check reads all activity; the stream sends each event once.
    assert _kinds(events) == [
        f"activity:{diagnosis}",
        "status:running",
        f"activity:{stored[0]}",
        "status:completed",
        "end:completed",
    ]


def test_activity_recorded_for_another_customer_or_investigation_is_not_sent(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    other_customer = grant_customer_access(session_factory, GRACE, "CUST-2001")
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.COMPLETED
    )
    own = add_activity(session_factory, investigation_id, customer_id, at(1))
    add_activity(session_factory, investigation_id, other_customer, at(2))
    other_investigation = add_investigation(session_factory, customer_id, ADA)
    add_activity(session_factory, other_investigation, customer_id, at(3))
    api.act_as(ADA)

    assert _kinds(_stream(api, investigation_id)) == [
        f"activity:{own}",
        "status:completed",
        "end:completed",
    ]


def test_evidence_stored_late_is_sent_before_activity_of_the_same_check(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The last evidence's task writes can be saved just after the next step's activity, so its
    # row may be stored later. Within one check, evidence is always sent first, keeping the
    # diagnosis after evidence collection.
    investigation_id = add_investigation(
        session_factory, customer_id, ADA, InvestigationStatus.RUNNING
    )
    stored: list[uuid.UUID] = []

    def stop_collecting() -> None:
        stored.append(
            add_activity(session_factory, investigation_id, customer_id, at(1), "diagnosis_started")
        )
        stored.append(add_evidence(session_factory, investigation_id, customer_id, at(2)))

    def complete() -> None:
        _set_status(session_factory, investigation_id, InvestigationStatus.COMPLETED)

    _on_poll(monkeypatch, stop_collecting, complete)
    api.act_as(ADA)

    events = _stream(api, investigation_id)

    activity, evidence = stored
    assert _kinds(events) == [
        "status:running",
        f"evidence:{evidence}",
        f"activity:{activity}",
        "status:completed",
        "end:completed",
    ]
