"""Investigation REST endpoints."""

import logging
import uuid
from collections.abc import AsyncIterable
from datetime import datetime
from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import AfterValidator, BaseModel, ConfigDict, StringConstraints
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.customers.accounts import find_customer_id
from agentic_technical_intelligence.customers.models import CUSTOMER_REFERENCE_MAX_LENGTH
from agentic_technical_intelligence.identity.authorization import (
    CustomerAccessDeniedError,
    accessible_customer_ids,
    require_customer_access,
)
from agentic_technical_intelligence.identity.dependencies import (
    CurrentEngineer,
    CurrentSession,
    require_engineer,
)
from agentic_technical_intelligence.identity.sessions import AuthenticatedSession, is_session_active
from agentic_technical_intelligence.investigations.diagnosis import (
    CONFIDENCE_LABELS,
    Confidence,
    Diagnosis,
    Escalation,
    Finding,
)
from agentic_technical_intelligence.investigations.evidence_display import display_summary
from agentic_technical_intelligence.investigations.feedback import (
    InvestigationNotCompletedError,
    get_feedback,
    save_feedback,
)
from agentic_technical_intelligence.investigations.feedback_publication import (
    FeedbackPublisher,
    get_feedback_publisher,
)
from agentic_technical_intelligence.investigations.job_queue import enqueue_job
from agentic_technical_intelligence.investigations.models import (
    ActivityRecord,
    DiagnosisRecord,
    EvidenceRecord,
    FeedbackRating,
    FeedbackRecord,
    Investigation,
    InvestigationStatus,
    ValidationOutcome,
)
from agentic_technical_intelligence.investigations.progress import Progress, read_progress

logger = logging.getLogger(__name__)

PROBLEM_DESCRIPTION_MAX_LENGTH = 10_000
LIST_DEFAULT_LIMIT = 50
LIST_MAX_LIMIT = 100

# How often an event stream checks for new persisted progress.
PROGRESS_POLL_INTERVAL_SECONDS = 1.0

# Every investigation endpoint requires an authenticated engineer.
router = APIRouter(
    prefix="/investigations", tags=["investigations"], dependencies=[Depends(require_engineer)]
)

SessionDependency = Annotated[Session, Depends(get_session)]


def _reject_nul_characters(value: str) -> str:
    # PostgreSQL text columns cannot store NUL characters.
    if "\x00" in value:
        raise ValueError("must not contain NUL characters")
    return value


class InvestigationCreate(BaseModel):
    """Request body for creating an investigation."""

    model_config = ConfigDict(extra="forbid")

    customer_reference: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=CUSTOMER_REFERENCE_MAX_LENGTH
        ),
        AfterValidator(_reject_nul_characters),
    ]
    problem_description: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=PROBLEM_DESCRIPTION_MAX_LENGTH
        ),
        AfterValidator(_reject_nul_characters),
    ]


class FeedbackWrite(BaseModel):
    """Request body for rating an investigation; any other field is rejected."""

    model_config = ConfigDict(extra="forbid")

    rating: FeedbackRating


class FeedbackRead(BaseModel):
    """The engineer's own feedback on an investigation, returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    rating: FeedbackRating
    created_at: datetime
    updated_at: datetime


class EvidenceReference(BaseModel):
    """Stored evidence, as shown to engineers; the tool result itself is not included.

    ``summary`` describes what an observed tool result shows, from the stored,
    redacted result; see ``evidence_display``.
    """

    id: uuid.UUID
    source: str
    outcome: str | None
    summary: str
    observed_at: datetime | None


def _evidence_reference(record: EvidenceRecord) -> EvidenceReference:
    return EvidenceReference(
        id=record.id,
        source=record.source,
        outcome=record.outcome,
        summary=display_summary(record.source, record.outcome, record.summary, record.data),
        observed_at=record.observed_at,
    )


class DiagnosisRead(BaseModel):
    """An investigation's structured diagnosis returned by the API.

    ``verified_facts`` are established by the evidence they cite;
    ``hypotheses`` are possible explanations that are not established.
    ``supporting_evidence`` lists the stored evidence the diagnosis references.
    """

    confidence: Confidence
    confidence_label: str
    root_cause: Finding | None
    verified_facts: list[Finding]
    hypotheses: list[Finding]
    limitations: list[str]
    next_steps: list[str]
    escalation: Escalation
    supporting_evidence: list[EvidenceReference]
    created_at: datetime


class InvestigationRead(BaseModel):
    """Investigation returned by the API.

    ``validation_outcome`` is the result of semantic diagnosis validation,
    separate from the diagnosis's confidence; ``null`` for investigations that
    are unfinished or finished without it.
    """

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    customer_id: uuid.UUID
    customer_reference: str
    problem_description: str
    status: InvestigationStatus
    result: str | None
    diagnosis: DiagnosisRead | None = None
    validation_outcome: ValidationOutcome | None
    customer_access_verified_at: datetime | None
    created_at: datetime
    updated_at: datetime


class InvestigationSummary(BaseModel):
    """Investigation listed by the API, without its result or diagnosis."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    customer_id: uuid.UUID
    customer_reference: str
    problem_description: str
    status: InvestigationStatus
    created_by_engineer_id: uuid.UUID | None
    created_at: datetime
    updated_at: datetime


class ActivityEvent(BaseModel):
    """Payload of the ``activity`` progress event: what happened and when, without content.

    ``kind`` is an identifier the workflow defines; clients ignore kinds they do not know.
    """

    id: uuid.UUID
    kind: str
    created_at: datetime


def _activity_event(record: ActivityRecord) -> ServerSentEvent:
    # Without an event ID, so the browser's Last-Event-ID stays the last evidence received.
    data = ActivityEvent(id=record.id, kind=record.kind, created_at=record.created_at)
    return ServerSentEvent(event="activity", data=data)


class StatusEvent(BaseModel):
    """Payload of the ``status`` and ``end`` progress events."""

    status: InvestigationStatus
    updated_at: datetime
    customer_access_verified_at: datetime | None


def _authorized_investigation(
    investigation_id: uuid.UUID, session: SessionDependency, engineer: CurrentEngineer
) -> Investigation:
    """Return an investigation the engineer may access.

    Customer access is checked at every request, so access granted when the
    investigation was created is not permanent.

    Raises:
        HTTPException: 404 if no investigation has this ID or the engineer is not
            authorized to access its customer; both are reported alike, so
            unauthorized engineers cannot discover which investigations exist.
    """
    not_found = HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail="Investigation not found."
    )
    investigation = session.get(Investigation, investigation_id)
    if investigation is None:
        raise not_found
    try:
        require_customer_access(session, engineer.id, investigation.customer_id)
    except CustomerAccessDeniedError:
        raise not_found from None
    return investigation


AuthorizedInvestigation = Annotated[Investigation, Depends(_authorized_investigation)]


@router.post("", status_code=status.HTTP_201_CREATED, response_model=InvestigationRead)
def create_investigation(
    payload: InvestigationCreate,
    session: SessionDependency,
    engineer: CurrentEngineer,
    request: Request,
    response: Response,
) -> Investigation:
    """Create a ``pending`` investigation and queue the job that executes it.

    The customer reference is resolved to the customer's verified internal ID,
    and the engineer must be authorized to access that customer. The
    investigation and its job are committed in one transaction, so either both
    exist or neither does. The response returns immediately; a worker executes
    the job independently.

    Args:
        payload: The validated request body.
        session: The request's database session.
        engineer: The authenticated engineer creating the investigation.
        request: The incoming request, used to build the ``Location`` header.
        response: The outgoing response, used to set the ``Location`` header.

    Returns:
        The persisted investigation.

    Raises:
        HTTPException: 403 if the customer does not exist or the engineer is not
            authorized to access it; both are reported alike, so unauthorized
            engineers cannot discover which customers exist.
    """
    customer_id = find_customer_id(session, payload.customer_reference)
    try:
        require_customer_access(session, engineer.id, customer_id)
    except CustomerAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Customer access denied."
        ) from None
    investigation = Investigation(
        customer_id=customer_id,
        customer_reference=payload.customer_reference,
        created_by_engineer_id=engineer.id,
        problem_description=payload.problem_description,
    )
    session.add(investigation)
    session.flush()
    job = enqueue_job(session, investigation.id)
    session.commit()
    session.refresh(investigation)

    # The problem description is free text that may contain customer data, so it is not logged.
    logger.info(
        "Investigation created: investigation_id=%s customer_id=%s customer_reference=%s"
        " status=%s job_id=%s engineer_id=%s",
        investigation.id,
        investigation.customer_id,
        investigation.customer_reference,
        investigation.status,
        job.id,
        engineer.id,
    )
    response.headers["Location"] = str(
        request.url_for("get_investigation", investigation_id=investigation.id)
    )
    return investigation


@router.get("", response_model=list[InvestigationSummary])
def list_investigations(
    session: SessionDependency,
    engineer: CurrentEngineer,
    customer_reference: Annotated[
        str | None,
        Query(max_length=CUSTOMER_REFERENCE_MAX_LENGTH, pattern=r"^[^\x00]*$"),
    ] = None,
    investigation_status: Annotated[InvestigationStatus | None, Query(alias="status")] = None,
    mine: bool = False,
    limit: Annotated[int, Query(ge=1, le=LIST_MAX_LIMIT)] = LIST_DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Investigation]:
    """List investigations of the customers the engineer may access, newest first.

    Investigations of customers the engineer is not currently authorized to
    access are never listed, whoever created them. A customer reference the
    engineer may not access, or that does not exist, lists nothing, so
    unauthorized engineers cannot discover which customers exist.

    Args:
        session: The request's database session.
        engineer: The authenticated engineer.
        customer_reference: Only list investigations of this customer.
        investigation_status: Only list investigations with this status.
        mine: Only list investigations the engineer created.
        limit: The maximum number of investigations to return.
        offset: The number of investigations to skip, for paging.

    Returns:
        The investigations, by creation time, newest first.
    """
    statement = select(Investigation).where(
        Investigation.customer_id.in_(accessible_customer_ids(engineer.id))
    )
    if customer_reference is not None:
        customer_id = find_customer_id(session, customer_reference.strip())
        if customer_id is None:
            return []
        statement = statement.where(Investigation.customer_id == customer_id)
    if investigation_status is not None:
        statement = statement.where(Investigation.status == investigation_status)
    if mine:
        statement = statement.where(Investigation.created_by_engineer_id == engineer.id)
    statement = statement.order_by(Investigation.created_at.desc(), Investigation.id.desc())
    return list(session.scalars(statement.offset(offset).limit(limit)).all())


@router.get("/{investigation_id}", response_model=InvestigationRead)
def get_investigation(
    investigation: AuthorizedInvestigation, session: SessionDependency
) -> InvestigationRead:
    """Return an investigation by its ID, with its diagnosis once it is completed.

    Args:
        investigation: The investigation, after checking the engineer may access
            its customer; an unknown or inaccessible investigation returns 404.
        session: The request's database session.

    Returns:
        The investigation.
    """
    read = InvestigationRead.model_validate(investigation)
    # A diagnosis is committed together with the completed status. Reading it only for an
    # investigation loaded as completed keeps a completion committed since then from pairing
    # a new diagnosis with the earlier status.
    if investigation.status == InvestigationStatus.COMPLETED:
        read.diagnosis = _diagnosis(session, investigation)
    return read


def _not_completed() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT, detail="Investigation is not completed."
    )


@router.get("/{investigation_id}/feedback", response_model=FeedbackRead | None)
def read_feedback(
    investigation: AuthorizedInvestigation, session: SessionDependency, engineer: CurrentEngineer
) -> FeedbackRecord | None:
    """Return the engineer's own feedback on a completed investigation.

    Args:
        investigation: The investigation, after checking the engineer may access
            its customer; an unknown or inaccessible investigation returns 404.
        session: The request's database session.
        engineer: The authenticated engineer.

    Returns:
        The engineer's feedback, or ``null`` if they have given none.

    Raises:
        HTTPException: 409 if the investigation is not completed.
    """
    try:
        return get_feedback(session, investigation, engineer.id)
    except InvestigationNotCompletedError:
        raise _not_completed() from None


@router.put("/{investigation_id}/feedback", response_model=FeedbackRead)
def put_feedback(
    payload: FeedbackWrite,
    investigation: AuthorizedInvestigation,
    session: SessionDependency,
    engineer: CurrentEngineer,
    publisher: Annotated[FeedbackPublisher, Depends(get_feedback_publisher)],
) -> FeedbackRead:
    """Create or update the engineer's own rating of a completed investigation.

    Each engineer has one rating per investigation; saving again changes it.
    Once the rating is committed, it is published to Phoenix; the outcome of
    publication never changes the response.

    Args:
        payload: The validated request body.
        investigation: The investigation, after checking the engineer may access
            its customer; an unknown or inaccessible investigation returns 404.
        session: The request's database session.
        engineer: The authenticated engineer.
        publisher: Publishes the saved rating to Phoenix.

    Returns:
        The saved feedback.

    Raises:
        HTTPException: 409 if the investigation is not completed.
    """
    try:
        feedback = save_feedback(session, investigation, engineer.id, payload.rating)
    except InvestigationNotCompletedError:
        raise _not_completed() from None
    session.commit()
    saved = FeedbackRead.model_validate(feedback)
    publisher.publish(session, feedback.id)
    return saved


@router.get("/{investigation_id}/events", response_class=EventSourceResponse)
async def stream_investigation_events(
    investigation: AuthorizedInvestigation,
    session: SessionDependency,
    current: CurrentSession,
    last_event_id: Annotated[str | None, Header()] = None,
    resume_after: Annotated[str | None, Query(alias="last_event_id", max_length=64)] = None,
) -> AsyncIterable[ServerSentEvent]:
    """Stream an investigation's persisted progress as server-sent events.

    Events, built only from persisted state, so a reconnecting client
    recovers everything it missed:

    - ``evidence``: a piece of stored evidence, in storage order, with the
      evidence ID as the event ID. A client that reconnects with the last ID
      it received in ``Last-Event-ID`` receives only later evidence; without
      it, or with an ID that is not this investigation's evidence, all
      evidence is replayed.
    - ``activity``: a stored activity event, such as the start of a workflow
      phase, with its ID, kind, and storage time, in storage order. Every
      stream sends all of the investigation's activity once, whatever its
      cursor, then activity stored later, after the evidence of the same
      check. Activity events have no event ID, so they never move the
      evidence cursor; clients recognize activity they already have by its
      ID and order it by its storage time.
    - ``status``: the investigation's status and when its customer access was
      verified, sent when the stream starts and whenever they change.
    - ``end``: the final status of a ``completed`` or ``failed`` investigation,
      sent after all its evidence and activity; the stream then closes.
      Clients should stop reconnecting and retrieve the investigation for its
      diagnosis and validation outcome.

    A client that opens a new stream, rather than letting the browser
    reconnect, can resume with the ``last_event_id`` query parameter instead
    of the header, which browsers do not let pages set. The header takes
    precedence, so when the browser later reconnects such a stream on its own
    with the ID of later evidence, it resumes from that evidence.

    The engineer's session and customer access are rechecked whenever the
    stream checks for progress. If either has ended, the stream closes without
    further events, and reconnecting returns 401 or 404.

    Args:
        investigation: The investigation, after checking the engineer may access
            its customer; an unknown or inaccessible investigation returns 404.
        session: The request's database session, closed between checks so an
            open stream does not hold a database connection.
        current: The request's authenticated session.
        last_event_id: The ``Last-Event-ID`` header of a reconnecting client.
        resume_after: The ``last_event_id`` query parameter, used only without
            the header.

    Yields:
        The progress events.
    """
    session.close()
    cursor = _parse_event_id(last_event_id if last_event_id is not None else resume_after)
    logger.info(
        "Investigation event stream opened: investigation_id=%s engineer_id=%s resumed=%s"
        " cursor_source=%s",
        investigation.id,
        current.engineer.id,
        cursor is not None,
        _cursor_source(last_event_id, resume_after),
    )
    reported: StatusEvent | None = None
    sent_activity: set[uuid.UUID] = set()
    while True:
        progress = await anyio.to_thread.run_sync(
            _poll_progress, session, current, investigation, cursor
        )
        if progress is None:
            logger.info(
                "Investigation event stream closed, access ended: investigation_id=%s"
                " engineer_id=%s",
                investigation.id,
                current.engineer.id,
            )
            return
        for item in progress.evidence:
            cursor = item.id
            yield ServerSentEvent(event="evidence", id=str(item.id), data=_evidence_reference(item))
        for record in progress.activity:
            if record.id not in sent_activity:
                sent_activity.add(record.id)
                yield _activity_event(record)
        latest = StatusEvent(
            status=progress.status,
            updated_at=progress.updated_at,
            customer_access_verified_at=progress.customer_access_verified_at,
        )
        if latest != reported:
            reported = latest
            yield ServerSentEvent(event="status", data=latest)
        if progress.is_terminal:
            yield ServerSentEvent(event="end", data=latest)
            logger.info(
                "Investigation event stream ended: investigation_id=%s engineer_id=%s status=%s",
                investigation.id,
                current.engineer.id,
                progress.status,
            )
            return
        await anyio.sleep(PROGRESS_POLL_INTERVAL_SECONDS)


def _cursor_source(header: str | None, query: str | None) -> str:
    if header is not None:
        return "header"
    return "query" if query is not None else "none"


def _parse_event_id(value: str | None) -> uuid.UUID | None:
    if value is None:
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


def _poll_progress(
    session: Session,
    current: AuthenticatedSession,
    investigation: Investigation,
    after_evidence_id: uuid.UUID | None,
) -> Progress | None:
    """Recheck access and read new progress, or return ``None`` if access has ended."""
    try:
        if not is_session_active(session, current.id):
            return None
        try:
            require_customer_access(session, current.engineer.id, investigation.customer_id)
        except CustomerAccessDeniedError:
            return None
        return read_progress(session, investigation, after_evidence_id)
    finally:
        # Releases the connection between checks; loaded rows stay usable.
        session.close()


def _diagnosis(session: Session, investigation: Investigation) -> DiagnosisRead | None:
    record = session.get(DiagnosisRecord, investigation.id)
    if record is None:
        return None
    diagnosis = Diagnosis.model_validate(record.content)
    referenced = [uuid.UUID(item) for item in diagnosis.evidence_ids()]
    # References were checked when the diagnosis was stored; filtering again keeps
    # another investigation's or customer's evidence out of the response regardless.
    evidence = session.scalars(
        select(EvidenceRecord).where(
            EvidenceRecord.id.in_(referenced),
            EvidenceRecord.investigation_id == investigation.id,
            EvidenceRecord.customer_id == investigation.customer_id,
        )
    ).all()
    by_id = {record.id: record for record in evidence}
    return DiagnosisRead(
        **diagnosis.model_dump(),
        confidence_label=CONFIDENCE_LABELS[diagnosis.confidence],
        supporting_evidence=[
            _evidence_reference(by_id[item]) for item in referenced if item in by_id
        ],
        created_at=record.created_at,
    )
