"""Demo Mode access endpoint and the authorization check for demo operator actions.

Hiding Demo Mode in the browser is not a security boundary. The router applies
``require_demo_operator`` to every endpoint it serves, so endpoints added to it
inherit the check; handlers that need the operator's identity can also declare
``DemoOperator``, which FastAPI resolves once per request.

The router is registered even while Demo Mode is disabled. The check then
answers ``404``, as if the endpoints did not exist, so access control stays in
this one dependency instead of depending on how the application was assembled.
"""

import logging
import uuid
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.demo.config import DemoSettings, get_demo_settings
from agentic_technical_intelligence.demo.worker_recovery import (
    InterruptionRejectedError,
    RecoveryPhase,
    RecoveryState,
    read_recovery_state,
    request_interruption,
)
from agentic_technical_intelligence.identity.authorization import (
    CustomerAccessDeniedError,
    has_role,
    require_customer_access,
)
from agentic_technical_intelligence.identity.dependencies import CurrentEngineer
from agentic_technical_intelligence.identity.models import Role
from agentic_technical_intelligence.identity.sessions import AuthenticatedEngineer
from agentic_technical_intelligence.investigations.models import Investigation, InvestigationStatus
from agentic_technical_intelligence.investigations.progress import count_evidence_after

logger = logging.getLogger(__name__)


class DemoAccessRead(BaseModel):
    """Confirms that the engineer may use Demo Mode."""

    status: Literal["available"] = "available"


class WorkerRecoveryRead(BaseModel):
    """The persisted state of a Worker Recovery demonstration; see ``worker_recovery``.

    The investigation's evidence and status continue on its ordinary event stream.
    """

    investigation_id: uuid.UUID
    investigation_status: InvestigationStatus
    phase: RecoveryPhase
    requested_at: datetime
    requested_attempt: int
    interrupted_at: datetime | None
    interrupted_attempt: int | None
    current_attempt: int
    lease_expires_at: datetime | None


class StreamReplayProbeRead(BaseModel):
    """How much evidence an investigation has stored after a client's last received evidence.

    The SSE Reconnection demonstration keeps its event stream disconnected
    until this reports missed evidence, so the replay it then shows is real.
    It reports only a count; the evidence itself is sent on the event stream.
    """

    investigation_id: uuid.UUID
    investigation_status: InvestigationStatus
    evidence_after: int


def require_demo_operator(
    engineer: CurrentEngineer,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[DemoSettings, Depends(get_demo_settings)],
) -> AuthenticatedEngineer:
    """Allow a request only from a demo operator while Demo Mode is enabled.

    The role is read from PostgreSQL on every request, so revoking it takes
    effect immediately. Demo operators get no customer access from this role.

    Args:
        engineer: The authenticated engineer.
        session: The request's database session.
        settings: The Demo Mode settings.

    Returns:
        The authenticated demo operator.

    Raises:
        HTTPException: 404 if Demo Mode is disabled, as if demo endpoints did not
            exist; 403 if the engineer is not a demo operator.
    """
    if not settings.enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
    if not has_role(session, engineer.id, Role.DEMO_OPERATOR):
        logger.warning("Demo access denied: engineer_id=%s", engineer.id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Demo Mode requires a demo operator."
        )
    return engineer


DemoOperator = Annotated[AuthenticatedEngineer, Depends(require_demo_operator)]

router = APIRouter(prefix="/demo", tags=["demo"], dependencies=[Depends(require_demo_operator)])


@router.get("/access", response_model=DemoAccessRead)
def get_demo_access(response: Response) -> DemoAccessRead:
    """Confirm that the engineer may use Demo Mode in this environment.

    The browser uses the status code to decide what to show: ``200`` for a demo
    operator while Demo Mode is enabled, ``403`` for other engineers, and ``404``
    while Demo Mode is disabled.

    The router's ``require_demo_operator`` dependency has already authorized
    the request.

    Args:
        response: The outgoing response, used to prevent caching.

    Returns:
        The confirmation.
    """
    response.headers["Cache-Control"] = "no-store"
    return DemoAccessRead()


def _operator_investigation(
    investigation_id: uuid.UUID,
    operator: DemoOperator,
    session: Annotated[Session, Depends(get_session)],
) -> Investigation:
    """Return an investigation the demo operator started and may still access.

    Limiting demonstrations to the operator's own investigations keeps them
    from affecting other engineers' work.

    Raises:
        HTTPException: 404 if no such investigation exists, the operator did
            not start it, or the operator may not access its customer; all are
            reported alike, so no other investigation can be discovered.
    """
    not_found = HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail="Investigation not found."
    )
    investigation = session.get(Investigation, investigation_id)
    if investigation is None or investigation.created_by_engineer_id != operator.id:
        raise not_found
    try:
        require_customer_access(session, operator.id, investigation.customer_id)
    except CustomerAccessDeniedError:
        raise not_found from None
    return investigation


OperatorInvestigation = Annotated[Investigation, Depends(_operator_investigation)]


def _recovery_read(state: RecoveryState) -> WorkerRecoveryRead:
    return WorkerRecoveryRead.model_validate(state, from_attributes=True)


@router.post(
    "/worker-recovery/{investigation_id}/interruption",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=WorkerRecoveryRead,
)
def interrupt_worker(
    investigation: OperatorInvestigation,
    operator: DemoOperator,
    session: Annotated[Session, Depends(get_session)],
    response: Response,
) -> WorkerRecoveryRead:
    """Ask the worker executing the operator's investigation to stop, for recovery.

    Only the request is stored; the worker holding the job's lease stops
    executing it, and the job is then recovered through ordinary lease
    expiry. Follow progress with ``GET /demo/worker-recovery/{investigation_id}``
    and the investigation's event stream.

    Args:
        investigation: The operator's investigation; others return 404.
        operator: The demo operator.
        session: The request's database session.
        response: The outgoing response, used to prevent caching.

    Returns:
        The demonstration's state.

    Raises:
        HTTPException: 409 if the investigation is not running, no worker holds
            its job under an active lease, it has no stored evidence yet, or
            it was already interrupted.
    """
    try:
        request_interruption(session, investigation, operator.id)
    except InterruptionRejectedError as exc:
        session.rollback()
        logger.info(
            "Worker interruption rejected: investigation_id=%s engineer_id=%s reason=%s",
            investigation.id,
            operator.id,
            exc.reason,
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=exc.reason) from None
    session.commit()
    state = read_recovery_state(session, investigation)
    if state is None:
        raise RuntimeError(f"Interruption of investigation {investigation.id} was not stored.")
    response.headers["Cache-Control"] = "no-store"
    return _recovery_read(state)


@router.get("/worker-recovery/{investigation_id}", response_model=WorkerRecoveryRead)
def get_worker_recovery(
    investigation: OperatorInvestigation,
    session: Annotated[Session, Depends(get_session)],
    response: Response,
) -> WorkerRecoveryRead:
    """Return the persisted state of the interruption and recovery of the operator's investigation.

    Args:
        investigation: The operator's investigation; others return 404.
        session: The request's database session.
        response: The outgoing response, used to prevent caching.

    Returns:
        The demonstration's state.

    Raises:
        HTTPException: 404 if no interruption was requested for the investigation.
    """
    state = read_recovery_state(session, investigation)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No interruption was requested."
        )
    response.headers["Cache-Control"] = "no-store"
    return _recovery_read(state)


@router.get("/sse-replay/{investigation_id}", response_model=StreamReplayProbeRead)
def get_stream_replay_probe(
    investigation: OperatorInvestigation,
    after: Annotated[uuid.UUID, Query()],
    session: Annotated[Session, Depends(get_session)],
    response: Response,
) -> StreamReplayProbeRead:
    """Count the evidence the operator's investigation stored after the given evidence.

    The status is read before the count, as the event stream reads them, so a
    terminal status means the count includes all remaining evidence.

    Args:
        investigation: The operator's investigation; others return 404.
        after: The ID of the last evidence the demonstration's stream received.
        session: The request's database session.
        response: The outgoing response, used to prevent caching.

    Returns:
        The investigation's status and the number of evidence records stored after ``after``.

    Raises:
        HTTPException: 422 if ``after`` is not the investigation's evidence, so a
            count is never reported from the beginning instead of the cursor.
    """
    evidence_after = count_evidence_after(session, investigation, after)
    if evidence_after is None:
        logger.info(
            "Stream replay probe with unknown cursor: investigation_id=%s", investigation.id
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The evidence is not this investigation's.",
        )
    response.headers["Cache-Control"] = "no-store"
    return StreamReplayProbeRead(
        investigation_id=investigation.id,
        investigation_status=investigation.status,
        evidence_after=evidence_after,
    )
