"""Helpers for API tests that authenticate as engineers with real sessions."""

import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity.dependencies import require_session
from agentic_technical_intelligence.identity.models import Engineer
from agentic_technical_intelligence.identity.sessions import (
    AuthenticatedEngineer,
    AuthenticatedSession,
    create_session,
)
from agentic_technical_intelligence.investigations.models import (
    ActivityRecord,
    EvidenceRecord,
    Investigation,
    InvestigationStatus,
)

from .access_helpers import TEST_ISSUER


class ApiClient:
    """Sends API requests as a chosen engineer, each with a real, stored session.

    Authentication itself is covered by ``test_auth.py``; the session dependency
    is overridden so requests skip cookies, but the session row exists, so
    endpoints that recheck it see a valid session until it is deleted.
    """

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.client = TestClient(app)
        self._session_factory = session_factory
        self._current: AuthenticatedSession | None = None

        def override_session() -> Iterator[Session]:
            with session_factory() as session:
                yield session

        def current_session() -> AuthenticatedSession:
            assert self._current is not None, "Call act_as first."
            return self._current

        app.dependency_overrides[get_session] = override_session
        app.dependency_overrides[require_session] = current_session

    def act_as(self, engineer_id: uuid.UUID) -> AuthenticatedSession:
        """Sign in as an engineer, creating the engineer if needed, and return the session."""
        with self._session_factory.begin() as session:
            if session.get(Engineer, engineer_id) is None:
                session.add(
                    Engineer(id=engineer_id, oidc_issuer=TEST_ISSUER, oidc_subject=str(engineer_id))
                )
                session.flush()
            created = create_session(session, engineer_id, timedelta(hours=1))
        engineer = AuthenticatedEngineer(id=engineer_id, email=None, display_name=None)
        self._current = AuthenticatedSession(id=created.id, engineer=engineer, csrf_token="test")
        return self._current


@dataclass(frozen=True)
class StreamEvent:
    """A server-sent event parsed from a response body."""

    event: str
    data: Any
    id: str | None


def parse_events(body: str) -> list[StreamEvent]:
    """Parse a ``text/event-stream`` body, ignoring comments such as keep-alive pings."""
    events = []
    for block in body.split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if line.startswith(":") or ": " not in line:
                continue
            name, value = line.split(": ", 1)
            fields[name] = value
        if "event" in fields:
            events.append(
                StreamEvent(fields["event"], json.loads(fields["data"]), fields.get("id"))
            )
    return events


def add_investigation(
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID | None,
    engineer_id: uuid.UUID | None,
    status: InvestigationStatus = InvestigationStatus.PENDING,
    created_at: datetime | None = None,
    customer_reference: str = "CUST-1001",
) -> uuid.UUID:
    """Store an investigation directly, without queuing a job, and return its ID."""
    investigation = Investigation(
        customer_id=customer_id,
        customer_reference=customer_reference,
        created_by_engineer_id=engineer_id,
        problem_description="API requests return 401.",
        status=status,
        result="Done." if status == InvestigationStatus.COMPLETED else None,
    )
    if created_at is not None:
        investigation.created_at = created_at
    with session_factory.begin() as session:
        session.add(investigation)
    return investigation.id


def add_evidence(
    session_factory: sessionmaker[Session],
    investigation_id: uuid.UUID,
    customer_id: uuid.UUID,
    stored_at: datetime,
    *,
    source: str = "mcp:get_customer",
    data: dict[str, Any] | None = None,
    summary: str | None = None,
) -> uuid.UUID:
    """Store an observed tool result, as the checkpoint saver would, and return its ID."""
    tool = source.removeprefix("mcp:")
    record = EvidenceRecord(
        id=uuid.uuid4(),
        investigation_id=investigation_id,
        customer_id=customer_id,
        source=source,
        outcome="observed",
        summary=summary or f"Result of tool {tool}.",
        observed_at=stored_at,
        data=data if data is not None else {"customer_id": str(customer_id)},
        created_at=stored_at,
    )
    with session_factory.begin() as session:
        session.add(record)
    return record.id


def add_activity(
    session_factory: sessionmaker[Session],
    investigation_id: uuid.UUID,
    customer_id: uuid.UUID,
    stored_at: datetime,
    kind: str = "review_started",
) -> uuid.UUID:
    """Store an activity event, as the checkpoint saver would, and return its ID."""
    record = ActivityRecord(
        id=uuid.uuid4(),
        investigation_id=investigation_id,
        customer_id=customer_id,
        kind=kind,
        created_at=stored_at,
    )
    with session_factory.begin() as session:
        session.add(record)
    return record.id


def at(seconds: int) -> datetime:
    """Return a fixed time, ``seconds`` after a base time, for ordering test rows."""
    return datetime(2026, 11, 12, 9, 0, tzinfo=UTC) + timedelta(seconds=seconds)
