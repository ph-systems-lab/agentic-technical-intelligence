"""Service incident lookup for investigating whether a problem is a known incident.

The incidents relevant to a customer are those that affect all customers or
are linked to that customer, and that are ongoing or were resolved recently.
Results never say which other customers an incident affects.

Incident titles, summaries, and update messages are free text, so secret-shaped
substrings are redacted and the text is shortened before it leaves this
module. The bounds keep one oversized incident from making the whole result
too large to show the investigation agent. Redaction is best effort; see
``redaction``.
"""

import logging
import uuid
from collections import defaultdict
from datetime import datetime, timedelta

from pydantic import BaseModel
from sqlalchemy import ColumnElement, exists, func, or_, select
from sqlalchemy.orm import Session

from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.incidents.models import (
    Incident,
    IncidentCustomer,
    IncidentImpact,
    IncidentService,
    IncidentStatus,
    IncidentUpdate,
    Service,
)
from agentic_technical_intelligence.redaction import redact_secret_text

logger = logging.getLogger(__name__)

# Resolved incidents are listed if they were resolved in this period.
RESOLVED_LOOKBACK = timedelta(days=7)
# The most recently started relevant incidents that are listed.
INCIDENT_LIMIT = 20
# The most recent status updates listed for each incident.
UPDATE_LIMIT = 5
# The longest incident texts returned, after redaction and including the marker.
MAX_TITLE_LENGTH = 200
MAX_SUMMARY_LENGTH = 1500
MAX_UPDATE_MESSAGE_LENGTH = 500
TRUNCATION_MARKER = " [truncated]"


class IncidentUpdateEvidence(BaseModel):
    """A status update published during an incident.

    Attributes:
        status: The incident's status when the update was posted.
        message: What the update said, redacted and at most
            ``MAX_UPDATE_MESSAGE_LENGTH`` characters long.
        posted_at: When it was posted.
    """

    status: IncidentStatus
    message: str
    posted_at: datetime


class IncidentEvidence(BaseModel):
    """A service incident relevant to the customer.

    Attributes:
        incident_id: The incident's internal ID.
        reference: The incident's human-readable identifier, such as ``INC-2041``.
        title: The incident's title, redacted and at most ``MAX_TITLE_LENGTH``
            characters long.
        status: The incident's current status.
        impact: How severely it affects its services.
        affected_services: The services it affects, in alphabetical order.
        affects_all_customers: Whether it affects every customer; if not, it
            affects a set of customers that includes this one.
        summary: What is known about the incident's cause and impact,
            redacted and at most ``MAX_SUMMARY_LENGTH`` characters long.
        started_at: When it started.
        resolved_at: When it was resolved, or ``None`` if it is ongoing.
        latest_updates: Its ``UPDATE_LIMIT`` most recent status updates, newest first.
    """

    incident_id: uuid.UUID
    reference: str
    title: str
    status: IncidentStatus
    impact: IncidentImpact
    affected_services: list[Service]
    affects_all_customers: bool
    summary: str
    started_at: datetime
    resolved_at: datetime | None
    latest_updates: list[IncidentUpdateEvidence]


class ServiceIncidents(BaseModel):
    """Service incidents relevant to one customer.

    Attributes:
        customer_id: The customer's verified internal ID.
        status: The status incidents are limited to, or ``None``.
        service: The affected service incidents are limited to, or ``None``.
        generated_at: When the incidents were retrieved.
        resolved_since: Resolved incidents are listed only if they were
            resolved at or after this time.
        incident_count: The number of relevant incidents matching the filters.
        incidents: The ``INCIDENT_LIMIT`` most recently started of them,
            newest first.
    """

    customer_id: uuid.UUID
    status: IncidentStatus | None
    service: Service | None
    generated_at: datetime
    resolved_since: datetime
    incident_count: int
    incidents: list[IncidentEvidence]


def bounded_text(text: str, max_length: int) -> str:
    """Return incident text with secrets redacted, shortened to ``max_length``.

    Args:
        text: The stored text, untrusted free text.
        max_length: The longest text returned, including ``TRUNCATION_MARKER``.

    Returns:
        The text with secret-shaped substrings redacted and, if still longer
        than ``max_length``, cut and ended with ``TRUNCATION_MARKER``.
    """
    # Redacted before it is shortened, so a cut cannot separate a secret from its label.
    redacted = redact_secret_text(text)
    if len(redacted) <= max_length:
        return redacted
    return redacted[: max_length - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER


def _relevant_incidents(
    customer_id: uuid.UUID,
    status: IncidentStatus | None,
    service: Service | None,
    since: datetime,
    now: datetime,
) -> list[ColumnElement[bool]]:
    """Match the customer's ongoing and recently resolved incidents, excluding future ones."""
    affects_customer = exists().where(
        IncidentCustomer.incident_id == Incident.id, IncidentCustomer.customer_id == customer_id
    )
    conditions = [
        or_(Incident.affects_all_customers, affects_customer),
        Incident.started_at <= now,
        or_(Incident.resolved_at.is_(None), Incident.resolved_at >= since),
    ]
    if status is not None:
        conditions.append(Incident.status == status)
    if service is not None:
        conditions.append(
            exists().where(
                IncidentService.incident_id == Incident.id, IncidentService.service == service
            )
        )
    return conditions


def _affected_services(
    session: Session, incident_ids: list[uuid.UUID]
) -> dict[uuid.UUID, list[Service]]:
    services: dict[uuid.UUID, list[Service]] = defaultdict(list)
    rows = session.execute(
        select(IncidentService.incident_id, IncidentService.service)
        .where(IncidentService.incident_id.in_(incident_ids))
        .order_by(IncidentService.service)
    )
    for incident_id, service in rows:
        services[incident_id].append(Service(service))
    return services


def _latest_updates(
    session: Session, incident_ids: list[uuid.UUID]
) -> dict[uuid.UUID, list[IncidentUpdateEvidence]]:
    updates: dict[uuid.UUID, list[IncidentUpdateEvidence]] = defaultdict(list)
    rows = session.scalars(
        select(IncidentUpdate)
        .where(IncidentUpdate.incident_id.in_(incident_ids))
        .order_by(IncidentUpdate.posted_at.desc(), IncidentUpdate.id.desc())
    )
    for update in rows:
        latest = updates[update.incident_id]
        if len(latest) < UPDATE_LIMIT:
            latest.append(
                IncidentUpdateEvidence(
                    status=IncidentStatus(update.status),
                    message=bounded_text(update.message, MAX_UPDATE_MESSAGE_LENGTH),
                    posted_at=update.posted_at,
                )
            )
    return updates


def _incident_evidence(
    session: Session, conditions: list[ColumnElement[bool]]
) -> list[IncidentEvidence]:
    incidents = session.scalars(
        select(Incident)
        .where(*conditions)
        .order_by(Incident.started_at.desc(), Incident.id.desc())
        .limit(INCIDENT_LIMIT)
    ).all()
    incident_ids = [incident.id for incident in incidents]
    services = _affected_services(session, incident_ids)
    updates = _latest_updates(session, incident_ids)
    return [
        IncidentEvidence(
            incident_id=incident.id,
            reference=incident.reference,
            title=bounded_text(incident.title, MAX_TITLE_LENGTH),
            status=IncidentStatus(incident.status),
            impact=IncidentImpact(incident.impact),
            affected_services=services[incident.id],
            affects_all_customers=incident.affects_all_customers,
            summary=bounded_text(incident.summary, MAX_SUMMARY_LENGTH),
            started_at=incident.started_at,
            resolved_at=incident.resolved_at,
            latest_updates=updates[incident.id],
        )
        for incident in incidents
    ]


def get_service_incidents(
    session: Session,
    customer_id: uuid.UUID,
    status: IncidentStatus | None = None,
    service: Service | None = None,
) -> ServiceIncidents | None:
    """Return the service incidents relevant to a customer.

    Relevant incidents affect all customers or this customer, have started,
    and are ongoing or were resolved within ``RESOLVED_LOOKBACK``. Finding a
    customer does not authorize access to it; callers check access first. A
    customer without relevant incidents has an empty list.

    Args:
        session: The database session.
        customer_id: The customer's verified internal ID.
        status: Limits the incidents to those with this current status.
        service: Limits the incidents to those affecting this service.

    Returns:
        The incidents, or ``None`` if no customer has this ID.
    """
    if session.get(Customer, customer_id) is None:
        return None
    # The database clock decides the period, as it does for job leases.
    now = session.execute(select(func.now())).scalar_one()
    since = now - RESOLVED_LOOKBACK
    conditions = _relevant_incidents(customer_id, status, service, since, now)
    incident_count = session.execute(
        select(func.count()).select_from(Incident).where(*conditions)
    ).scalar_one()
    incidents = _incident_evidence(session, conditions)
    logger.info(
        "Service incidents retrieved: customer_id=%s status=%s service=%s incidents=%d",
        customer_id,
        status,
        service,
        incident_count,
    )
    return ServiceIncidents(
        customer_id=customer_id,
        status=status,
        service=service,
        generated_at=now,
        resolved_since=since,
        incident_count=incident_count,
        incidents=incidents,
    )
