"""Service incident persistence models.

An incident affects one or more services. It affects every customer if
``affects_all_customers`` is set; otherwise only the customers linked to it in
``incident_customers``. Which other customers an incident affects is never
returned to an investigation.

Ingestion contract: incident titles, summaries, and update messages are read
by engineers and the investigation agent. Whatever writes them must not
include credentials, tokens, connection strings, or customer data such as
names or account references; describe the service impact instead. Reads
redact recognized secrets as defense in depth, but that redaction is best
effort; see ``redaction``.
"""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.database import Base

INCIDENT_REFERENCE_MAX_LENGTH = 32


class IncidentStatus(StrEnum):
    """Where an incident is in its response, as published in status updates."""

    INVESTIGATING = "investigating"
    IDENTIFIED = "identified"
    MONITORING = "monitoring"
    RESOLVED = "resolved"


class IncidentImpact(StrEnum):
    """How severely an incident affects the services it affects."""

    MINOR = "minor"
    MAJOR = "major"
    CRITICAL = "critical"


class Service(StrEnum):
    """A customer-facing service of the platform that an incident can affect."""

    API = "api"
    AUTHENTICATION = "authentication"
    DATA_IMPORTS = "data_imports"
    INTEGRATIONS = "integrations"
    DASHBOARDS = "dashboards"
    REPORTING = "reporting"


def _values(values: type[StrEnum]) -> str:
    return ", ".join(f"'{value.value}'" for value in values)


class Incident(Base):
    """A service incident.

    An incident is resolved exactly when ``resolved_at`` is set, which is not
    before ``started_at``. ``reference`` is its human-readable identifier,
    such as ``INC-2041``.
    """

    __tablename__ = "incidents"
    __table_args__ = (
        CheckConstraint(f"status IN ({_values(IncidentStatus)})", name="status"),
        CheckConstraint(f"impact IN ({_values(IncidentImpact)})", name="impact"),
        CheckConstraint(
            f"(resolved_at IS NOT NULL) = (status = '{IncidentStatus.RESOLVED.value}')",
            name="resolved_at_status",
        ),
        CheckConstraint("resolved_at >= started_at", name="resolved_after_start"),
        {"schema": "incidents"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    reference: Mapped[str] = mapped_column(String(INCIDENT_REFERENCE_MAX_LENGTH), unique=True)
    title: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32))
    impact: Mapped[str] = mapped_column(String(32))
    summary: Mapped[str] = mapped_column(Text)
    affects_all_customers: Mapped[bool]
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IncidentService(Base):
    """A service an incident affects."""

    __tablename__ = "incident_services"
    __table_args__ = (
        CheckConstraint(f"service IN ({_values(Service)})", name="service"),
        {"schema": "incidents"},
    )

    incident_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Incident.id), primary_key=True)
    service: Mapped[str] = mapped_column(String(32), primary_key=True)


class IncidentCustomer(Base):
    """A customer affected by an incident that does not affect all customers."""

    __tablename__ = "incident_customers"
    __table_args__ = {"schema": "incidents"}

    incident_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Incident.id), primary_key=True)
    customer_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(Customer.id), primary_key=True, index=True
    )


class IncidentUpdate(Base):
    """A status update published during an incident, such as a mitigation notice."""

    __tablename__ = "incident_updates"
    __table_args__ = (
        CheckConstraint(f"status IN ({_values(IncidentStatus)})", name="status"),
        Index(None, "incident_id", "posted_at"),
        {"schema": "incidents"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    incident_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Incident.id))
    status: Mapped[str] = mapped_column(String(32))
    message: Mapped[str] = mapped_column(Text)
    posted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
