"""Investigation and job persistence models."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from agentic_technical_intelligence.customers.models import CUSTOMER_REFERENCE_MAX_LENGTH, Customer
from agentic_technical_intelligence.database import Base
from agentic_technical_intelligence.identity.models import Engineer
from agentic_technical_intelligence.investigations.activity import (
    ACTIVITY_KIND_MAX_LENGTH,
    ACTIVITY_KIND_PATTERN,
)

# Lengths of OpenTelemetry trace and span IDs in lowercase hex.
TRACE_ID_LENGTH = 32
SPAN_ID_LENGTH = 16


class InvestigationStatus(StrEnum):
    """Lifecycle status of an investigation."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    # Not executed because its initiating engineer is not authorized to access its customer,
    # or stopped because a tool call was rejected, model inference failed, the model's
    # decisions were repeatedly rejected, the model context could not fit its configured
    # limit during execution, no valid diagnosis could be generated or stored, or no diagnosis
    # passed semantic validation.
    FAILED = "failed"


class ValidationOutcome(StrEnum):
    """The outcome of a finished investigation's semantic diagnosis validation.

    Separate from the diagnosis's confidence, which says how well the evidence
    supports a conclusion; the validation outcome says whether the validator agreed.
    """

    # The validator accepted the diagnosis.
    ACCEPTED = "accepted"
    # The validator was unavailable and the diagnosis was never rejected, nor possibly rejected
    # in an interrupted validation, so it is shown with a disclosure that it was not validated.
    UNAVAILABLE = "unavailable"
    # No acceptable diagnosis was reached; the investigation failed without one.
    UNSUCCESSFUL = "unsuccessful"
    # The application reported insufficient evidence itself, so there was nothing to validate.
    NOT_REQUIRED = "not_required"


class JobStatus(StrEnum):
    """Lifecycle status of a queued job."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def _status_type(enum_class: type[StrEnum]) -> Enum:
    """Store a status enum as a bounded string with a CHECK constraint on its values."""
    return Enum(
        enum_class,
        name="status",
        native_enum=False,
        create_constraint=True,
        length=32,
        values_callable=lambda statuses: [status.value for status in statuses],
    )


# A validation outcome is recorded only with the final status it belongs to; see
# ``Investigation``.
VALIDATION_OUTCOME_CHECK = (
    "validation_outcome IS NULL"
    " OR (validation_outcome = 'unsuccessful' AND status = 'failed')"
    " OR (validation_outcome IN ('accepted', 'unavailable', 'not_required')"
    " AND status = 'completed')"
)


class Investigation(Base):
    """A technical support investigation requested for a customer.

    ``customer_id`` is the verified customer that authorizes access to the
    investigation, and ``created_by_engineer_id`` is the authenticated engineer
    who started it; the worker executes it only while that engineer may access
    the customer. Both are ``NULL`` only for investigations created before
    customer records existed; no engineer may access those, and they are never
    executed.

    ``validation_outcome`` is the result of semantic diagnosis validation,
    stored in the transaction that sets the final status: ``unsuccessful`` only
    on a failed investigation, any other outcome only on a completed one.
    It is ``NULL`` for investigations finished without semantic validation,
    including those finished before it existed, and while unfinished.

    ``customer_access_verified_at`` is when a worker first claimed the
    investigation with that access confirmed. It records a past check, not
    current authorization, so it is kept if access is later revoked. It is
    ``NULL`` until then, and for investigations executed before it was recorded.
    """

    __tablename__ = "investigations"
    __table_args__ = (
        # A completed investigation always has a result.
        CheckConstraint("status <> 'completed' OR result IS NOT NULL", name="result"),
        CheckConstraint(VALIDATION_OUTCOME_CHECK, name="validation_outcome"),
        {"schema": "investigations"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    customer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey(Customer.id), index=True)
    customer_reference: Mapped[str] = mapped_column(String(CUSTOMER_REFERENCE_MAX_LENGTH))
    created_by_engineer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey(Engineer.id))
    problem_description: Mapped[str] = mapped_column(Text)
    status: Mapped[InvestigationStatus] = mapped_column(
        _status_type(InvestigationStatus), default=InvestigationStatus.PENDING
    )
    result: Mapped[str | None] = mapped_column(Text)
    validation_outcome: Mapped[str | None] = mapped_column(String(32))
    customer_access_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Job(Base):
    """A unit of queued work that executes one investigation.

    Jobs are claimed in FIFO order of ``id``, which increases with insertion order.
    A ``running`` job is owned by the worker holding its ``lease_token`` until the
    lease expires; an expired job may be reclaimed with a new token, so a job can
    execute more than once.

    The lease token is a credential: while the lease is active, it authenticates
    the job's MCP tool calls. It must never appear in logs, traces, LLM prompts,
    or API responses.
    """

    __tablename__ = "jobs"
    __table_args__ = (
        # Keeps finding the oldest queued job fast as completed jobs accumulate.
        Index("ix_jobs_queued", "id", postgresql_where=text("status = 'queued'")),
        # Keeps finding running jobs with expired leases fast.
        Index(
            "ix_jobs_running_lease_expires_at",
            "lease_expires_at",
            postgresql_where=text("status = 'running'"),
        ),
        # A job holds a lease exactly while it is running.
        CheckConstraint(
            "(status = 'running' AND lease_token IS NOT NULL AND lease_expires_at IS NOT NULL)"
            " OR (status <> 'running' AND lease_token IS NULL AND lease_expires_at IS NULL)",
            name="lease",
        ),
        {"schema": "investigations"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    investigation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("investigations.investigations.id")
    )
    status: Mapped[JobStatus] = mapped_column(_status_type(JobStatus), default=JobStatus.QUEUED)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_token: Mapped[uuid.UUID | None]
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))


class EvidenceRecord(Base):
    """Original evidence gathered by an investigation, stored durably.

    Rows are written by the lease-fenced checkpoint saver together with the
    workflow checkpoint that records them, and are never updated; see
    ``evidence``. ``customer_id`` is the investigation's verified customer when
    the evidence was stored. Evidence is kept when its investigation fails.
    """

    __tablename__ = "evidence"
    __table_args__ = (
        CheckConstraint(
            "outcome IS NULL OR outcome IN ('observed', 'unavailable')", name="outcome"
        ),
        {"schema": "investigations"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    investigation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Investigation.id), index=True)
    customer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Customer.id))
    source: Mapped[str] = mapped_column(Text)
    outcome: Mapped[str | None] = mapped_column(String(32))
    summary: Mapped[str] = mapped_column(Text)
    observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    data: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


ACTIVITY_KIND_CHECK = f"kind ~ '{ACTIVITY_KIND_PATTERN}'"


class ActivityRecord(Base):
    """An activity event of an investigation's workflow, stored durably.

    Rows are written by the lease-fenced checkpoint saver together with the
    workflow checkpoint that records them, and are never updated; see
    ``activity``. ``kind`` is a stable identifier the workflow defines; rows
    carry no content. ``customer_id`` is the investigation's verified customer
    when the event was stored.

    ``created_at`` is the start time of the storing transaction, and
    ``sequence_number`` increases with every row stored, so an investigation's
    events are ordered by ``created_at``, then ``sequence_number``, as they
    were stored.
    """

    __tablename__ = "activity_events"
    __table_args__ = (
        CheckConstraint(ACTIVITY_KIND_CHECK, name="kind"),
        {"schema": "investigations"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    investigation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Investigation.id), index=True)
    customer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Customer.id))
    kind: Mapped[str] = mapped_column(String(ACTIVITY_KIND_MAX_LENGTH))
    sequence_number: Mapped[int] = mapped_column(BigInteger, Identity(always=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DiagnosisRecord(Base):
    """The accepted diagnosis of a completed investigation.

    Written once, in the transaction that completes the investigation, after
    its evidence references are checked against the investigation's stored
    evidence; see ``diagnosis``. ``content`` holds the structured diagnosis,
    including those references; ``confidence`` repeats its qualitative
    confidence for querying.

    The remaining columns describe the execution attempt that completed the
    investigation, for later curation and for publishing human feedback. Each
    is ``NULL`` when it was unavailable, never guessed:

    - ``trace_id`` and ``span_id``: the hex OpenTelemetry IDs of the
      attempt's ``investigation_attempt`` root span; ``NULL`` when tracing was
      disabled. For a recovered investigation, this is the attempt that
      completed it, not one that failed or was interrupted.
    - ``workflow_version``: the ``WORKFLOW_VERSION`` that completed it.
    - ``application_version``: the installed application package version.
    - ``configured_inference_provider`` and ``configured_inference_model``:
      the inference configuration of the completing attempt's worker. The
      model a provider actually served is reported per request and recorded
      only on the trace's LLM spans; it is not stored here. A diagnosis
      produced by an earlier attempt and recovered from its checkpoint may
      have been generated under another configuration.
    """

    __tablename__ = "diagnoses"
    __table_args__ = (
        CheckConstraint(
            "confidence IN ('high', 'moderate', 'low', 'insufficient_evidence')",
            name="confidence",
        ),
        {"schema": "investigations"},
    )

    investigation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(Investigation.id), primary_key=True
    )
    confidence: Mapped[str] = mapped_column(String(32))
    content: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    trace_id: Mapped[str | None] = mapped_column(String(TRACE_ID_LENGTH))
    span_id: Mapped[str | None] = mapped_column(String(SPAN_ID_LENGTH))
    workflow_version: Mapped[int | None] = mapped_column(Integer)
    application_version: Mapped[str | None] = mapped_column(String(64))
    configured_inference_provider: Mapped[str | None] = mapped_column(String(64))
    configured_inference_model: Mapped[str | None] = mapped_column(Text)


class FeedbackRating(StrEnum):
    """An engineer's judgment of a completed investigation's accuracy."""

    CORRECT = "correct"
    PARTIALLY_CORRECT = "partially_correct"
    INCORRECT = "incorrect"


class FeedbackRecord(Base):
    """An engineer's accuracy rating of a completed investigation.

    Each engineer has at most one rating per investigation, which they may
    change. ``customer_id`` repeats the investigation's customer, so feedback
    can be filtered by customer without trusting a join. The investigation's
    request, evidence, diagnosis, and run metadata are referenced through
    ``investigation_id``, not copied. ``data_origin`` records whether the
    feedback is known to concern synthetic data or to come from a demo
    engineer; see ``demo.data_origin``.

    The ``publication_*`` and ``published_*`` columns hold the last outcome of
    publishing the rating to Phoenix that could be recorded, for operators; see
    ``feedback_publication``. They describe what the API observed, not what
    Phoenix shows now. ``published_rating`` and ``published_at`` are the rating
    Phoenix last acknowledged, and when. The columns are ``NULL`` until an
    outcome is recorded.

    Feedback is an engineer's opinion, not ground truth: it is never used as
    evaluation data without curation.
    """

    __tablename__ = "feedback"
    __table_args__ = (
        UniqueConstraint("investigation_id", "engineer_id"),
        CheckConstraint("rating IN ('correct', 'partially_correct', 'incorrect')", name="rating"),
        CheckConstraint("data_origin IN ('synthetic', 'demo', 'unknown')", name="data_origin"),
        CheckConstraint(
            "publication_status IN ('published', 'failed', 'no_trace', 'disabled')",
            name="publication_status",
        ),
        {"schema": "investigations"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    investigation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Investigation.id))
    customer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Customer.id))
    engineer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Engineer.id))
    rating: Mapped[str] = mapped_column(String(32))
    data_origin: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    publication_status: Mapped[str | None] = mapped_column(String(32))
    publication_error: Mapped[str | None] = mapped_column(String(64))
    published_rating: Mapped[str | None] = mapped_column(String(32))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
