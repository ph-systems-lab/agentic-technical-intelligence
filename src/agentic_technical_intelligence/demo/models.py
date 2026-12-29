"""Demo Mode persistence models."""

import uuid
from datetime import datetime

from sqlalchemy import BigInteger, CheckConstraint, DateTime, ForeignKey, Index, Integer, func, text
from sqlalchemy.orm import Mapped, mapped_column

from agentic_technical_intelligence.database import Base
from agentic_technical_intelligence.identity.models import Engineer
from agentic_technical_intelligence.investigations.models import Investigation, Job


class WorkerInterruption(Base):
    """A demo operator's request to interrupt the worker executing an investigation.

    An investigation can be interrupted at most once, so repeated requests
    cannot keep it from finishing. The worker that holds the job's active
    lease records ``interrupted_at`` and ``interrupted_attempt`` when it stops
    executing the job; until then the request is pending. The job is then
    recovered through ordinary lease expiry, as after a worker crash.
    """

    __tablename__ = "worker_interruptions"
    __table_args__ = (
        # Keeps the workers' checks for pending requests fast.
        Index(
            "ix_worker_interruptions_pending_job_id",
            "job_id",
            postgresql_where=text("interrupted_at IS NULL"),
        ),
        CheckConstraint(
            "(interrupted_at IS NULL) = (interrupted_attempt IS NULL)", name="interrupted"
        ),
        {"schema": "demo"},
    )

    investigation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(Investigation.id), primary_key=True
    )
    job_id: Mapped[int] = mapped_column(BigInteger, ForeignKey(Job.id))
    requested_by_engineer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Engineer.id))
    requested_attempt: Mapped[int] = mapped_column(Integer)
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    interrupted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    interrupted_attempt: Mapped[int | None] = mapped_column(Integer)
