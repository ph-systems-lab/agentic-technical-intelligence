"""API key, API authentication failure, integration, and import job persistence models.

Ingestion contract: these tables hold diagnostic data, which engineers and the
investigation agent read. Whatever writes them must not store credentials,
tokens, API key values or hashes, or raw connection strings, in any column,
including free text such as names, sources, endpoints, and error messages.
Record why something failed as a structured reason, such as
``ImportFailureReason``, and write messages that describe the failure without
quoting credentials or connection settings; a message built from an external
system's error must be sanitized first, for example with
``redaction.redact_secret_text``. Reads redact recognized secrets again as
defense in depth, but that redaction is best effort and does not make
violating this contract safe.

No API key values, hashes, or other credentials are stored, and neither are
integration connection settings or tokens. An API key is identified to
engineers by its non-secret ``key_prefix``, the leading characters that
customers also see in their key list.
"""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.database import Base

KEY_PREFIX_MAX_LENGTH = 32


class AuthenticationFailureReason(StrEnum):
    """Why an API request failed authentication with ``401 Unauthorized``."""

    MISSING_CREDENTIALS = "missing_credentials"
    UNKNOWN_KEY = "unknown_key"
    REVOKED_KEY = "revoked_key"
    EXPIRED_KEY = "expired_key"
    INSUFFICIENT_SCOPE = "insufficient_scope"


_REASONS = ", ".join(f"'{reason.value}'" for reason in AuthenticationFailureReason)


class ApiKey(Base):
    """An API key issued to a customer.

    A key is revoked once ``revoked_at`` is set, and expired from
    ``expires_at`` on; otherwise it is active.
    """

    __tablename__ = "api_keys"
    __table_args__ = (
        # Lets authentication failures reference a key of their own customer only.
        UniqueConstraint("id", "customer_id"),
        {"schema": "api_management"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    customer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Customer.id), index=True)
    name: Mapped[str] = mapped_column(Text)
    key_prefix: Mapped[str] = mapped_column(String(KEY_PREFIX_MAX_LENGTH))
    scopes: Mapped[list[str]] = mapped_column(ARRAY(Text))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AuthenticationFailure(Base):
    """An API request by a customer that failed authentication.

    ``api_key_id`` is the customer's key the request presented, or ``NULL`` if
    the request presented no key or one that matches no key.
    """

    __tablename__ = "authentication_failures"
    __table_args__ = (
        CheckConstraint(f"reason IN ({_REASONS})", name="reason"),
        ForeignKeyConstraint(["api_key_id", "customer_id"], [ApiKey.id, ApiKey.customer_id]),
        Index(None, "customer_id", "occurred_at"),
        {"schema": "api_management"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    customer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Customer.id))
    api_key_id: Mapped[uuid.UUID | None]
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    reason: Mapped[str] = mapped_column(String(32))
    endpoint: Mapped[str] = mapped_column(Text)


class IntegrationStatus(StrEnum):
    """Whether an integration is importing data from its external system."""

    ACTIVE = "active"
    PAUSED = "paused"
    # The external system no longer accepts the integration's authorization.
    DISCONNECTED = "disconnected"


class ImportStatus(StrEnum):
    """Where an import job is in its execution."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    # Finished, but some rows were rejected.
    PARTIALLY_SUCCEEDED = "partially_succeeded"
    FAILED = "failed"


# Import statuses that have a failure reason.
FAILED_IMPORT_STATUSES = (ImportStatus.FAILED, ImportStatus.PARTIALLY_SUCCEEDED)
# Import statuses of finished imports, which have a finish time.
FINISHED_IMPORT_STATUSES = (ImportStatus.SUCCEEDED, *FAILED_IMPORT_STATUSES)


class ImportFailureReason(StrEnum):
    """Why an import job failed or rejected rows."""

    INVALID_FILE = "invalid_file"
    SCHEMA_MISMATCH = "schema_mismatch"
    VALIDATION_ERRORS = "validation_errors"
    SOURCE_AUTHENTICATION_FAILED = "source_authentication_failed"
    SOURCE_UNAVAILABLE = "source_unavailable"
    TIMEOUT = "timeout"
    INTERNAL_ERROR = "internal_error"


def _values(values: tuple[StrEnum, ...] | type[StrEnum]) -> str:
    return ", ".join(f"'{value.value}'" for value in values)


class Integration(Base):
    """A connection that imports a customer's data from an external system.

    No connection settings, credentials, or tokens for the external system are
    stored here; ``name`` and ``provider`` must not contain any either. See the
    module's ingestion contract.
    """

    __tablename__ = "integrations"
    __table_args__ = (
        CheckConstraint(f"status IN ({_values(IntegrationStatus)})", name="status"),
        # Lets import jobs reference an integration of their own customer only.
        UniqueConstraint("id", "customer_id"),
        {"schema": "api_management"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    customer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Customer.id), index=True)
    name: Mapped[str] = mapped_column(Text)
    provider: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ImportJob(Base):
    """One import of a customer's data, from an integration or an uploaded file.

    ``integration_id`` is ``NULL`` for a file the customer uploaded. A failed or
    partially succeeded import has a ``failure_reason``, and every finished
    import has a ``finished_at``. ``error_summary`` is the customer-visible
    error message, which must never include credentials, tokens, connection
    strings, or imported row values; ``source`` names a file or object without
    a signed URL or credentials. See the module's ingestion contract.
    """

    __tablename__ = "import_jobs"
    __table_args__ = (
        CheckConstraint(f"status IN ({_values(ImportStatus)})", name="status"),
        CheckConstraint(
            f"failure_reason IN ({_values(ImportFailureReason)})", name="failure_reason"
        ),
        CheckConstraint(
            f"(failure_reason IS NOT NULL) = (status IN ({_values(FAILED_IMPORT_STATUSES)}))",
            name="failure_reason_status",
        ),
        CheckConstraint(
            f"(finished_at IS NOT NULL) = (status IN ({_values(FINISHED_IMPORT_STATUSES)}))",
            name="finished_at_status",
        ),
        ForeignKeyConstraint(
            ["integration_id", "customer_id"], [Integration.id, Integration.customer_id]
        ),
        Index(None, "customer_id", "created_at"),
        {"schema": "api_management"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    customer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey(Customer.id))
    integration_id: Mapped[uuid.UUID | None]
    source: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32))
    failure_reason: Mapped[str | None] = mapped_column(String(64))
    error_summary: Mapped[str | None] = mapped_column(Text)
    rows_total: Mapped[int | None]
    rows_imported: Mapped[int | None]
    rows_rejected: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
