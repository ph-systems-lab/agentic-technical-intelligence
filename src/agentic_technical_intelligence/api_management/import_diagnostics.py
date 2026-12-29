"""Import and integration diagnostics for investigating failed customer data imports.

Diagnostics describe a customer's integrations and its failed imports. They
contain no integration connection settings, credentials, or tokens, which are
not stored, and no imported row values.

An import's ``error_summary`` is free text written by whatever produced the
import record, so it is not trusted to be free of secrets: secret-shaped
substrings are redacted, and the text is shortened, before it leaves this
module. Redaction is best effort; see ``redaction``.
"""

import logging
import uuid
from datetime import datetime, timedelta

from pydantic import BaseModel
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api_management.models import (
    FAILED_IMPORT_STATUSES,
    ImportFailureReason,
    ImportJob,
    ImportStatus,
    Integration,
    IntegrationStatus,
)
from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.redaction import redact_secret_text

logger = logging.getLogger(__name__)

# Failed imports are listed from this period before the diagnostics are taken.
FAILURE_LOOKBACK = timedelta(days=7)
# The most recent failed imports in the period that are listed.
FAILED_IMPORT_LIMIT = 20
# The longest error summary returned, after redaction.
MAX_ERROR_SUMMARY_LENGTH = 1000
TRUNCATION_MARKER = " [truncated]"

INTEGRATION_NOT_FOUND = "The integration was not found for this customer."
IMPORT_JOB_NOT_FOUND = (
    "The import job was not found for this customer, or it is not of the requested integration."
)


class ImportRecordNotFoundError(Exception):
    """Raised when a requested integration or import job is not the customer's.

    The message is written by the application and safe to return to clients.
    It does not distinguish a record of another customer from a missing one.
    """


def _not_found(
    message: str,
    customer_id: uuid.UUID,
    integration_id: uuid.UUID | None,
    import_job_id: uuid.UUID | None,
) -> ImportRecordNotFoundError:
    logger.info(
        "Import diagnostics record not found: customer_id=%s integration_id=%s import_job_id=%s",
        customer_id,
        integration_id,
        import_job_id,
    )
    return ImportRecordNotFoundError(message)


class IntegrationDiagnostics(BaseModel):
    """One of the customer's integrations, with when its imports last finished.

    Attributes:
        integration_id: The integration's internal ID.
        name: The name the customer gave the integration.
        provider: The external system, such as ``salesforce`` or ``sftp``.
        status: Whether the integration is importing data.
        created_at: When the integration was created.
        last_succeeded_at: When its last successful import finished, or ``None``.
        last_failed_at: When its last failed or partially succeeded import
            finished, or ``None``.
    """

    integration_id: uuid.UUID
    name: str
    provider: str
    status: IntegrationStatus
    created_at: datetime
    last_succeeded_at: datetime | None
    last_failed_at: datetime | None


class ImportJobDiagnostics(BaseModel):
    """One import of the customer's data.

    Attributes:
        import_job_id: The import job's internal ID.
        integration_id: The integration that ran it, or ``None`` for an uploaded file.
        source: What was imported, such as a file or object name.
        status: Where the import is in its execution.
        failure_reason: Why it failed or rejected rows, or ``None``.
        error_summary: The customer-visible error message, with secret-shaped
            text redacted and at most ``MAX_ERROR_SUMMARY_LENGTH`` characters
            long, or ``None``.
        rows_total: The rows read, or ``None`` if unknown.
        rows_imported: The rows imported, or ``None`` if unknown.
        rows_rejected: The rows rejected, or ``None`` if unknown.
        created_at: When the import was queued.
        started_at: When it started running, or ``None``.
        finished_at: When it finished, or ``None`` if it has not.
    """

    import_job_id: uuid.UUID
    integration_id: uuid.UUID | None
    source: str
    status: ImportStatus
    failure_reason: ImportFailureReason | None
    error_summary: str | None
    rows_total: int | None
    rows_imported: int | None
    rows_rejected: int | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class ImportDiagnostics(BaseModel):
    """Import and integration diagnostics for one customer.

    Attributes:
        customer_id: The customer's verified internal ID.
        integration_id: The integration the diagnostics are limited to, or ``None``.
        import_job_id: The import job the diagnostics are limited to, or ``None``.
        generated_at: When the diagnostics were taken.
        failures_since: The start of the period failed imports are listed from,
            which ends at ``generated_at``; both bounds are inclusive.
        integrations: The customer's integrations, oldest first, or only the
            requested integration.
        failed_import_count: The failed or partially succeeded imports queued in
            the period, of the requested integration if one is given.
        import_jobs: With ``import_job_id``, only that import, whatever its
            status or age. Otherwise the most recent failed or partially
            succeeded imports queued in the period, newest first.
    """

    customer_id: uuid.UUID
    integration_id: uuid.UUID | None
    import_job_id: uuid.UUID | None
    generated_at: datetime
    failures_since: datetime
    integrations: list[IntegrationDiagnostics]
    failed_import_count: int
    import_jobs: list[ImportJobDiagnostics]


def _integrations(
    session: Session, customer_id: uuid.UUID, integration_id: uuid.UUID | None
) -> list[IntegrationDiagnostics]:
    finished_at = ImportJob.finished_at
    last_imports = (
        select(
            ImportJob.integration_id,
            func.max(finished_at)
            .filter(ImportJob.status == ImportStatus.SUCCEEDED)
            .label("last_succeeded_at"),
            func.max(finished_at)
            .filter(ImportJob.status.in_(FAILED_IMPORT_STATUSES))
            .label("last_failed_at"),
        )
        .where(ImportJob.customer_id == customer_id)
        .group_by(ImportJob.integration_id)
        .subquery()
    )
    statement = (
        select(Integration, last_imports.c.last_succeeded_at, last_imports.c.last_failed_at)
        .outerjoin(last_imports, last_imports.c.integration_id == Integration.id)
        .where(Integration.customer_id == customer_id)
        .order_by(Integration.created_at, Integration.id)
    )
    if integration_id is not None:
        statement = statement.where(Integration.id == integration_id)
    return [
        IntegrationDiagnostics(
            integration_id=integration.id,
            name=integration.name,
            provider=integration.provider,
            status=IntegrationStatus(integration.status),
            created_at=integration.created_at,
            last_succeeded_at=last_succeeded_at,
            last_failed_at=last_failed_at,
        )
        for integration, last_succeeded_at, last_failed_at in session.execute(statement)
    ]


def safe_error_summary(summary: str | None) -> str | None:
    """Return an import's error summary with secrets redacted, shortened to the limit.

    Args:
        summary: The stored error summary, untrusted free text.

    Returns:
        The summary with secret-shaped substrings redacted and, if longer
        than ``MAX_ERROR_SUMMARY_LENGTH``, cut with ``TRUNCATION_MARKER``; or
        ``None``.
    """
    if summary is None:
        return None
    # Redacted before it is shortened, so a cut cannot separate a secret from its label.
    redacted = redact_secret_text(summary)
    if len(redacted) <= MAX_ERROR_SUMMARY_LENGTH:
        return redacted
    return redacted[: MAX_ERROR_SUMMARY_LENGTH - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER


def _import_job_diagnostics(job: ImportJob) -> ImportJobDiagnostics:
    return ImportJobDiagnostics(
        import_job_id=job.id,
        integration_id=job.integration_id,
        source=job.source,
        status=ImportStatus(job.status),
        failure_reason=None
        if job.failure_reason is None
        else ImportFailureReason(job.failure_reason),
        error_summary=safe_error_summary(job.error_summary),
        rows_total=job.rows_total,
        rows_imported=job.rows_imported,
        rows_rejected=job.rows_rejected,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


def _failed_in_period(
    customer_id: uuid.UUID, integration_id: uuid.UUID | None, since: datetime, now: datetime
) -> list[ColumnElement[bool]]:
    """Match failed imports queued from ``since`` to ``now``, excluding future-dated ones."""
    conditions = [
        ImportJob.customer_id == customer_id,
        ImportJob.status.in_(FAILED_IMPORT_STATUSES),
        ImportJob.created_at.between(since, now),
    ]
    if integration_id is not None:
        conditions.append(ImportJob.integration_id == integration_id)
    return conditions


def _requested_import_job(
    session: Session,
    customer_id: uuid.UUID,
    integration_id: uuid.UUID | None,
    import_job_id: uuid.UUID,
) -> ImportJobDiagnostics:
    job = session.get(ImportJob, import_job_id)
    if (
        job is None
        or job.customer_id != customer_id
        or (integration_id is not None and job.integration_id != integration_id)
    ):
        raise _not_found(IMPORT_JOB_NOT_FOUND, customer_id, integration_id, import_job_id)
    return _import_job_diagnostics(job)


def _failed_import_jobs(
    session: Session, conditions: list[ColumnElement[bool]]
) -> list[ImportJobDiagnostics]:
    jobs = session.scalars(
        select(ImportJob)
        .where(*conditions)
        .order_by(ImportJob.created_at.desc(), ImportJob.id.desc())
        .limit(FAILED_IMPORT_LIMIT)
    )
    return [_import_job_diagnostics(job) for job in jobs]


def get_import_diagnostics(
    session: Session,
    customer_id: uuid.UUID,
    integration_id: uuid.UUID | None = None,
    import_job_id: uuid.UUID | None = None,
) -> ImportDiagnostics | None:
    """Return a customer's import and integration diagnostics.

    Finding a customer does not authorize access to it; callers check access
    first. A customer without integrations or failed imports has empty lists.

    Args:
        session: The database session.
        customer_id: The customer's verified internal ID.
        integration_id: Limits the diagnostics to this integration of the customer.
        import_job_id: Limits the listed imports to this import of the customer,
            which must belong to ``integration_id`` if that is given.

    Returns:
        The diagnostics, or ``None`` if no customer has this ID.

    Raises:
        ImportRecordNotFoundError: If the customer has no such integration or
            import job.
    """
    if session.get(Customer, customer_id) is None:
        return None
    integrations = _integrations(session, customer_id, integration_id)
    if integration_id is not None and not integrations:
        raise _not_found(INTEGRATION_NOT_FOUND, customer_id, integration_id, import_job_id)
    # The database clock decides the period, as it does for job leases.
    now = session.execute(select(func.now())).scalar_one()
    since = now - FAILURE_LOOKBACK
    conditions = _failed_in_period(customer_id, integration_id, since, now)
    failed_import_count = session.execute(
        select(func.count()).select_from(ImportJob).where(*conditions)
    ).scalar_one()
    if import_job_id is not None:
        import_jobs = [_requested_import_job(session, customer_id, integration_id, import_job_id)]
    else:
        import_jobs = _failed_import_jobs(session, conditions)
    diagnostics = ImportDiagnostics(
        customer_id=customer_id,
        integration_id=integration_id,
        import_job_id=import_job_id,
        generated_at=now,
        failures_since=since,
        integrations=integrations,
        failed_import_count=failed_import_count,
        import_jobs=import_jobs,
    )
    logger.info(
        "Import diagnostics retrieved: customer_id=%s integration_id=%s import_job_id=%s "
        "integrations=%d failed_imports=%d",
        customer_id,
        integration_id,
        import_job_id,
        len(integrations),
        failed_import_count,
    )
    return diagnostics
