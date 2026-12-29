"""Display summaries of stored evidence for engineers.

Observed tool results are stored with a generic summary such as
``Result of tool get_customer.``, which tells an engineer nothing the source
does not. This module describes what such a result shows, from the stored,
already redacted tool result, so a cited piece of evidence can be understood
without reading the raw payload.

Descriptions state counts, statuses, and identifiers taken from the result;
they draw no conclusions. Free text from the result, such as incident titles
or import error messages, is left out, and every description passes through
``redact_secret_text`` again as defense in depth. A result that does not match
its tool's known shape keeps its stored summary. Stored evidence and the model
context are never changed.
"""

from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import suppress
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ValidationError

from agentic_technical_intelligence.api_management.diagnostics import ApiAuthenticationDiagnostics
from agentic_technical_intelligence.api_management.import_diagnostics import ImportDiagnostics
from agentic_technical_intelligence.customers.accounts import CustomerAccount
from agentic_technical_intelligence.incidents.service_incidents import ServiceIncidents
from agentic_technical_intelligence.redaction import redact_secret_text

# Incidents named individually in a summary; the rest are counted.
MAX_LISTED_INCIDENTS = 3


def _date(value: datetime) -> str:
    return value.date().isoformat()


def _counts(values: Iterable[str]) -> str:
    """Return counts like ``2 active, 1 revoked``, most common first."""
    return ", ".join(f"{count} {value}" for value, count in Counter(values).most_common())


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _describe_customer(result: CustomerAccount) -> str:
    return (
        f"Customer account {result.reference} ({result.name}), "
        f"customer since {_date(result.customer_since)}."
    )


def _describe_api_authentication(result: ApiAuthenticationDiagnostics) -> str:
    keys = _plural(len(result.api_keys), "API key")
    if result.api_keys:
        keys += f" ({_counts(key.status.value for key in result.api_keys)})"
    since = _date(result.failures_since)
    failures = sum(item.count for item in result.failure_summary)
    if not failures:
        return f"{keys}; no authentication failures since {since}."
    reasons = ", ".join(
        f"{item.reason.value} ({item.count})"
        for item in sorted(result.failure_summary, key=lambda item: -item.count)
    )
    return f"{keys}; {_plural(failures, 'authentication failure')} since {since}: {reasons}."


def _describe_requested_import(result: ImportDiagnostics) -> str:
    """Describe the import the tool was asked about, from that import alone."""
    if not result.import_jobs:
        return f"requested import {result.import_job_id} not listed"
    job = result.import_jobs[0]
    reason = f", failure reason {job.failure_reason.value}" if job.failure_reason else ""
    return f"requested import {job.import_job_id}: {job.status.value}{reason}"


def _describe_failed_imports(result: ImportDiagnostics) -> str:
    """Describe the aggregate failures of the period, labeling reasons of a truncated list."""
    scope = " of the requested integration" if result.integration_id else ""
    since = _date(result.failures_since)
    if not result.failed_import_count:
        return f"no failed imports{scope} since {since}"
    failed = f"{_plural(result.failed_import_count, 'failed import')}{scope} since {since}"
    # With a requested import, the listed import is not a sample of the failures.
    if result.import_job_id is not None:
        return failed
    reasons = _counts(job.failure_reason.value for job in result.import_jobs if job.failure_reason)
    if not reasons:
        return failed
    if len(result.import_jobs) < result.failed_import_count:
        return f"{failed}; reasons of the {len(result.import_jobs)} most recent: {reasons}"
    return f"{failed} ({reasons})"


def _describe_imports(result: ImportDiagnostics) -> str:
    integrations = _plural(len(result.integrations), "integration")
    if result.integrations:
        integrations += f" ({_counts(item.status.value for item in result.integrations)})"
    parts = [integrations]
    if result.import_job_id is not None:
        parts.append(_describe_requested_import(result))
    parts.append(_describe_failed_imports(result))
    return "; ".join(parts) + "."


def _incident_filters(result: ServiceIncidents) -> str:
    filters = []
    if result.status is not None:
        filters.append(f"status {result.status.value}")
    if result.service is not None:
        filters.append(f"service {result.service.value}")
    return f" matching {' and '.join(filters)}" if filters else ""


def _describe_incidents(result: ServiceIncidents) -> str:
    since = _date(result.resolved_since)
    # The filters are kept, so a filtered result does not read as all incidents.
    scope = f"{_incident_filters(result)} ongoing or resolved since {since}"
    if not result.incidents:
        return f"No service incidents{scope}."
    listed = [
        f"{item.reference} ({item.impact.value}, {item.status.value})"
        for item in result.incidents[:MAX_LISTED_INCIDENTS]
    ]
    more = result.incident_count - len(listed)
    if more > 0:
        listed.append(f"{more} more")
    incidents = _plural(result.incident_count, "service incident")
    return f"{incidents}{scope}: {', '.join(listed)}."


def _describer[T: BaseModel](
    model: type[T], describe: Callable[[T], str]
) -> Callable[[dict[str, Any]], str]:
    return lambda data: describe(model.model_validate(data))


# Describers of observed results, by evidence source.
_DESCRIBERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "mcp:get_customer": _describer(CustomerAccount, _describe_customer),
    "mcp:get_api_authentication_diagnostics": _describer(
        ApiAuthenticationDiagnostics, _describe_api_authentication
    ),
    "mcp:get_import_diagnostics": _describer(ImportDiagnostics, _describe_imports),
    "mcp:get_service_incidents": _describer(ServiceIncidents, _describe_incidents),
}


def display_summary(
    source: str, outcome: str | None, summary: str, data: dict[str, Any] | None
) -> str:
    """Return a concise, redacted description of a piece of evidence for engineers.

    Args:
        source: The evidence's source, such as ``mcp:get_customer``.
        outcome: ``observed``, ``unavailable``, or ``None`` for non-tool evidence.
        summary: The stored summary.
        data: The stored, redacted tool result of an observed tool call.

    Returns:
        A description of the observed result for known tools whose result has
        the expected shape; otherwise the stored summary. Either is redacted.
    """
    describe = _DESCRIBERS.get(source)
    if outcome == "observed" and describe is not None and data is not None:
        # A result of an unexpected shape keeps its stored summary.
        with suppress(ValidationError):
            summary = describe(data)
    return redact_secret_text(summary)
