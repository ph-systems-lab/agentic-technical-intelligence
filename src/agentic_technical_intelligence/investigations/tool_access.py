"""Authorization of agent tool calls made for a running investigation.

The worker executing an investigation authenticates its tool calls with the
lease token of the job it holds. The token identifies the investigation, and
through it the engineer who started it and the investigation's verified
customer. It stops working as soon as the job is no longer running under that
lease, for example when it completes, fails, or is reclaimed.

Authorization depends only on the token and the database, never on identities
supplied by the LLM. Customer identifiers in tool arguments are checked against
the investigation's customer, and the initiating engineer's access to that
customer is rechecked on every call.
"""

import logging
import re
import uuid
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agentic_technical_intelligence.identity.authorization import (
    CustomerAccessDeniedError,
    require_customer_access,
)
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)

logger = logging.getLogger(__name__)

# Messages a tool call is rejected with. Clients recognize rejections by them.
NOT_AUTHENTICATED = (
    "Not authenticated: the call must carry the credential of a running investigation."
)
CUSTOMER_NOT_ACCESSIBLE = "Customer not found or not accessible in this investigation."
TEMPORARILY_UNAVAILABLE = "The tool's data source is temporarily unavailable."


class ToolErrorCode(StrEnum):
    """Why a tool call failed, as reported to the agent.

    Messages that come with a code are written by the application and safe to
    show the model; they never contain exception details or credentials.
    """

    # The requested record does not exist or belongs to another customer; both
    # are reported identically.
    NOT_FOUND = "not_found"
    INVALID_INPUT = "invalid_input"
    TEMPORARILY_UNAVAILABLE = "temporarily_unavailable"
    # The call is not authenticated or may not access the customer.
    ACCESS_DENIED = "access_denied"


_CODES = "|".join(code.value for code in ToolErrorCode)
# The MCP SDK prefixes a tool error's text with the tool's name.
_CODED_ERROR = re.compile(rf"(?:Error executing tool [\w.-]+: )?({_CODES}): (.*)", re.DOTALL)


def tool_error_text(code: ToolErrorCode, message: str) -> str:
    """Return the text of a tool error, which clients parse with ``parse_tool_error``.

    Args:
        code: Why the call failed.
        message: A safe, application-written explanation.

    Returns:
        The error text, such as ``not_found: The import job was not found ...``.
    """
    return f"{code}: {message}"


def parse_tool_error(text: str) -> tuple[ToolErrorCode, str] | None:
    """Return the code and message of a tool error made by ``tool_error_text``.

    The text may start with the ``Error executing tool <name>: `` prefix the MCP
    SDK adds; a code anywhere else is not recognized.

    Args:
        text: The tool error's text.

    Returns:
        The code and message, or ``None`` if the text carries no code.
    """
    match = _CODED_ERROR.fullmatch(text.strip())
    if match is None:
        return None
    return ToolErrorCode(match.group(1)), match.group(2).strip()


class ToolAuthenticationError(Exception):
    """Raised when a tool call does not carry the credential of a running investigation."""


@dataclass(frozen=True)
class ToolCaller:
    """The running investigation a tool call is made for.

    Attributes:
        investigation_id: The investigation being executed.
        engineer_id: The engineer who started the investigation.
        customer_id: The investigation's verified customer.
    """

    investigation_id: uuid.UUID
    engineer_id: uuid.UUID
    customer_id: uuid.UUID


def authenticate_tool_call(session: Session, lease_token: uuid.UUID) -> ToolCaller:
    """Identify the running investigation that holds a job lease token.

    Args:
        session: The database session.
        lease_token: The lease token presented by the caller.

    Returns:
        The investigation the tool call is made for.

    Raises:
        ToolAuthenticationError: If no job is running under the token with an
            unexpired lease, or its investigation has no initiating engineer or
            verified customer.
    """
    row = session.execute(
        select(Investigation.id, Investigation.created_by_engineer_id, Investigation.customer_id)
        .join(Job, Job.investigation_id == Investigation.id)
        .where(
            Job.lease_token == lease_token,
            Job.status == JobStatus.RUNNING,
            Job.lease_expires_at > func.now(),
            Investigation.status == InvestigationStatus.RUNNING,
        )
    ).one_or_none()
    if row is None:
        logger.warning("Tool call rejected: reason=no running job holds the credential")
        raise ToolAuthenticationError
    if row.created_by_engineer_id is None or row.customer_id is None:
        logger.warning(
            "Tool call rejected: reason=investigation lacks authorization context"
            " investigation_id=%s",
            row.id,
        )
        raise ToolAuthenticationError
    return ToolCaller(
        investigation_id=row.id, engineer_id=row.created_by_engineer_id, customer_id=row.customer_id
    )


def require_investigation_customer(
    session: Session, caller: ToolCaller, customer_id: uuid.UUID
) -> None:
    """Ensure a tool call may access a customer's data.

    The customer must be the investigation's own customer, and the engineer who
    started the investigation must currently be authorized to access it.

    Args:
        session: The database session.
        caller: The investigation the tool call is made for.
        customer_id: The customer the tool call asks about.

    Raises:
        CustomerAccessDeniedError: If the call may not access the customer.
    """
    if customer_id != caller.customer_id:
        logger.warning(
            "Tool call denied: reason=customer outside investigation investigation_id=%s"
            " engineer_id=%s customer_id=%s",
            caller.investigation_id,
            caller.engineer_id,
            customer_id,
        )
        raise CustomerAccessDeniedError
    require_customer_access(session, caller.engineer_id, customer_id)
