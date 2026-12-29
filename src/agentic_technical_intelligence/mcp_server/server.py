"""MCP server exposing agent-facing tools.

The server runs as its own process, separate from the API and the worker.
Knowledge-access tools are added per domain; authorization and customer
isolation are enforced by the application and tool implementations, not by MCP.

Tools that return customer data must be registered with ``customer_data_tool``,
which authenticates and authorizes every call; see ``customer_tools``. Their
errors carry a ``ToolErrorCode``. An unknown customer is reported like an
inaccessible one, as ``access_denied``, and a record that is not the
customer's, whether it is missing or another customer's, as ``not_found``.
"""

import uuid
from importlib.metadata import version
from typing import Literal

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel
from sqlalchemy.orm import Session

from agentic_technical_intelligence.api_management import diagnostics, import_diagnostics
from agentic_technical_intelligence.api_management.diagnostics import ApiAuthenticationDiagnostics
from agentic_technical_intelligence.api_management.import_diagnostics import (
    ImportDiagnostics,
    ImportRecordNotFoundError,
)
from agentic_technical_intelligence.customers.accounts import CustomerAccount, get_customer_account
from agentic_technical_intelligence.incidents import service_incidents
from agentic_technical_intelligence.incidents.models import IncidentStatus, Service
from agentic_technical_intelligence.incidents.service_incidents import ServiceIncidents
from agentic_technical_intelligence.investigations.tool_access import ToolErrorCode
from agentic_technical_intelligence.mcp_server.customer_tools import (
    CUSTOMER_NOT_ACCESSIBLE,
    READ_ONLY,
    customer_data_tool,
    tool_error,
)

SERVER_NAME = "agentic-technical-intelligence"


class HealthStatus(BaseModel):
    """Result of the ``get_health`` tool."""

    status: Literal["ok"]


server = MCPServer(
    name=SERVER_NAME,
    version=version("agentic-technical-intelligence"),
    instructions="Tools for investigating technical support problems.",
)


@server.tool(annotations=READ_ONLY.model_copy(update={"title": "MCP server health"}))
def get_health() -> HealthStatus:
    """Report that the MCP server is running and can execute tool calls.

    This is a liveness check only. It returns no configuration, environment, or
    database details.

    Returns:
        The server status.
    """
    return HealthStatus(status="ok")


@customer_data_tool(server, title="Customer account")
def get_customer(session: Session, customer_id: uuid.UUID) -> CustomerAccount:
    """Return account information for the customer under investigation.

    Only the investigation's own customer can be retrieved, and only while the
    engineer who started the investigation is authorized to access it.

    Args:
        session: Provided by the server after authorization; not a tool argument.
        customer_id: The customer's verified internal ID.

    Returns:
        The customer's account information.

    Raises:
        ToolError: If the customer does not exist.
    """
    account = get_customer_account(session, customer_id)
    if account is None:
        raise tool_error(ToolErrorCode.ACCESS_DENIED, CUSTOMER_NOT_ACCESSIBLE)
    return account


@customer_data_tool(server, title="API authentication diagnostics")
def get_api_authentication_diagnostics(
    session: Session, customer_id: uuid.UUID
) -> ApiAuthenticationDiagnostics:
    """Return API authentication diagnostics for the customer under investigation.

    Use this to investigate API key and permission problems, such as API
    requests rejected as unauthorized or for missing permissions, or exports
    and integrations failing to access the API. Returns the customer's API keys
    with their status, scopes, expiry, revocation, and last use, a summary of
    the last seven days' authentication failures by reason, including revoked
    or expired keys and insufficient scope, and the most recent failures. API
    key values are never returned; keys are identified by ID, name, and
    non-secret prefix.

    Only the investigation's own customer can be retrieved, and only while the
    engineer who started the investigation is authorized to access it.

    Args:
        session: Provided by the server after authorization; not a tool argument.
        customer_id: The customer's verified internal ID.

    Returns:
        The customer's API authentication diagnostics.

    Raises:
        ToolError: If the customer does not exist.
    """
    result = diagnostics.get_api_authentication_diagnostics(session, customer_id)
    if result is None:
        raise tool_error(ToolErrorCode.ACCESS_DENIED, CUSTOMER_NOT_ACCESSIBLE)
    return result


@customer_data_tool(server, title="Import and integration diagnostics")
def get_import_diagnostics(
    session: Session,
    customer_id: uuid.UUID,
    integration_id: uuid.UUID | None = None,
    import_job_id: uuid.UUID | None = None,
) -> ImportDiagnostics:
    """Return import and integration diagnostics for the customer under investigation.

    Use this to investigate failed customer data imports and integrations.
    Returns the customer's integrations with their status and when their imports
    last succeeded and failed, the number of failed or partially succeeded
    imports in the last seven days, and the most recent of them with their
    status, failure reason, error summary, row counts, and times. Pass
    ``integration_id`` to limit the diagnostics to one integration, or
    ``import_job_id`` to get one import whatever its status or age. Integration
    connection settings and credentials are never returned.

    Only the investigation's own customer can be retrieved, and only while the
    engineer who started the investigation is authorized to access it.

    Args:
        session: Provided by the server after authorization; not a tool argument.
        customer_id: The customer's verified internal ID.
        integration_id: Limits the diagnostics to this integration of the customer.
        import_job_id: Returns only this import of the customer, which must be
            of ``integration_id`` if that is given.

    Returns:
        The customer's import and integration diagnostics.

    Raises:
        ToolError: If the customer, integration, or import job does not exist.
    """
    try:
        result = import_diagnostics.get_import_diagnostics(
            session, customer_id, integration_id, import_job_id
        )
    except ImportRecordNotFoundError as exc:
        raise tool_error(ToolErrorCode.NOT_FOUND, str(exc)) from None
    if result is None:
        raise tool_error(ToolErrorCode.ACCESS_DENIED, CUSTOMER_NOT_ACCESSIBLE)
    return result


@customer_data_tool(server, title="Service incidents")
def get_service_incidents(
    session: Session,
    customer_id: uuid.UUID,
    status: IncidentStatus | None = None,
    service: Service | None = None,
) -> ServiceIncidents:
    """Return the service incidents relevant to the customer under investigation.

    Use this to determine whether a reported problem is related to a known
    service incident. Returns incidents that affect all customers or this
    customer and are ongoing or were resolved in the last seven days, newest
    first, with their status, impact, affected services, summary, start and
    resolution times, and latest status updates. Pass ``status`` or ``service``
    to limit the incidents. Which other customers an incident affects is never
    returned.

    Only the investigation's own customer can be retrieved, and only while the
    engineer who started the investigation is authorized to access it.

    Args:
        session: Provided by the server after authorization; not a tool argument.
        customer_id: The customer's verified internal ID.
        status: Limits the incidents to those with this current status.
        service: Limits the incidents to those affecting this service.

    Returns:
        The service incidents relevant to the customer.

    Raises:
        ToolError: If the customer does not exist.
    """
    result = service_incidents.get_service_incidents(session, customer_id, status, service)
    if result is None:
        raise tool_error(ToolErrorCode.ACCESS_DENIED, CUSTOMER_NOT_ACCESSIBLE)
    return result
