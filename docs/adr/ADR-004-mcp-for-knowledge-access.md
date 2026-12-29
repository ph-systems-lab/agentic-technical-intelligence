# ADR-004: MCP for Knowledge Access

**Status:** Accepted
**Date:** 2026-11-03

## Context

The investigation agent needs access to several knowledge domains, including customer accounts, API and integration data, technical documentation, and incidents.

Direct database access from the agent would couple its behavior to the underlying data structures and make it harder to enforce consistent access controls.

## Decision

Use the Model Context Protocol (MCP) as the interface between the investigation agent and knowledge sources.

Run a separate MCP server with purpose-specific tools for each knowledge domain.

The MCP server provides controlled access to information. Authentication, authorization, customer-level restrictions, and data access enforcement remain the responsibility of the application and tool implementations.

The agent receives focused results and requests additional details when needed. Arbitrary SQL access is not permitted.

## Transport Security

MCP tool calls carry credentials and require a trusted transport.

- **Local development:** Plain HTTP is permitted over loopback or explicitly trusted private networks, avoiding unnecessary TLS certificate management.
- **Safeguards:** HTTP connections are restricted to approved hosts and loopback/private addresses, with DNS rebinding protections and proxy bypass.
- **Cloud deployment:** MCP communication will use HTTPS. Cloud-specific networking and IAM configuration will be determined during deployment.

This approach prioritizes simple local development while maintaining explicit network trust boundaries.

## Alternatives considered

- **Direct database access:** Simpler initially, but couples the agent to database structures and makes access control harder to centralize.
- **Application-specific tool interface:** Could provide similar control, but would not offer the standardized MCP interface we want to demonstrate.

## Consequences

**Benefits:**

- Standardized interface between agents and knowledge sources.
- Clear separation between agent reasoning and data access.
- Centralized enforcement of access restrictions.
- MCP tools can be reused by other compatible clients.

**Trade-offs:**

- Introduces another process and protocol to operate.
- Tool interfaces need to be designed and maintained.
- MCP does not provide authorization automatically; security must be enforced separately.
