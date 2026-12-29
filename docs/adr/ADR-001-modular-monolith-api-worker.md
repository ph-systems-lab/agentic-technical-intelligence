# ADR-001: Modular Monolith with Separate API and Worker

**Status:** Accepted  
**Date:** 2026-11-02

## Context

The application needs to handle user requests and long-running AI investigations. These workloads have different execution characteristics and resource requirements.

The architecture should remain simple to develop and deploy while allowing the API and investigation execution to operate independently.

## Decision

Use a modular monolith with a single codebase and clearly separated application responsibilities.

Run the API and investigation worker as separate processes:

- **API:** Handles authentication, authorization, customer access, and investigation requests.
- **Worker:** Claims and executes investigations, interacts with the agent, and persists progress and results.

Both processes share the same PostgreSQL database.

Docker Compose manages the local application components.

## Alternatives considered

- **Single application process:** Simpler initially, but long-running investigations could affect API responsiveness and resource usage.
- **Microservices:** Greater deployment and operational complexity without sufficient benefit at the current project scale.

## Consequences

**Benefits:**
- Clear separation between request handling and investigation execution.
- Independent process lifecycle and resource management.
- Simpler deployment than a microservices architecture.
- Room to evolve individual components as requirements grow.

**Trade-offs:**
- Requires coordination between API and worker.
- Requires reliable job claiming, leases, recovery, and execution checkpoints.
- Both processes share the same codebase and database.
