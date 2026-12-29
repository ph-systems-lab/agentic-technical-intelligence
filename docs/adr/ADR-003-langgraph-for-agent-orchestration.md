# ADR-003: LangGraph Investigation Orchestration

**Status:** Accepted  
**Date:** 2026-11-07

## Context

Investigations require durable workflow execution, recovery after worker failures, and protection against stale workers modifying investigation state.

The existing PostgreSQL queue manages job ownership, leases, and retries. Investigation orchestration must integrate with these mechanisms while preserving reliable recovery and execution safety.

## Decision

Use LangGraph to orchestrate investigation workflows with PostgreSQL-backed checkpoint persistence.

- **Orchestration:** LangGraph manages investigation steps and workflow state.
- **Checkpoints:** Use the official `langgraph-checkpoint-postgres` package for durable state persistence and recovery.
- **Recovery:** Maintain one stable checkpoint thread per investigation, preserving native checkpoint and pending-write recovery.
- **Lease fencing:** Wrap the official checkpoint saver with ownership validation to prevent stale workers from persisting checkpoints.
- **Job management:** Keep job claiming, leases, heartbeats, and retries in the existing PostgreSQL queue.
- **Completion:** Persist final investigation results through the existing lease-fenced completion transaction.

Checkpoint failures do not guarantee immediate execution cancellation. MCP calls and external actions must independently validate authorization and current lease ownership.

## Alternatives considered

- **Custom PostgreSQL checkpoint saver:** Greater control, but unnecessary complexity and responsibility for maintaining checkpoint serialization and recovery semantics.
- **Separate checkpoint thread per execution attempt:** Isolates attempts, but requires manual checkpoint handoffs and additional recovery coordination.

## Consequences

**Benefits:**
- Durable investigation state and recovery after worker failures.
- Native LangGraph checkpoint and pending-write recovery.
- Protection against stale workers persisting investigation state.
- Reduced maintenance by using the official checkpoint implementation.
- Clear separation between workflow orchestration and job ownership.

**Trade-offs:**
- Requires integration between LangGraph checkpoint persistence and PostgreSQL lease management.
- Checkpoint fencing does not automatically stop already-running or subsequently scheduled tasks.
- Requires PostgreSQL 17 or later for bounded checkpoint transactions.
- Checkpoint retention and cleanup require a separate lifecycle policy.