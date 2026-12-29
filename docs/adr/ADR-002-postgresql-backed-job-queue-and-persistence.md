# ADR-002: PostgreSQL-Backed Job Queue and Persistence

**Status:** Accepted  
**Date:** 2026-11-02

## Context

The application needs to queue investigations, coordinate worker execution, and persist investigation state, findings, evidence, and execution checkpoints.

A separate message broker would introduce additional infrastructure and operational complexity.

## Decision

Use PostgreSQL as the central persistence layer and initial job queue.

The API creates investigation records and queues work in PostgreSQL. Workers claim available jobs using safe database coordination, including leases and heartbeats.

Investigation state, findings, evidence, activity history, and LangGraph checkpoints are also persisted in PostgreSQL.

Use separate database schemas to maintain logical boundaries between application domains.

## Alternatives considered

- **Dedicated message broker:** Provides specialized messaging capabilities but adds infrastructure and operational overhead that is not currently justified.
- **In-memory queue:** Simpler to implement but does not provide durable job storage or reliable recovery after process restarts.

## Consequences

**Benefits:**
- One central persistence system.
- Durable job queue and investigation state.
- Fewer infrastructure components.
- Transactional consistency between job creation and investigation records.

**Trade-offs:**
- Workers must coordinate safely when claiming jobs.
- Queue polling introduces database load.
- PostgreSQL handles both application persistence and job management, so queue performance must be monitored.
