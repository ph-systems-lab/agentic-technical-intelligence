# ADR-005: PostgreSQL Schema Organization

**Status:** Accepted  
**Date:** 2026-11-03

## Context

The application stores information across several logical domains, including customers, API management, documentation, incidents, investigations, identity, and audit records.

Keeping everything in one database schema could make domain boundaries less clear as the application grows.

## Decision

Use one PostgreSQL database with separate schemas for logical domains:

- `customers`
- `api_management`
- `documentation`
- `incidents`
- `investigations`
- `identity`
- `audit`

Each schema groups related tables and provides a clear organizational boundary.

## Alternatives considered

- **Single schema:** Simpler initially, but provides less separation between logical domains.
- **Separate databases:** Stronger physical separation, but adds operational complexity that is not justified for the initial application.

## Consequences

**Benefits:**
- Clear organization of data by domain.
- Easier navigation and maintenance.
- Logical separation without operating multiple databases.
- Potential for more granular database permissions.

**Trade-offs:**
- Cross-schema relationships and queries require deliberate design.
- Schema ownership and migration management need to be maintained.
- Separate schemas do not provide complete isolation or independent availability.

## Addendum (2026-11-25): `demo` schema

Demo Mode's worker recovery demonstration stores demo operators' requests to interrupt a worker, and whether the worker acted on them. These records exist only for local demos and belong to no business domain, so they get their own schema:

- `demo`

It currently holds `demo.worker_interruptions`, with foreign keys to `investigations` and `identity`. Keeping demo records apart from `investigations` leaves the investigation domain free of demo-only state, and the schema stays empty wherever Demo Mode is disabled.