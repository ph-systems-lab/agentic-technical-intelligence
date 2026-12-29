# ADR-007: Authentication, Authorization, and Human Approval

**Status:** Accepted  
**Date:** 2026-11-03

## Context

Support engineers investigate customer-specific technical information and may propose actions that change customer state.

The application must verify engineer identities, enforce customer access restrictions, protect sessions, and prevent agents from executing unauthorized actions.

## Decision

Use OpenID Connect (OIDC) for authentication and a Backend-for-Frontend (BFF) pattern for session management.

The backend handles authentication tokens, while the browser uses secure session cookies with appropriate CSRF protection, expiration, and invalidation.

Define two initial roles:

- **Admin:** Manages engineers and customer access assignments.
- **Support Engineer:** Investigates explicitly assigned customers.

Enforce authorization at the API, investigation worker, and MCP tool boundaries. Revalidate access when investigations resume or permissions change.

Require explicit human approval before any state-changing action. Approval applies to a specific proposed action and does not bypass authorization checks immediately before execution.

Maintain durable audit records for access decisions, approvals, and executed actions. Never expose secrets to the LLM.

## Alternatives considered

- **Custom authentication:** Adds security risk and maintenance responsibility.
- **Browser-managed access tokens:** Simpler for some frontend architectures but increases exposure of tokens to browser-side JavaScript.
- **Agent-managed permissions:** Cannot provide a reliable security boundary because LLM outputs are not authoritative.

## Consequences

**Benefits:**

- Delegates authentication to an established identity provider.
- Keeps authentication tokens out of browser JavaScript.
- Enforces customer isolation independently of agent reasoning.
- Prevents state-changing actions without human approval.
- Provides an auditable record of security-sensitive operations.

**Trade-offs:**

- Requires OIDC provider configuration and secure session management.
- Authorization checks must be consistently enforced across components.
- Human approval introduces additional workflow states and complexity.

## Addendum (2026-11-23): Demo Operator role

Demo Mode needs controls that ordinary engineers must not reach. Add a third role:

- **Demo Operator:** Runs Demo Mode demonstrations where Demo Mode is enabled.

The role grants no customer access; demonstrations that touch customer data remain subject to the Support Engineer role and explicit customer assignments.

Demo Mode is disabled unless `DEMO_MODE_ENABLED` is true, and it can be enabled only when `APP_ENVIRONMENT` is `development`. `APP_ENVIRONMENT` defaults to `production`, so the configuration fails closed: the API refuses to start with Demo Mode enabled in any other environment or with an unknown environment. The API checks the role on every Demo Mode request, so revocation takes effect immediately, and hiding Demo Mode in the frontend is not a security control.

A dedicated role was chosen over reusing Admin so that the permission to run demonstrations stays separate from managing engineers and customer access.
