# Agent Development Instructions

## Project context

This repository implements an Agentic Technical Intelligence Platform, initially focused on AI-powered technical support investigations.

Start from the task or issue description and this file. Then read only the documentation relevant to the task:

- Requirements and acceptance criteria: the affected sections of `docs/requirements/SOFTWARE_REQUIREMENTS_SPECIFICATION.md`.
- Design, data, execution, or security changes: the relevant sections of `ARCHITECTURE.md` and the related ADRs in `docs/adr/`.
- UI work: `docs/ui/STYLE_GUIDE.md` and its wireframes.
- Setup, configuration, seed data, API usage, or Demo Mode: `docs/local-development.md`.
- Tracing, metrics, or debugging: `docs/phoenix.md`, `docs/grafana.md`, or `docs/debugging.md`.
- Synthetic data and evaluation: `data/synthetic/README.md` and `docs/validation/`.
- Product scope questions: `PROJECT_BRIEF.md`. Current status and direction: `README.md`. Neither is required reading for routine implementation tasks.

Do not introduce architectural changes without explicit approval.

## Development workflow

- Make small, focused changes suitable for independently reviewable pull requests.
- Implement only the requested scope. Avoid speculative features and unnecessary abstractions.
- Prefer simple, readable code over clever or overly generic solutions.
- Keep functions focused, with shallow nesting and manageable complexity.
- Add meaningful structured logging for important operations, state transitions, and failures. Include enough context to trace execution without exposing secrets or sensitive customer data. Avoid noisy per-step logging.
- Add or update tests for behavior changes and bug fixes.
- Run relevant checks before declaring work complete.
- Do not commit or merge changes unless explicitly requested.
- Preserve existing user changes and unrelated working-tree modifications.
- Do not create, apply, pop, or drop Git stashes without explicit user approval.
- Do not execute destructive Git operations without explicit user approval.
- Verify that each dependent Git operation succeeds before executing the next. Stop and report unexpected failures or conflicts.
- Summarize changes, test results, and any remaining risks.
- Before completing an issue, check whether changes affect existing GitHub issues, dependencies, or architecture documentation. Report any required updates without making them unless explicitly approved.
- Do not weaken assertions, disable tests, or introduce skips merely to make checks pass. Regression tests should meaningfully detect the defect they are intended to prevent. If an existing test appears incorrect, outdated, or unnecessarily restrictive, report the concern and proposed change for user approval. Do not introduce unnecessary implementation complexity solely to satisfy such a test.
- Use descriptive Conventional Commit messages. Include a concise body summarizing significant changes and relevant rationale for substantial commits. Reference the associated issue when applicable.

### Staged implementation

Use staged implementation for medium-sized or complex issues. Small, straightforward issues can follow the standard workflow.

- Break the work into a small number of logical stages. Keep all stages within the same GitHub issue, feature branch, and pull request.
- Define the scope and completion criteria for each stage. Implement and test one stage at a time.
- After each stage, report changes, verification results, decisions, and outstanding concerns. Wait for approval before proceeding.
- Commit each approved and verified stage when explicitly authorized, before proceeding to the next stage.
- After all stages are complete, perform final integration testing and an independent code review.

## Documentation

- Update the README or the owning operational guide (for example, `docs/local-development.md`) when setup or usage changes.
- For other documentation, report necessary updates rather than editing them unless explicitly requested.
- Keep documentation focused on the current system. Update and consolidate existing content rather than appending implementation history.
- Remove obsolete or contradictory information when updating documentation.
- Avoid unnecessary ticket references in documentation and code comments. Preserve historical context in Git history, issues and pull requests.

## Python standards

- Use uv for Python dependency management and environment execution. Maintain pyproject.toml and commit uv.lock. Do not use pip or Poetry for project dependency management.
- Use type annotations for function signatures.
- Use Google-style docstrings for public APIs and nontrivial functions.
- Document arguments, return values, and raised exceptions where relevant.
- Avoid redundant docstrings for trivial private helpers.
- Follow Ruff formatting and linting rules.
- Use Pyrefly for static type checking and pytest for testing.
- Prefer parallel test execution (`uv run pytest -n auto`) where supported.
- Test correctness, isolation, and reliability take precedence over execution speed.
- Run tests sequentially when necessary and document the reason.
- Do not modify production behavior, weaken assertions, skip tests, or introduce unnecessary complexity solely to enable parallel test execution.
- Investigate and report parallel execution failures rather than silently disabling or restructuring affected tests.
- Prefer explicit error handling and clear naming.
- Avoid excessive nesting, long functions, and unnecessary dependencies.
- Use American English spelling in code, comments, and documentation.

## Architecture constraints

- Maintain a modular monolith with separate API and worker processes.
- Organize code by business capability. Keep API, worker, and MCP server entry points thin, with shared business logic in capability modules. Maintain clear module boundaries and introduce new modules only when needed.
- Use PostgreSQL for durable application state and job coordination.
- Preserve logical domain boundaries through PostgreSQL schemas.
- Use LangGraph for investigation orchestration and checkpointing.
- Access knowledge sources through purpose-specific MCP tools.
- Keep inference provider-independent, with local inference as a first-class capability.
- Do not introduce a separate message broker, vector database, or full RAG pipeline without approval.

## Security and reliability

- Enforce authentication, authorization, and customer isolation in application code, never through LLM instructions alone.
- Require explicit human approval before customer-facing state-changing actions.
- Revalidate authorization before executing approved actions.
- Never expose credentials, secrets, or unnecessary customer data to the LLM.
- Preserve evidence, investigation history, and execution state durably.
- Handle retries, cancellation, and recovery safely.
- Do not bypass security checks or tests to make an implementation pass.

## Review expectations

When reviewing code, prioritize:

1. Correctness and adherence to requirements.
2. Security, authorization, and customer isolation.
3. Reliability, recovery, and data integrity.
4. Test coverage and meaningful assertions.
5. Readability, function complexity, and maintainability.
6. Unnecessary dependencies, abstractions, or scope expansion.

Report actionable findings with file locations and severity. Avoid speculative or purely stylistic findings already handled by automated tools.
