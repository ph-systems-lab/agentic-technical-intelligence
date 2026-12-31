# Architecture — Agentic Technical Intelligence Platform

**Version:** 0.1  
**Status:** Approved  
**Last updated:** 2026-12-31

**Scope:** Initial AI-powered Technical Support Investigation application

This document describes the approved target architecture. Sections note where capabilities are not implemented yet. `README.md` summarizes current status and direction. Operating instructions are in `docs/local-development.md` and the other operational guides.

## High-level architecture diagram

```mermaid
flowchart TB
    Engineer["Support Engineer"]
    UI["React Frontend"]
    API["API / BFF"]
    DB[("PostgreSQL")]
    Worker["Investigation Worker"]
    Graph["LangGraph Agent"]
    MCP["MCP Server"]
    Knowledge["Knowledge Domains"]
    Inference["Inference Server: vLLM / CPU / Hosted"]

    OTEL["OpenTelemetry Instrumentation"]
    Phoenix["Arize Phoenix"]
    Prometheus["Prometheus"]
    Grafana["Grafana"]

    Engineer --> UI
    UI <-->|REST / SSE| API
    API --> DB
    DB <-->|Jobs, state, checkpoints| Worker
    Worker --> Graph
    Graph <-->|Tool calls| MCP
    MCP --> Knowledge
    Graph <-->|Inference requests| Inference

    API -.-> OTEL
    Worker -.-> OTEL
    Graph -.-> OTEL
    MCP -.-> OTEL
    Inference -.-> OTEL
    OTEL -->|Traces| Phoenix

    API -.->|Metrics| Prometheus
    Worker -.->|Metrics| Prometheus
    Inference -.->|Metrics| Prometheus
    Prometheus --> Grafana
```

The diagram shows the main application components and their relationships. The API creates investigations and persists them in PostgreSQL. The worker retrieves queued jobs, executes their investigations through LangGraph, and persists progress, findings, and evidence. The API reads persisted progress events and streams updates to the frontend through SSE.

OpenTelemetry instrumentation collects traces from the application components and exports them to Arize Phoenix. Prometheus collects operational metrics, which Grafana visualizes.

*Current tracing instrumentation:* the diagram shows the target architecture. Today, only the worker and the MCP server export traces. The worker traces LangGraph execution and its inference calls, recorded as client-side LLM spans. The MCP server's tool spans join the worker's trace through propagated trace context. The API emits no tracing spans of its own, and the vLLM inference server does not export traces to Phoenix. See the observability status in section 7.

## 1. System architecture

The application uses a modular monolith: one codebase with clearly separated application responsibilities.

The API and background worker run as separate processes. The API handles requests, authentication, authorization, and investigation creation. The worker claims jobs and executes their investigations.

PostgreSQL is the central persistence layer. It also provides the initial job queue, avoiding a separate message broker.

The worker claims jobs using safe database coordination, with leases, heartbeats, and recovery of stale jobs. Initial implementation defaults are 30-second leases with heartbeats every 10 seconds; these timings can be tuned, but leases must be from 1 second, below which the derived database timeouts lose their safety margin, to about 74.6 days, above which they exceed PostgreSQL's 32-bit millisecond timeout range. Jobs with expired leases are eligible for recovery under a new lease token, which prevents stale workers from renewing or completing them. Execution is at least once, so handlers must be safe to repeat. Execution checkpoints allow investigations to resume after failures.

Locally, Docker Compose runs the infrastructure, and the application processes run on the host (see [Local deployment](#local-deployment)).

## 2. Investigation execution and communication

An investigation follows this lifecycle:

1. The API authenticates the engineer, checks customer access, and creates an investigation with status `pending`.
2. A job with status `queued` enters the PostgreSQL-backed queue for the investigation.
3. A worker claims the job, atomically transitions both the job and investigation to `running` in the same database transaction, and executes the investigation.
4. The agent retrieves information through MCP tools and updates structured investigation state.
5. Findings and evidence are persisted as the investigation progresses.
6. The investigation completes, requests additional information, fails, or is escalated.

*Status:* investigations currently complete or fail. A completed investigation's diagnosis can recommend escalation, with a reason; requesting additional information and an actual escalation workflow are planned.

The application controls active investigation capacity. Excess jobs remain queued while their investigations remain pending. Initial scheduling is FIFO, without priorities.

The frontend uses REST for requests and interactions and Server-Sent Events (SSE) for live progress updates. REST provides a customer directory and investigation listing limited to the customers the engineer may currently access, investigation creation and retrieval, and engineers' accuracy ratings of completed investigations.

Engineers rate a completed investigation's report as correct, partially correct, or incorrect through `GET` and `PUT /investigations/{id}/feedback`, which read and replace only the requesting engineer's own rating. Like retrieval, both recheck customer access on every request and report inaccessible investigations as not found; both refuse investigations that are not completed. Ratings carry no free text. PostgreSQL is the authoritative store of ratings: a rating is committed before anything else happens, and saving one is an upsert on the investigation and engineer, so concurrent saves never create duplicates. After the commit, the API publishes the rating to Phoenix on a best-effort basis (see [Observability](#observability)); publication never changes the outcome of the save, delays the response by at most a short, fixed deadline, and is not shown to engineers.

Progress streams are derived from persisted state: stored evidence, stored activity (see [Investigation records](#investigation-records)), and the investigation's status. The API polls PostgreSQL about once per second per open stream and sends an `evidence` event for each stored evidence row, an `activity` event (ID, kind, and storage time; never content) for each stored activity row, a `status` event when the stream opens and whenever the investigation's status, update time, or `customer_access_verified_at` changes, each independently of the others, and an `end` event after all evidence and activity of a `completed` or `failed` investigation, then closes the stream. `status` and `end` events, like investigation retrieval, carry `customer_access_verified_at` (see [Worker execution and recovery](#worker-execution-and-recovery)). Evidence events carry the evidence ID as the SSE event ID and are ordered by the start time of the storing transaction, then by ID; because only the job's current lease holder stores evidence, one checkpoint transaction at a time, evidence becomes visible in that order. A client reconnecting with `Last-Event-ID` receives only later evidence; an unknown ID, including an activity ID, replays all evidence. Activity is replayed independently: every stream sends all of the investigation's activity once, in storage order (transaction start time, then sequence number), whatever its evidence cursor, and then activity stored later, after the evidence of the same check. Activity events have no SSE event ID, so they never move the evidence cursor; clients recognize activity they already have by its ID and order it by its storage time. A new stream can pass the ID as the `last_event_id` query parameter, because browsers cannot set the header; the header takes precedence. Each check rechecks the engineer's session and customer access; if either has ended, the stream closes without further events, and the database connection is released between checks.

Limitations: reconnection recovers missed evidence, all activity, and the current status, not intermediate status transitions, which are not persisted as history; status changes between checks are coalesced. Workflow steps that record neither evidence nor activity, such as model decisions, are not visible. Human actions such as approvals are not recorded as activity yet. Streams of a future `cancelled` status must also end. Evidence shown to engineers has a display summary derived at read time from the stored, redacted tool result (counts, statuses, identifiers, and the filters applied; no free text or conclusions); stored evidence and model context are unchanged.

Investigations are designed to support cancellation, recovery, and interaction by multiple engineers. Recovery is implemented. Engineer-initiated cancellation and collaboration are required but not implemented yet.

## 3. Agent architecture

The **agent harness** is the custom, domain-specific application code that controls a technical investigation around a replaceable model. It runs in the worker, with tool authorization also enforced in the MCP server. The API, frontend, knowledge domains, and inference serving belong to the broader platform.

An investigation passes through the harness as follows:

1. **Claim:** a worker claims the job under a lease and checks the initiating engineer's customer access ([Worker execution and recovery](#worker-execution-and-recovery)).
2. **Decide:** the harness rebuilds a bounded context from checkpointed state and evidence, instead of accumulating a conversation. The model selects one tool or finishes, and the harness validates that decision.
3. **Collect evidence:** the harness adds the verified customer to the tool call, and the MCP server authorizes the call again. The result is stored as evidence, and the loop returns to step 2 ([Knowledge sources and MCP](#4-knowledge-sources-and-mcp)).
4. **Diagnose and validate:** With observed evidence, the model proposes a diagnosis. Otherwise, the application reports insufficient evidence directly. It must pass deterministic checks, and a semantic validator model then reviews it. If the validator is unavailable, the diagnosis may still be published, marked as not validated ([Diagnosis validation](#diagnosis-validation)).
5. **Review:** engineers review the completed diagnosis with its cited evidence and can rate its accuracy. Ratings do not change the diagnosis or automatically enter evaluation datasets ([Evaluation](#evaluation)).

Customer isolation, tool allowlisting, argument and citation checks, and execution budgets are enforced in code, not by prompts. The loop stops when the model finishes, a step, tool-call, or time limit is reached, or consecutive tool calls add no new evidence. Repeated invalid decisions, inference failures, or a context that cannot fit its limit fail the investigation.

| Provided by LangGraph | Implemented by the application |
| --- | --- |
| Graph execution: running steps, routing between them, and merging state | The steps, routing rules, budgets, stopping conditions, and validation |
| PostgreSQL checkpoint storage and resumption from a checkpoint | Job queue, leases, heartbeats, reclaiming of expired jobs, and bounded correction of rejected model output |
| | Lease-token fencing of checkpoint writes and job completion, which rejects stale workers |

*Design requirement, not implemented:* customer-facing changes require human approval and reauthorization immediately before execution. The agent currently has only read-only tools and cannot propose or execute such changes ([Human approval and audit](#human-approval-and-audit)).

The harness depends on a common [inference interface](#6-inference-architecture), not a specific model. In a [documented local run](docs/validation/local-inference-e2e.md), Qwen3-8B completed eight of nine scenarios, with four assessed as correct. That run predates semantic validation and shows operation without a frontier model, not current diagnosis quality. [Tracing](docs/phoenix.md), [metrics](docs/grafana.md), and [offline evaluation](docs/phoenix.md#evaluate-investigations) make the harness's behavior inspectable and measurable.

The rest of this section describes the design in detail.

LangGraph manages the stateful investigation workflow, including reasoning/tool cycles, checkpointing, and pause/resume behavior.

Checkpoints record workflow progress only; job ownership, leases, and retries stay in the PostgreSQL job queue. LangGraph's official PostgreSQL saver stores them in the `investigations` schema, with one checkpoint thread per investigation, identified by its ID; an Alembic revision runs the saver's own setup. A minimal wrapper confines each job's saver to its investigation's thread and runs every checkpoint write in one transaction, on one connection, that first share-locks the job row and verifies the job's current lease token, so a stale worker cannot overwrite or advance the current owner's workflow, and the job cannot be reclaimed mid-write. PostgreSQL ends any checkpoint transaction that lasts longer than half the heartbeat interval, so a stalled writer cannot block lease renewal or recovery. A recovered job resumes the thread through LangGraph's native recovery, reusing stored step outputs. Checkpoints record a workflow version and are not migrated: a checkpoint of another version, including one from before versions were recorded, is not resumed, and its investigation fails rather than being recovered repeatedly. This includes a finished workflow whose result was not committed yet. Every unfinished investigation with a checkpoint must therefore be drained under the old workers, or reset, before upgrading to an incompatible workflow. Adding an accumulating state channel that no step reads, such as `activity`, is compatible and needs no new version: LangGraph restores a channel missing from a checkpoint as empty. Version 1 began with a `verify_context` step that recorded the customer verification as evidence; version 2 starts at the first model decision; version 3 validates each diagnosis semantically before publishing it. The current version, 7, runs the same steps and state as version 3. The discontinued redesign introduced diagnostic history in version 4, concurrent diagnostic batches in version 5, and the hypothesis-driven workflow in version 6 (see the [architecture evaluation](docs/validation/architecture-evaluation.md)). Version 7 reserves a distinct checkpoint identity and rejects all earlier versions. Workflow steps are safe to repeat and do not write to the database; the final result and the investigation's completion are committed only through lease-fenced job completion. A checkpoint retention policy is still needed.

The application, rather than the LLM, owns security boundaries, authorization, tool execution permissions, job scheduling, approval enforcement, and durable records.

The agent can (currently implemented: LLM-driven tool selection and finishing, and a validated structured diagnosis with an escalation recommendation; the other capabilities, including asking the engineer and an escalation workflow, are planned):
- Maintain and revise multiple hypotheses.
- Select relevant investigation tools.
- Correlate information across knowledge domains.
- Identify missing or contradictory evidence.
- Ask the engineer for additional information.
- Produce a diagnosis or escalate when evidence is insufficient.

Application-enforced budgets limit investigation duration, reasoning iterations, and tool calls. The workflow checks them before every model decision and tool call, and keeps their counters and start time in checkpointed state, so recovered jobs keep the remaining budget. The investigation also stops after repeated tool calls without new evidence. Invalid model decisions are retried a bounded number of times; inference failures are not retried.

Execution is cancelled cooperatively on worker shutdown or lease loss: the workflow stops before its next step, and active inference requests and MCP calls are interrupted, so the inference server can release the request's resources. A cancelled job is neither completed nor failed; it is recovered from its checkpoint after its lease expires, or left to its new owner. Engineer-initiated cancellation is planned.

In Demo Mode only, a demo operator can interrupt the worker executing one of the operator's own running investigations, to demonstrate this recovery. The API stores the request in `demo.worker_interruptions` for the job's current attempt; it never signals a process. Workers started with Demo Mode enabled check for a request about once a second. The worker executing the requested attempt records the interruption under the checkpoint fence: it share-locks the job row and verifies its lease token, so only the current owner can record it, and never once the job has been reclaimed or finished. Recording is idempotent for the same attempt. The worker then cancels execution as on shutdown. The transaction that would complete or fail the job checks for a recorded interruption after locking the job row, so an interrupted attempt never finishes the job, even if the worker missed the interruption. Recovery then follows the ordinary path below: lease expiry, reclaim under a new token and attempt, and resumption from the checkpoint. Workers are shared, so demo investigations run alongside others; an interruption stops one attempt of one job, and each investigation can be interrupted once.

Investigation state and accumulated evidence are persisted outside model context. The system stores structured findings, evidence references, decisions, and workflow state, not private chain-of-thought.

Each model decision receives a bounded context rebuilt from checkpointed state: instructions, the problem description, evidence, and progress, within `INVESTIGATION_MAX_CONTEXT_TOKENS`. Size is estimated from characters, without a tokenizer, so the limit leaves headroom in the model's context window. Identical evidence is shown once, the newest evidence in full, older evidence summarized without its tool result but with its evidence handles, and the oldest omitted if necessary. A diagnosis revision request first shows, in full, the evidence its rejected candidate and review refer to. Summaries exist only in the context; original evidence is never changed. The problem description and evidence are serialized as JSON with `<` escaped as `\u003c`, so `<`-prefixed markers in them cannot become chat control tokens; this was checked only with Gemma 4 on vLLM, does not cover markers without `<`, and is not general prompt-injection protection.

The model references evidence by short handles (`E1`, `E2`, ...) instead of UUIDs, so it never has to copy UUIDs exactly. A record's handle is its 1-based position in the checkpointed evidence list, which only grows by appending, so handles are stable across contexts, retries, and recovery, and never move to another record; they are assigned before any grouping, summarizing, omission, or exclusion. Each context returns the handles it shows with the evidence IDs they stand for. Handles are derived, never stored, scoped to one investigation, and are neither API identifiers nor credentials; stored evidence, diagnoses, and API responses keep canonical UUIDs. Introducing handles did not change the checkpointed state, so it needed no new `WORKFLOW_VERSION`. New diagnoses cannot cite the customer verification that version 1 stored as evidence; stored evidence and diagnoses from version 1 are kept as they are. Evidence naming another customer is excluded, and values of known secret-named keys and recognized secrets in free text are redacted when evidence is recorded. A context whose instructions and problem description cannot fit the limit fails the investigation with `context_limit`.

### Worker execution and recovery

```mermaid
sequenceDiagram
    autonumber
    participant A as Worker A
    participant B as Worker B
    participant Q as Job queue (PostgreSQL)
    participant G as LangGraph workflow
    participant C as Checkpoints (PostgreSQL)

    A->>Q: Claim oldest eligible job, skipping locked rows
    Q-->>A: Job running under new lease token T1
    par Lease heartbeat
        loop Every third of the lease
            A->>Q: Renew lease if token is still T1
        end
    and Workflow execution
        A->>G: Invoke the investigation's checkpoint thread
        G->>C: Read latest checkpoint (none, so start from initial state)
        loop Each workflow step
            G->>C: Share-lock job row, verify T1, and store checkpoint in one transaction
        end
    end

    Note over A,G: Worker A crashes or stalls, or execution is cancelled by shutdown or lease loss.<br/>The job is neither completed nor failed, and its lease is no longer renewed.
    Note over Q: Lease expires

    B->>Q: Claim running job with expired lease
    Q-->>B: New lease token T2 replaces T1
    B->>G: Invoke the same checkpoint thread
    G->>C: Read latest checkpoint
    C-->>G: Resume from it, reusing stored writes of completed tasks

    opt Stale Worker A is still running
        alt Next checkpoint write
            A-xC: Write with T1 is rejected, nothing stored, and Worker A stops
        else Next lease renewal
            A-xQ: Renewal with T1 fails, so Worker A cancels without completing
        else Completion before lease loss is detected
            A-xQ: Completion with T1 is rejected, so the result is discarded
        end
    end

    loop Each remaining workflow step
        G->>C: Share-lock job row, verify T2, and store checkpoint
    end
    B->>Q: Complete job under T2 and store result, in one transaction
    Q-->>B: Job and investigation completed, lease released
```

In the claim transaction, including when reclaiming a job, the worker checks that the initiating engineer may still access the investigation's customer; if not, the job and investigation fail without executing. The first successful check is stored once as the investigation's `customer_access_verified_at`, which Activity shows as "Customer access verified". It records that event, not current authorization, and stays if access is later revoked. It is neither a workflow step nor diagnostic evidence, so it is never in model context and cannot be cited. The MCP server still authorizes every tool call itself.

Execution is at least once: steps after the last stored checkpoint run again on recovery, so they must be safe to repeat. Lease-token fencing protects job state and checkpoints only; it does not stop a stale worker immediately, so its MCP calls are rejected separately because the server accepts only a current, unexpired lease token. A worker can also fail a job under its lease token, for example after an authorization denial; failure uses the same fencing as completion.

### Diagnosis validation

*Deterministic and semantic checks, and one semantic revision, are implemented.*

When the workflow stops, the LLM is asked for a structured diagnosis of the collected evidence, within the bounded model context. Its answer is a claim, never a trusted conclusion. Validation combines:

- **Deterministic checks (implemented):**
  - *Schema:* the diagnosis has exactly the expected fields (confidence, root cause, verified facts, hypotheses, limitations, next steps, escalation), within size limits.
  - *Evidence references:* every citation must be a handle shown in the context of that diagnosis request, matched exactly; it is resolved to its evidence ID with that context's mapping, from trusted state. Malformed or unknown handles, evidence IDs, and handles of omitted or excluded evidence reject the diagnosis, without repair or fallback. Every resolved evidence ID names evidence recorded by this investigation for its verified customer; evidence naming another customer is not citable. Fabricated, unknown, or cross-investigation references reject the diagnosis. Verified facts must cite at least one observed tool result, because an unavailable tool is a limitation, not a finding; hypotheses need not cite evidence.
  - *Confidence:* `insufficient_evidence` has no root cause; any other level, including `high`, requires a root cause citing at least one observed tool result. This is a minimum eligibility condition, not a check that the confidence is warranted; the number of sources is not counted. An escalation recommendation requires a reason.
- **Semantic checks (implemented):** a separate `validate` step asks the semantic validator, an independently configurable model, whether the collected evidence supports the diagnosis: grounding, attribution, causation, contradictions, confidence, and significant open questions. It sees the problem description, the candidate, and every authorized, redacted observation, cited or not, and returns `accept`, `revise_assessment`, or `investigate_further`, or a technical failure that is neither acceptance nor rejection.
- **Business rules:** authorization, approval requirements, and handling of insufficient evidence. If no tool result was observed, the application reports insufficient evidence without asking the LLM.

A rejected diagnosis triggers one correction attempt, with the application's rejection reason shown to the LLM. Rejection reasons name only schema fields and counts, never model output or evidence IDs; the correction is resolved against its own context's handles. If the correction is also rejected, or diagnosis inference fails, the investigation fails rather than presenting an unsupported conclusion. The assessment has its own wall-clock deadline, `INVESTIGATION_MAX_ASSESSMENT_SECONDS` after evidence collection stops, so an investigation stopped by its time limit is still diagnosed. It is checkpointed with the stop, before any assessment request, and shared by every diagnosis, correction, validation, validator retry, revision, and revalidation request; recovery keeps it, so time spent waiting for recovery counts. Each request is checked against the deadline just before it is sent and bounded by the time then left, as well as by its own timeout. A diagnosis that runs out of time fails the investigation as `diagnosis_failed`; a candidate the validator has no time to judge counts as not validated, under the rules below. Investigations that stopped for a failure reason are not diagnosed.

A diagnosis that passes the deterministic checks is a candidate, checkpointed apart from the published diagnosis. Only an accepted candidate is published, with the validation outcome `accepted`. A candidate the validator could not judge, for example because it was unavailable or timed out, is published with `unavailable` and a result that says it was not validated, unless a candidate of the investigation was rejected before, or the validation resumes one that a worker failure interrupted. A verdict is checkpointed only when the `validate` step finishes, so an interrupted validation may have rejected the candidate without a record. The `unavailable` fallback therefore never publishes a candidate that was or may have been rejected: neither after a checkpointed rejection nor in a resumed validation. A candidate whose rejection was checkpointed is never published. A resumed validation that accepts the candidate publishes it, even if the lost verdict was a rejection; one that rejects it rejects it. On `revise_assessment`, the LLM is asked once per investigation to revise the diagnosis from the same evidence, shown its rejected candidate and the validator's feedback as redacted, escaped JSON data, and every piece of evidence they refer to in full; if that evidence cannot fit the context limit, the revision has no valid candidate. The investigation's one revision is recorded in the checkpoint as used before the revision starts, so recovery never grants another; an interrupted revision's inference request may still be sent again, within that same revision. The revision is separate from the correction attempts of each diagnosis request. The revised candidate passes the same deterministic checks and is validated again on all the evidence, without the earlier verdict or feedback. On `investigate_further`, a second rejection, an unavailable validator after a rejection or in a resumed validation, or a revision that yields no valid candidate, the investigation fails with `validation_unsuccessful` and the outcome `unsuccessful`, keeping its evidence. Validator input that cannot be shown faithfully fails the investigation with `diagnosis_failed` and no validation outcome. The application's own insufficient-evidence diagnosis, written when no tool result was observed, is published without validation as `not_required`.

The accepted diagnosis is stored in `investigations.diagnoses` in the lease-fenced transaction that completes the investigation, after its evidence references are checked again against the stored evidence rows of the investigation and its customer; a failed check rolls back the completion and fails the investigation. The investigation retrieval API returns the diagnosis with the source, outcome, summary, and observation time of the evidence it cites.

The investigation result contains a summary, findings, evidence, diagnosis, recommended resolution, confidence and limitations, and next step.

Confidence is categorical: High, Moderate, Low, or Insufficient evidence.

## 4. Knowledge sources and MCP

The agent accesses knowledge through MCP tools. The MCP server runs as a separate process and provides focused tools for different knowledge domains.

Initial knowledge domains:

1. Customer accounts, configuration, and permissions.
2. API keys, integrations, and import jobs.
3. Technical documentation.
4. Incidents and affected services.

Implemented tools are `get_customer`, `get_api_authentication_diagnostics`, `get_import_diagnostics` (integrations and failed imports, optionally filtered by integration or import job), and `get_service_incidents` (incidents affecting all customers or the investigation's customer that are ongoing or were resolved in the last seven days, optionally filtered by status or affected service; which other customers an incident affects is never returned). Planned tools include `search_documentation`.

MCP provides the access interface, not the security authority. Application and tool implementations enforce engineer identity, customer authorization, and data boundaries. Model-supplied customer identifiers must never be trusted as authorization.

MCP security design:

- The worker authenticates customer-data tool calls with the lease token of the job it is executing, sent as an HTTP bearer credential. The token is valid only while the job is running under an unexpired lease.
- The MCP server resolves the investigation and its initiating engineer from trusted database state, never from tool arguments.
- Customer access is restricted to the investigation's verified customer.
- The initiating engineer's role and customer assignment are rechecked on every customer-data tool call.
- Customer-data tools are registered through a shared wrapper that performs these checks before the tool runs.
- Tool errors carry a code and an application-written message: `access_denied` (unknown and inaccessible customers alike), `not_found` (missing records and other customers' records alike), `invalid_input`, and `temporarily_unavailable` (database or infrastructure failure, without details; only the exception type is logged).
- Diagnostic data must not contain credentials, tokens, or raw connection strings: producers record structured failure reasons and sanitized messages (see the ingestion contracts in `api_management.models` and `incidents.models`). Free-text fields that can grow, such as import error summaries and incident titles, summaries, and update messages, are redacted and then truncated with an explicit marker, so one oversized record cannot crowd the whole result out of the model's context. As defense in depth, the wrapper redacts recognized secrets from every string a tool returns, removing URL credentials structurally; the worker redacts tool results again before they are stored or shown to the model. Redaction is best effort and cannot detect secrets without a label or recognizable format.
- Lease tokens are credentials and must remain outside prompts, logs, traces, API responses, and workflow state. The worker sends them only over HTTPS, or plain HTTP to loopback hosts and the trusted internal hosts listed in `MCP_SERVER_ALLOWED_HOSTS`, which the MCP server also accepts. Plain HTTP connections are made only to loopback or private network addresses, checked at connection time and connected to directly, so DNS changes cannot redirect them; MCP connections ignore environment proxies. This assumes the private networks the worker can reach are trusted.
- Checkpoint fencing protects persisted workflow state; it does not cancel execution or replace per-action authorization. After a checkpoint write fails, LangGraph may still run tasks already in progress and schedule further steps before the failure surfaces. Every MCP call and external side effect must therefore enforce authorization and current lease ownership itself, and state-changing operations must keep their human-approval and idempotency requirements.

Workflow tool execution:

- The LLM selects the next tool, or finishes, from the problem description and collected evidence. Its answer is a request: it may name only allowlisted tools, never a customer; the application adds the investigation's verified customer to the arguments.
- Workflow steps call tools through a worker-side MCP client, provided as LangGraph run context rather than checkpointed state. Each call is bounded by a timeout and by the investigation's remaining duration.
- Before sending a call, the worker checks the tool against an allowlist, validates its arguments, and rejects customer identifiers other than the investigation's. These checks reject invalid calls early; the MCP server's checks remain the authorization boundary, because ownership and permissions can change between them.
- Tool results are recorded as structured evidence. An unreachable server, ordinary tool timeout, missing tool, or tool error is recorded as an unavailable source, not a negative finding, and the investigation continues. The evidence summary shown to the model includes the error code and safe message, so it can correct `invalid_input`. A customer-scoped `not_found` result is a completed, authorized lookup and is recorded as observed negative evidence (`{"code": "not_found"}`) with an application-written summary, identical for missing and other customers' records; it establishes only that no match was found within the customer's accessible records, not global nonexistence or a root cause. Repeated failures are bounded by the existing no-new-evidence limit. A call ended by the investigation's deadline is not recorded as an unavailable source: the workflow stops with `time_limit`, and a selected call is not started once the deadline has passed.
- A rejected call fails the investigation through lease-fenced job failure. When the server rejects the job's credential, the worker checks PostgreSQL: if it still holds an active lease, the heartbeat may have renewed a lease the server saw expired, so the workflow is retried once from its checkpoint, and a repeated rejection indicates misconfiguration and fails the investigation; otherwise the lease was lost and the job is left to recovery or its current owner.

Tools return focused results with source references and relevant metadata. Additional detail can be retrieved when needed.

*Status:* no documentation source is implemented or currently scheduled. If one is added, the approved design uses curated structured entries in PostgreSQL with PostgreSQL full-text search, and does not include a general-purpose RAG pipeline, PDF ingestion, embedding models, or a vector database.

If a knowledge source is unavailable, the investigation records the limitation and distinguishes unavailable information from a genuine negative finding.

## 5. Data architecture

PostgreSQL is the central runtime database.

Initial logical schemas:

| Schema | Responsibility |
|---|---|
| `customers` | Accounts, users, permissions, configurations |
| `api_management` | API keys, integrations, import jobs |
| `documentation` | Documentation entries and sections |
| `incidents` | Incidents, affected services, updates |
| `investigations` | Investigations, findings, evidence, activity |
| `identity` | Engineers and customer access assignments |
| `audit` | Security audit events |
| `demo` | Demo Mode records, such as worker interruption requests; local demos only |

These schemas provide logical separation within one PostgreSQL instance, not independent database availability.

Alembic manages versioned database migrations. Seed data is loaded through separate repeatable seed scripts, which the local launchers run after migrations. Test fixtures and evaluation datasets remain separate from runtime seed data; the local-only synthetic operational dataset (`data/synthetic/`) is seeded for demonstrations, but its expected outcomes are never loaded into the database.

Database constraints enforce data integrity alongside application authorization checks.

### Investigation records

The database distinguishes:

- **Evidence:** information discovered during an investigation, including a snapshot of relevant source information and its observation time.
- **Activity history:** workflow events engineers see that are not evidence, in `investigations.activity_events`. Each row has an ID, its investigation and that investigation's verified customer, a `kind`, a `sequence_number` that orders rows stored in one transaction, and `created_at`, the storing transaction's start time. A kind is a lowercase identifier the workflow defines (the table enforces the format), never text or content, so rows hold no model output, evidence, or reasoning. The workflow currently records `diagnosis_started` when it stops collecting evidence for a diagnosis, `review_started` when a candidate goes to semantic validation, `revision_started` when validation asks for a revision, and `revision_review_started` when the revised candidate goes to validation; the final review outcome is the investigation's `validation_outcome`. Investigations stopped for a failure reason record none of these, and the application's insufficient-evidence diagnosis records only `diagnosis_started`. Earlier investigations have no activity, and none is reconstructed. Human actions, such as approvals, are not recorded yet.
- **Execution checkpoints:** workflow state needed to resume an investigation.
- **Engineer feedback:** each engineer's current accuracy rating of a completed investigation, in `investigations.feedback`, one per engineer and investigation, with the investigation's customer and the feedback's data origin (`synthetic`, `demo`, or `unknown`, from the seeded identities of synthetic customers and demo engineers, never from the deployment environment). Rows also record the last outcome of publishing the rating to Phoenix that could be recorded, for operators.

Evidence is retained when an investigation fails, is cancelled, or is escalated. Sensitive values and unnecessary customer data must not be included.

Workflow steps record evidence, each with an ID, in checkpointed state. The lease-fenced checkpoint saver also stores each record in `investigations.evidence`, in the same transaction as the checkpoint write that records it, and never by a worker that lost its lease. The stored evidence is exactly the evidence writes the official saver retains: it ignores a repeated write that conflicts with a stored write of the same task and write index, and storing an already stored record is a no-op. Each row's customer is read from the investigation, not from workflow state. The table is the durable, queryable source of original evidence; checkpoints keep the evidence needed to resume and rebuild context.

Activity is recorded and stored the same way: a step adds events, each with an ID, to the checkpointed `activity` channel, and the saver stores the activity writes the official saver retains in `investigations.activity_events`, after the step's evidence in the same transaction. Each event is recorded by the step that finishes just before the phase it names. LangGraph saves task writes in the background, without waiting for them before the next step, so an event may be stored just after its phase starts. An interrupted step's events are never stored, and its repetition records new ones; a repeated write stores nothing. Activity is informational and best-effort: a worker that exits abruptly may leave an event unstored.

LangGraph checkpoints are stored in PostgreSQL.

An investigation's validation outcome, the result of semantic diagnosis validation, is stored in the lease-fenced transaction that sets its final status. The database allows `unsuccessful` only on a failed investigation and `accepted`, `unavailable`, or `not_required` only on a completed one; it is `NULL` for investigations finished without semantic validation. It is kept apart from the diagnosis's confidence.

A diagnosis is stored with what is known about the execution attempt that completed its investigation: the trace and span IDs of that attempt's root span (only when its trace was sampled for export), the workflow and application versions, and the configured inference provider and model. Missing values stay `NULL` and are never reconstructed. The model the provider actually served is recorded only on the trace's LLM spans.

Operational telemetry is kept separate from business history and security audit records.

## 6. Inference architecture

The application uses a common inference interface so providers can be changed without changing investigation workflow logic.

Initial provider targets:

- Local vLLM with ROCm for AMD.
- Local vLLM with CUDA for NVIDIA.
- CPU inference where practical.
- Optional hosted inference provider.

Local inference is first-class. Hosted inference is optional, with no silent fallback.

Provider and model selection are deployment-level configuration, not per-investigation settings. One primary provider and model serves the whole deployment. The semantic diagnosis validator is the only exception: it can be configured to use a different model, provider, or endpoint. With the primary provider and the primary base URL (compared without a trailing slash), it inherits the primary connection settings, including the API key and allowed HTTP hosts; a model-only override therefore reuses the primary credentials, unless the validator's own API key is set. Any other provider or base URL, including one that differs only in its path on the same server, is an isolated endpoint: the validator's base URL and model must be configured, and it uses only its own API key and allowed HTTP hosts. The primary API key is never sent there. There is no automatic fallback between the two ([ADR-006](docs/adr/ADR-006-provider-independent-inference.md)).

The application controls investigation concurrency. vLLM manages inference scheduling, batching, and KV-cache allocation within its configured limits.

Separate configuration governs application capacity and inference-server capacity.

Monitoring includes:
- Active and pending investigations, and queued jobs.
- Active inference requests.
- GPU utilization and memory.
- Prefill throughput and time to first token (TTFT).
- Generation throughput and total inference latency.
- Input/output token counts.
- Failed, cancelled, and timed-out requests.

*Status:* investigation, queue, and worker metrics are collected through Prometheus and shown in Grafana. Inference metrics come from the inference server's own metrics endpoint where it exposes vLLM's metrics, and GPU metrics from exporters where supported; see the observability status in section 7. vLLM's finished-request reasons (such as `abort` and `error`) do not identify an application-side inference timeout as a distinct outcome; diagnose those through the worker logs and Phoenix traces.

Investigation budgets, request timeouts, and bounded retries protect against stuck or repeated execution.

## 7. Security and observability

### Authentication and sessions

Authentication uses OpenID Connect (OIDC). The API maps authenticated identities to internal engineer records.

The application uses a Backend-for-Frontend (BFF) session model. Tokens remain backend-side; the browser receives a secure session cookie with appropriate `HttpOnly`, `Secure`, and `SameSite` settings.

CSRF protection, session expiration, and session invalidation are required.

### Roles and authorization

Initial roles:

- **Admin:** manages engineers and customer access assignments.
- **Support Engineer:** investigates customers explicitly assigned to them.
- **Demo Operator:** runs Demo Mode demonstrations in environments that enable Demo Mode.

Neither Admin nor Demo Operator grants customer data access; customer access always requires the Support Engineer role and an explicit assignment.

Demo Mode is local and demo-only. The API enables it only when `DEMO_MODE_ENABLED` is true and `APP_ENVIRONMENT` is `development`; `APP_ENVIRONMENT` defaults to `production`, and the API refuses to start with Demo Mode enabled in any other environment. Every Demo Mode endpoint checks the Demo Operator role on each request and responds as if it did not exist while Demo Mode is disabled. The frontend hides Demo Mode from other engineers only for convenience. See the ADR-007 addendum.

The worker recovery demonstration is limited to the operator's own investigations that the operator can still access; others are reported as not found. Its status endpoint derives a phase only from persisted job and investigation state: `requested` (the requested attempt is still running and has not stopped), `not_interrupted` (that attempt ended first; final), `interrupted` (the attempt stopped and its lease has not been reclaimed), `reclaimed` (a later attempt claimed the job and is running; recovery is not yet proven), `recovered` (a later attempt completed the investigation; final), and `recovery_failed` (a later attempt failed it, for example after an authorization failure; final).

Authorization is enforced at every relevant backend boundary: API requests, worker execution, MCP tool access, approval, and action execution.

Workers verify the initiating engineer's current role and customer assignment before executing an investigation, including recovered jobs. Investigations without valid authorization fail closed. Long-running investigations must recheck authorization at appropriate execution boundaries, particularly before accessing customer data or invoking tools.

Authorization is rechecked when an action is approved and immediately before it is executed.

Long-lived API responses, such as progress streams, recheck the session and customer access while open.

### Human approval and audit

No state-changing action can execute without explicit human approval.

The agent proposes actions but cannot approve them itself. Approval applies to a specific proposed action; a changed action requires new approval.

The backend validates authorization at approval and execution time.

Durable audit records include authentication events, access decisions, approval decisions, and executed actions. Records identify the responsible engineer and time, without storing secrets.

*Status:* the agent cannot propose or execute customer-facing state-changing actions yet, so that execution and its approval workflow are not implemented; the approval and reauthorization requirements above stand. The Demo Mode worker interruption is not such an action: it persists a request that stops the current attempt, and it is explicitly initiated by an engineer, local and development-only, gated by the Demo Operator role and ownership of a still-accessible investigation, and limited to stopping one attempt of that investigation. Authentication events (logins, logouts, and CSRF rejections) are recorded in the append-only `audit.authentication_events` table; access decisions, approval decisions, and executed actions are not audited yet. Audit records are not yet protected by separate database roles and have no retention policy; see [Authentication audit events](docs/local-development.md#authentication-audit-events).

### Secrets

Local development uses environment-based secrets, with actual `.env` files excluded from Git. Cloud deployment uses a proper secrets manager.

Secrets must never be exposed to the LLM, committed to the repository, or written to logs.

### Observability

The initial monitoring stack includes:

- **Prometheus:** application, worker, infrastructure, and inference metrics.
- **Grafana:** dashboards for investigation activity, queue and worker performance, inference concurrency, latency, and GPU resources.
- **Arize Phoenix and OpenTelemetry:** agent and inference traces, tool interactions, and evaluations.
- **Structured logs:** operational events and errors.

Investigation IDs and trace IDs connect activity across components.

Prometheus and Grafana are included in the initial Docker Compose environment, with preconfigured dashboards.

*Status:* structured logging is implemented. OpenTelemetry tracing to Arize Phoenix is implemented for the worker and MCP server: each job execution attempt is one trace covering the LangGraph steps, LLM calls (with model-exposed reasoning when the inference server returns it), MCP tool calls, and diagnosis validation, and the MCP server's spans join the worker's trace through propagated trace context. Attempts of one investigation share a Phoenix session whose ID is the investigation ID. Phoenix runs locally through Docker Compose; export is best effort. API request tracing is not implemented. Phoenix evaluation datasets, experiments, deterministic evaluations, and LLM-as-a-judge judgments are implemented (see section 8).

*Human feedback status:* implemented. After an engineer's rating is committed, the API publishes it to Phoenix (`PHOENIX_BASE_URL`) as a `HUMAN` annotation named `engineer_accuracy` on the stored root span of the attempt that completed the investigation, so for a recovered investigation it is the last attempt. Its identifier, `engineer:<engineer ID>`, makes Phoenix replace that engineer's earlier annotation, so each engineer has one annotation per investigation and never overwrites another's; metadata records the data origin. Publication holds the rating's row lock, reads the rating stored at that time, and abandons the call to Phoenix, including host name resolution, after three seconds in total; it succeeds only when Phoenix acknowledges the annotation by its ID. So saves and publications of one rating take turns, and a successful publication always sends the latest stored rating. Publication is best effort and never retried: a missing span, an unavailable or slow Phoenix, or a failure to record the outcome leaves the saved rating unchanged. The recorded outcome describes what the API last observed, not Phoenix's current state; a timed-out request may still reach Phoenix after a later one. See `docs/phoenix.md`.

*Prometheus and Grafana status:* implemented. Both run locally through Docker Compose (`monitoring` profile), reachable from the local machine only, and both launchers start them as optional services. Prometheus scrapes the API's `/metrics` (request metrics and current job and investigation counts read from PostgreSQL at each scrape), each worker's loopback metrics port (process-lifetime counters of claims, recoveries, attempt outcomes, queue wait, and execution time), vLLM's own metrics, and GPU exporters (node_exporter's `drm` collector for AMD, validated on the R9700; NVIDIA's DCGM exporter, configured but not hardware-validated; no Apple Silicon GPU telemetry). Inference and GPU jobs are scraped every 2 seconds, others every 15. Two dashboards, *Investigation operations* and *Inference and GPU*, are provisioned from version-controlled JSON. The API's `/metrics` is unauthenticated and must be restricted before any cloud deployment. See `docs/grafana.md`.

Metric labels hold only fixed values such as statuses, outcomes, route templates, and GPU device names, never IDs or content. Monitoring is best effort and never changes how investigations execute.

## 8. Evaluation and deployment

### Evaluation

*Status:* a curated synthetic dataset exists: `data/synthetic/` (version 2.1.0) holds fictional operational data for eleven customers and eleven scenarios across the three investigation categories, with expected outcomes in `data/synthetic/ground_truth/`. The scenarios are split by customer into six development and five held-out cases (`ground_truth/splits.json`); new customers are assigned by a seeded hash, and stored assignments never change. `scripts/evaluate_investigations.py`, a development script outside the application package, validates the scenarios and assignments (including that no supporting record or declared causal event is shared across splits) and creates one versioned, create-only Phoenix dataset per split. Its `run` command runs a split as a Phoenix Experiment: each case is queued as an ordinary investigation, started by a local evaluation engineer, and executed by the running worker with real inference; the runner records the investigation's database records, including its semantic validation outcome, checkpointed workflow counters, tool calls, and semantic validations, and trace measurements (LLM calls, tokens, execution time, and served models, also split by inference role), with the dataset's content hash, code and prompt versions, and primary and validator inference settings as experiment metadata. Its default case timeout covers the configured investigation duration and assessment limits. Deterministic evaluators score each run separately, without a composite score, and publish their results as Phoenix annotations: completion, termination category, validation outcome, confidence and escalation alignment, citation validity, customer isolation, supporting-record coverage (kept separate from semantic evidence sufficiency), iterations, tool calls, redundant tool calls, LLM calls, execution time, and tokens; missing measurements and unfinished investigations are reported as unavailable, and every publication is verified against what Phoenix stored. See `data/synthetic/README.md` for the split policy and the limits of the held-out cases' independence, and `docs/phoenix.md` for usage. An independently configurable evaluator model (`EVALUATOR_*`), called through the same OpenAI-compatible inference interface, judges root-cause correctness, limitations quality, and evidence sufficiency, each separately and against versioned prompts recorded with every judgment; without it, a new experiment's judgments are unavailable, and re-evaluation keeps earlier judgments. Its `validate-cases` command replays fixed regression cases, candidate diagnoses with a snapshot of demo evidence, through the semantic validator alone, outside Phoenix. Real-inference end-to-end runs are documented manually in `docs/validation/`.

Evaluation is independent of live inference serving.

Engineers' accuracy ratings are opinions, not ground truth, and never enter evaluation datasets automatically. An operator-only script, `scripts/export_feedback.py`, exports them from PostgreSQL with each investigation's request, result, diagnosis, evidence summaries, and run metadata, redacting recognizable secrets from free text, so they can be reviewed as candidates for curated datasets; see `docs/phoenix.md`.

The broader design ([ADR-008](docs/adr/ADR-008-evaluation-and-observability.md)) calls for versioned development and test datasets with investigation inputs, expected outcomes, and supporting evidence. The current implementation has one versioned synthetic suite with a development split and a held-out split, which serves as the test dataset. The held-out split is small and shares some incident records with the development split, so it gives an indicative, not a statistically independent, measure.

Evaluation dimensions include:

1. **Investigation quality:** correctness and completeness of the diagnosis.
2. **Evidence quality:** relevance, correctness, and support for conclusions.
3. **Tool-use efficiency:** redundant calls, unnecessary exploration, and comparison with efficient reference paths.
4. **Operational quality:** duration, failures, latency, and resource use.

Evaluation combines deterministic checks with LLM-as-a-judge assessment.

The evaluator is independently configurable from the investigation model. A separate, capable model is preferred to reduce shared-model evaluation bias. Evaluator quality must itself be checked against expected outcomes and human-reviewed examples.

Evaluation is offline and can compare different inference models and configurations against the same dataset.

Arize Phoenix supports tracing and evaluation workflows. Evaluation results and dataset versions are retained for comparison.

### CI/CD

GitHub Actions provides the initial CI/CD workflow. Currently, pull requests and pushes to `main` run Ruff formatting and linting, Pyrefly, Alembic migrations, and pytest against PostgreSQL, and, for the frontend, formatting, linting, type checking, tests, and a production build; security checks, Docker build checks, evaluations, and deployment are planned.

- **Pull requests:** automated tests, code quality, security checks, Docker build checks, and a small deterministic evaluation suite.
- **Releases:** broader evaluation, including LLM-as-a-judge assessments, with defined quality gates.
- **Deployment:** deploy only after required checks pass.
- **Scheduled evaluation:** run broader evaluations independently of code releases.

GPU-dependent evaluation must be separable from ordinary GitHub-hosted CI runners.

### Local deployment

Docker Compose is the initial deployment target. It starts the application, PostgreSQL, inference service, and observability components, with automated database migrations and seed initialization.

A new user should be able to clone the repository and start a working demonstration without manually configuring knowledge-source files.

*Status:* local deployment is hybrid. Docker Compose provides PostgreSQL, Arize Phoenix, the demo Keycloak realm (`demo` profile), local vLLM for AMD ROCm or NVIDIA CUDA GPUs (`vllm-rocm` and `vllm-cuda` profiles), and Prometheus and Grafana (`monitoring` profile). The API, MCP server, workers, and Vite frontend dev server run as host processes. One-command launchers start and stop the stack: `scripts/run_local.sh` on Linux, with GPU inference from Compose or a separately run inference server, and `scripts/run_local_mac.sh` on Apple Silicon, with vLLM Metal as a host process. Both apply migrations and run the seed scripts on every start. Running the application services themselves in Compose, with production Docker images, is planned.

### Cloud deployment

*Status:* deferred. Local execution is the primary demonstration environment, and no deployment work is scheduled. The design below remains the approved target.

Google Cloud Run is the initial cloud target. The same application code and Docker images should be used locally and in the cloud.

The proposed deployment separates the API and worker. MCP remains a separate logical process, with its own deployment only where independent access control or scaling justifies it. PostgreSQL uses Cloud SQL, version 17 or later, because the worker relies on `transaction_timeout`.

Local and cloud deployments use different secret sources and configuration.

Two deployment profiles are supported:

- **Public demo:** synthetic data, restricted functionality, strict quotas, rate limits, and bounded scaling.
- **Private deployment:** authenticated access, engineer/customer authorization, and configurable resource limits.

The profiles use separate environments and resource boundaries. Separate Google Cloud projects are preferred for public and private deployments.

Cloud deployment must include maximum instance settings, rate limiting, application workload limits, inference concurrency limits, and budget alerts. Budget alerts are notifications, not hard spending caps.

Terraform is not required for the initial local implementation; infrastructure automation can be introduced when cloud deployment begins.

## 9. Explicit exclusions from the initial implementation

- Kubernetes.
- Separate message broker.
- Distributed microservices architecture.
- Full PDF ingestion or general-purpose RAG pipeline.
- Vector database and embedding infrastructure.
- General codebase-analysis capabilities.
- Model fine-tuning or ML model training.
- Model-management UI.
- Custom monitoring platform.
- Automatic hosted inference fallback.

## 10. Open implementation details

The following should be resolved during implementation rather than prematurely specified:

- Exact database tables and indexes.
- Detailed API and MCP tool contracts.
- Initial concurrency and rate-limit values, determined through testing.
- Exact evaluation metrics and release thresholds.
- ROCm/vLLM compatibility and performance on the Radeon AI PRO R9700.
- Cloud Run sizing, IAM, networking, and deployment configuration.
- Whether MCP needs its own Cloud Run deployment in the first cloud release.
