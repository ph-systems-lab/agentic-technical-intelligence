# Agentic Technical Intelligence Platform
## Software Requirements Specification — v1.0

**Status:** Approved  
**Related document:** Project Brief v1.1

---

## 1. Purpose and scope

The initial application is an internal AI Support Engineer for a fictional B2B analytics SaaS company.

It helps support engineers investigate technical problems by gathering and correlating information from multiple sources, producing evidence-backed diagnoses, and recommending resolutions.

The system must demonstrate meaningful agent autonomy, reliable engineering, local model inference, and concurrent investigation handling.

Code repository analysis is explicitly outside the initial scope.

This specification covers the application's overall requirements, not its current state. Some requirements, such as approval workflows, engineer-initiated cancellation, and a technical documentation source, are not implemented; the [README](../../README.md#project-status) distinguishes implemented capabilities from planned ones.

## 2. Users and access control

### 2.1 User accounts

- Users must authenticate using individual accounts.
- The application must support role-based access control.
- Initial roles: `support_engineer` and `admin`.
- A `demo_operator` role allows Demo Mode demonstrations. It grants no customer access.
- Demo Mode must be disabled by default, enabled only explicitly in a development environment, and impossible to enable in production. The backend must reject Demo Mode requests from engineers without the `demo_operator` role.
- The backend must enforce permissions independently of frontend controls and LLM decisions.
- Sensitive actions and approvals must be associated with the authenticated user.

### 2.2 Customer access

- Engineers select customers through a searchable customer directory.
- Customer selection is mandatory before starting an investigation.
- The backend resolves the selected customer to its verified internal identifier.
- The backend must authorize access to that customer.
- Investigations and their associated information must respect customer-level access restrictions.
- Customer access must be explicitly assigned to individual engineers.
- Administrators can manage customer-to-engineer access assignments.
- Authorization must be enforced by the backend whenever customer data or investigation information is accessed.

## 3. Investigation management

### 3.1 Starting investigations

Engineers must be able to:
- Select a customer.
- Describe the technical issue.
- Provide optional additional context.
- Start an investigation.

### 3.2 Investigation execution

The agent must be able to:
- Decide which information sources are relevant.
- Select and invoke permitted tools.
- Choose the order of investigation steps.
- Explore hypotheses and unexpected findings.
- Compare competing explanations.
- Identify contradictory or missing information.
- Decide when further investigation is necessary.
- Ask the engineer for additional information.
- Recognize when evidence is insufficient.

The application owns the guardrails; the LLM owns the investigation strategy within those guardrails.

### 3.3 Interactive investigations

- Investigations may pause while waiting for engineer input.
- Investigation state must persist while paused.
- Engineers must be able to provide additional information and resume an investigation.

### 3.4 Cancellation

- Engineers can cancel running investigations.
- Cancellation must stop further model and tool work as promptly as possible.
- Completed work and partial findings must be preserved.
- The investigation must have a clear `cancelled` status.
- Background tasks must be cleaned up safely.
- Cancellation must not be assumed to reverse an operation already in progress.
- Cancellation must release resources associated with the investigation, including GPU memory used by its inference context and KV cache, as promptly as the inference backend permits.

### 3.5 Retry and recovery

- Engineers can retry failed investigations.
- A retry creates a new attempt without overwriting the previous attempt.
- Previous errors and investigation history remain accessible.
- Previously gathered evidence may be reused where appropriate, but potentially stale information must be verified.

### 3.6 Investigation history

Engineers must be able to search and filter investigations by:
- Customer.
- Status.
- Date range.
- Outcome.
- Issue type.

Individual investigations must expose their findings, evidence, tool activity, feedback, and attempt history, subject to authorization.

### 3.7 Collaboration

- Authorized engineers can access investigations started by other engineers.
- Access must respect customer-level permissions.
- Engineers can view, continue, and resume another engineer's investigation.
- Engineers can provide additional context and respond to questions from the agent.
- All activity must be attributed to the engineer who performed it.
- The original investigation history must remain intact.

## 4. Agent reasoning and knowledge access

### 4.1 Initial information sources

The initial application must integrate with synthetic sources representing:

- Customer and account information.
- API and integration configuration.
- Technical documentation.
- Service incidents and status information.

### 4.2 Tool integration

- Tools must expose explicitly defined capabilities.
- Read-only investigation tools should be preferred.
- The agent must not have arbitrary database access or unrestricted execution capabilities.
- Tool permissions must be enforced outside the LLM.

### 4.3 Evidence and grounding

The system must:
- Associate findings and claims with supporting evidence.
- Preserve references to original information sources.
- Validate that referenced evidence exists.
- Detect missing or contradictory evidence where possible.
- Prevent unsupported claims from being presented as established facts.
- Distinguish unavailable information from negative findings.

### 4.4 Investigation results

A completed investigation must provide:

1. Summary.
2. Findings.
3. Supporting evidence and source references.
4. Diagnosis.
5. Recommended resolution.
6. Confidence and limitations.
7. Suggested next step: resolve, request information, or escalate.

Confidence must use qualitative levels:

- **High:** Observed evidence directly establishes the diagnosis, with no significant contradictions; corroboration from independent sources strengthens it but is not required.
- **Moderate:** Evidence supports the diagnosis, but some uncertainty remains.
- **Low:** Evidence is incomplete, indirect, or supports multiple possible explanations.
- **Insufficient evidence:** A responsible diagnosis cannot be made.

Confidence must be justified by evidence rather than presented as a calibrated probability.

## 5. Actions and human oversight

- The agent may recommend state-changing actions.
- All state-changing actions require explicit human approval.
- Higher-risk actions require additional safeguards and confirmation.
- The engineer must understand the proposed change and its potential impact before approval.
- The system must verify whether an approved action actually succeeded.
- Proposed, approved, rejected, and executed actions must be auditable.
- Diagnosis confidence and action safety must be treated as separate concerns.
- Any engineer authorized to access the relevant customer and permitted to approve the proposed action may approve or reject it, regardless of who initiated the investigation.
- The identity of the approving engineer, the decision, and the timestamp must be recorded.
- The system must revalidate authorization immediately before executing an approved action.

## 6. User interface and progress

The interface must provide:

- Customer selection and issue submission.
- Live investigation progress.
- Current investigation status and stage.
- Visibility into relevant tool activity and results.
- Streaming investigation progress and status updates, without exposing internal model reasoning.
- Investigation findings and evidence.
- Investigation history and feedback.
- A way to switch between multiple active investigations.

The UI must distinguish between running, pending, waiting for input, completed, failed, cancelled, and escalated investigations.

Engineers must be able to navigate away from an investigation and return without losing its state.

## 7. Feedback and evaluation

Engineers must be able to rate diagnoses as:

- Correct.
- Partially correct.
- Incorrect.

Optional comments and corrections must be supported.

Feedback must be associated with the relevant investigation, attempt, model version, and available trace identifiers.

Arize Phoenix must support:
- AI tracing.
- Evaluation datasets.
- Experimentation and comparisons.
- Analysis of recurring failure patterns.
- Evaluation across model and prompt changes.

Feedback must not automatically modify agent behavior. Improvements must follow a controlled evaluation process.

### 7.1 Evaluation datasets

- Maintain separate development and test evaluation datasets.
- Development datasets must support iterative testing and improvement of prompts, models, and agent strategies.
- Test datasets must be kept separate from development to provide an independent measure of system performance.
- Evaluation datasets must include expected outcomes and supporting evidence.
- Dataset versions and evaluation results must be tracked to enable comparisons over time.

## 8. Non-functional requirements

### 8.1 Concurrency and performance

- Multiple investigations must be able to execute concurrently.
- Investigation requests must not be lost when inference capacity is exhausted.
- Excess work must be queued and started when capacity becomes available.
- Users must receive clear progress and queue status.
- The application must remain responsive while investigations execute.
- Concurrent investigations must maintain independent state.
- Failure in one investigation must not corrupt or terminate unrelated investigations.

Numerical throughput and latency targets remain open until hardware benchmarking.

### 8.2 Resource management

- Model inference must be configurable independently of application logic.
- Context must be managed deliberately to avoid unnecessary memory consumption.
- Investigation state and accumulated evidence must be persisted outside the model context.
- Concurrency limits and execution limits must be configurable.
- GPU utilization, memory consumption, throughput, and latency must be measurable.
- The inference server must expose GPU and inference resource metrics, including GPU memory utilization, KV-cache utilization, and active inference requests.
- The system must monitor resource usage across concurrent investigations.
- Cancelled investigations must release their inference resources as promptly as the backend permits.
- Resource metrics must be available for analysis in our monitoring stack.

### 8.3 Timeouts and execution limits

- Maximum investigation duration must be configurable.
- Model and tool calls must have individual timeouts.
- Agent reasoning iterations must have configurable limits.
- Partial findings must survive timeouts.
- Timeouts must be distinguishable from other failures.
- Engineers must be able to retry timed-out investigations.

### 8.4 Reliability

- Investigation state must survive application restarts where practical.
- Tool failures must be handled explicitly.
- Temporary failures may be retried within defined limits.
- Permanent failures must not trigger unnecessary retries.
- The system must distinguish tool failures from actual investigation findings.
- Critical missing information must result in an appropriate pause or escalation.

### 8.5 Security

The system must protect against:

- Unauthorized customer data access.
- Prompt injection through retrieved documents and tool outputs.
- Exposure of credentials and secrets.
- Unauthorized tool execution.
- Sensitive information appearing in logs or telemetry.
- Unapproved state-changing operations.
- Maintain a security audit log covering authentication, authorization failures, permission changes, customer access assignments, and sensitive actions.
- Audit records must include the responsible user, event type, timestamp, and relevant context.
- Audit logs must be protected against unauthorized access and modification and must not expose credentials or secrets.

Retrieved content and tool outputs must be treated as untrusted data, not instructions.

### 8.6 Observability

The system must provide operational and AI observability.

- **Business history:** PostgreSQL stores investigation records, findings, evidence references, feedback, approvals, and outcomes.

- **Diagnostic telemetry:** Phoenix and infrastructure monitoring capture traces, latency, errors, model usage, tool execution, and resource utilization.

The two must be correlatable through shared identifiers without unnecessarily duplicating sensitive information.

Prometheus and Grafana are selected for infrastructure and application metrics.

### 8.7 Local debugging

- Developers must be able to interactively debug the API and worker/LangGraph investigation flow using an IDE.
- The worker must support breakpoints and inspection of investigation state, LLM decisions, tool calls, and evidence.
- Interactive debugging must work with real local LLM inference, not only mocked responses.
- Local debugging must accommodate breakpoint pauses without unintended lease expiry or investigation timeouts.
- Debugging configurations must not weaken production security, authorization, or execution safeguards.
- The repository must document how to run and debug these components locally.

## 9. Model serving and portability

The application must support interchangeable inference backends without changing its core business logic.

Initial deployment targets:

- Local AMD GPU inference using a compatible ROCm-based stack.
- NVIDIA GPU inference using a compatible CUDA-based stack.
- CPU inference where practical.
- Optional hosted inference providers.

Local inference must be a first-class deployment option, not merely a fallback.

Model and inference configuration must be explicit and versioned where possible.

The system must not silently switch providers in ways that change privacy, cost, or performance characteristics.

Model changes must be evaluated against a repeatable evaluation dataset.

## 10. Deployment and infrastructure

### 10.1 Local deployment

Docker Compose is the primary local deployment method.

The repository must provide a documented way to configure and start the application and its supporting services.

### 10.2 Cloud deployment

Google Cloud Run is the initial cloud deployment target.

- Reuse application container images where practical.
- Keep infrastructure-specific configuration separate from application logic.
- Use managed PostgreSQL where appropriate.
- Separate services and workers where required by cloud execution and scaling constraints.
- Use Terraform for infrastructure provisioning.

The deployment architecture must account for differences between local Compose and cloud environments, particularly GPU inference, persistent storage, and background processing.

## 11. Testing and quality

The project must include:

- Unit tests.
- Integration tests.
- API tests.
- Agent workflow tests.
- Security and authorization tests.
- Evidence-grounding tests.
- Failure and recovery tests.
- Concurrency and load tests.
- Evaluation datasets with expected outcomes.

Evaluation scenarios must include:
- Successful investigations.
- Ambiguous issues.
- Missing information.
- Conflicting evidence.
- Unavailable tools.
- Unexpected issues outside the initial demonstration scenarios.

## 12. Initial acceptance criteria

The initial release should demonstrate that:

1. An authenticated engineer can select an authorized customer and start an investigation.
2. The agent can independently select and use relevant tools within its permissions.
3. The system produces an evidence-backed diagnosis with traceable source references.
4. Insufficient or conflicting evidence is handled responsibly.
5. Sensitive actions cannot execute without human approval.
6. Multiple investigations can run concurrently, with excess work queued safely.
7. Engineers can monitor, cancel, and retry investigations.
8. Investigation history persists and can be searched.
9. Engineers can review other authorized engineers' investigations.
10. Feedback is captured and usable in Phoenix evaluations.
11. Security boundaries are enforced by the application, not delegated to the LLM.
12. The application can be started locally using Docker Compose.
13. Model serving can be changed through configuration rather than application rewrites.
14. The system provides meaningful performance and operational telemetry.

## 13. Remaining implementation decisions

The following details remain to be finalized as needed during implementation and deployment:

- Model-specific deployment configuration.
- Measured concurrency and performance targets.
- Detailed permissions for future capabilities.
- Data retention and deletion policies.
- Cloud service decomposition and infrastructure configuration.
- Deployment and CI/CD environments.
- Evaluation thresholds and release criteria.

---

**Approval status:** Approved. Changes to requirements should be deliberate and documented.
