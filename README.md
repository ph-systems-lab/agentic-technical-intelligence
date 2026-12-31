# Agentic Technical Intelligence Platform

An AI agent that investigates technical support problems: it chooses diagnostic tools, collects
evidence across systems, and produces a diagnosis whose every citation is checked by the application.

The project explores what it takes to make an agentic system dependable: durable execution,
authorization the model cannot bypass, local-first inference, end-to-end observability, and
evaluation that reports negative results too. It is an independent engineering project on synthetic
data, built to run locally.

At its core is a custom, domain-specific, model-agnostic **agent harness**. It builds the model's
context, authorizes and executes tool calls, enforces budgets and stopping conditions, validates
diagnoses, and recovers interrupted work. The broader platform adds the API, web interface,
identity, knowledge sources, inference serving, and observability.

The harness does not require a frontier model. A
[documented local run](docs/validation/local-inference-e2e.md) used Qwen3-8B on a single GPU,
with mixed diagnosis quality. See the [agent harness overview](ARCHITECTURE.md#3-agent-architecture)
for how it works.

## Preview

> **These images show an earlier version** (workflow version 1). The interface and workflow have
> since changed, for example by adding semantic diagnosis review. Updated captures will follow.

<p align="center">
  <img src="docs/images/investigation.gif" alt="A live investigation: the agent collects incident, authentication, and import evidence, then reaches a high-confidence diagnosis backed by three verified findings" width="1000">
  <br>
  <em>A live investigation, from problem to cited diagnosis (earlier version), running locally on
  Qwen3-8B on an AMD Radeon AI PRO R9700. The wait is sped up 2×.</em>
</p>

<table>
  <tr>
    <th width="50%">Diagnosis</th>
    <th width="50%">Findings and evidence</th>
  </tr>
  <tr>
    <td><a href="docs/images/investigation-overview.png"><img src="docs/images/investigation-overview.png" alt="Completed investigation showing the diagnosis, confidence, and cited evidence" width="100%"></a></td>
    <td><a href="docs/images/investigation-findings.png"><img src="docs/images/investigation-findings.png" alt="Verified findings and hypotheses, each linked to evidence collected through MCP tools" width="100%"></a></td>
  </tr>
  <tr>
    <th width="50%">Phoenix trace</th>
    <th width="50%">Investigation operations</th>
  </tr>
  <tr>
    <td><a href="docs/images/phoenix.png"><img src="docs/images/phoenix.png" alt="Phoenix trace of one investigation attempt, from LLM decisions and model reasoning to MCP tool calls" width="100%"></a></td>
    <td><a href="docs/images/grafana-investigations.png"><img src="docs/images/grafana-investigations.png" alt="Grafana Investigation operations dashboard under concurrent load" width="100%"></a></td>
  </tr>
  <tr>
    <th width="50%">Inference and GPU</th>
    <th width="50%">Demo Mode: worker recovery</th>
  </tr>
  <tr>
    <td><a href="docs/images/grafana-inference.png"><img src="docs/images/grafana-inference.png" alt="Grafana Inference and GPU dashboard under concurrent load" width="100%"></a></td>
    <td><a href="docs/images/demo-mode.png"><img src="docs/images/demo-mode.png" alt="Guided Demo Mode tour explaining how a second attempt reclaims the job after the lease expires and resumes from the stored checkpoint" width="100%"></a></td>
  </tr>
</table>

## Engineering highlights

- **Bounded agent loop.** A LangGraph workflow lets the model choose the next MCP tool or finish.
  The application validates each choice and enforces step, tool-call, duration, and context budgets.
- **Checked diagnoses.** Every citation must resolve to evidence stored for this investigation, and
  a root cause must cite an observed tool result. A separately configurable validator model then
  reviews the diagnosis and can ask for one revision. If the validator is unavailable, the result is
  normally published as not validated.
- **Durable execution.** PostgreSQL holds the job queue, with leases, heartbeats, and lease-token
  fencing. Another worker reclaims a crashed worker's job and resumes it from its checkpoint.
  Execution is at least once: work not yet persisted may run again.
- **Authorization outside the model.** OIDC sign-in with server-side sessions and CSRF protection.
  Customer access is checked at the API, in the worker, and on every MCP tool call. The model cannot
  choose the customer, and inaccessible records look the same as missing ones.
- **Live progress with replay.** Server-sent events resume from `Last-Event-ID` after a disconnect
  and recheck access while open.
- **Provider-independent inference.** Any OpenAI-compatible endpoint, with no silent fallback. Local
  vLLM is validated on AMD ROCm, NVIDIA CUDA, and Apple Silicon.
- **Observability.** OpenTelemetry traces in Arize Phoenix link each attempt's LLM and tool calls.
  Prometheus and Grafana show queue, worker, inference, and GPU metrics.
- **Data protection.** Application-managed credentials stay out of prompts, logs, and traces.
  Redaction of tool results is best-effort defense in depth, so diagnostic data must not contain
  secrets.

## Architecture

The API, worker, and MCP server are separate processes of one modular monolith. Locally, Docker
Compose runs the infrastructure, and the application processes run on the host.

```mermaid
flowchart LR
    Browser["Browser<br/>React frontend"]
    IdP["OIDC provider<br/>(Keycloak locally)"]
    API["API / BFF<br/>FastAPI"]
    DB[("PostgreSQL<br/>jobs, investigations, evidence,<br/>checkpoints, domain schemas")]
    Worker["Worker<br/>LangGraph agent"]
    MCP["MCP server<br/>read-only diagnostic tools"]
    LLM["Inference server<br/>vLLM or OpenAI-compatible"]
    Phoenix["Arize Phoenix"]
    Prom["Prometheus"]
    Grafana["Grafana"]

    Browser <-->|REST and SSE| API
    Browser -.->|sign-in| IdP
    API <-->|code flow with PKCE| IdP
    API <-->|investigations, jobs,<br/>sessions| DB
    DB <-->|claim, lease, checkpoints,<br/>evidence| Worker
    Worker <-->|tool calls with<br/>lease token| MCP
    MCP -->|customer-scoped queries| DB
    Worker <-->|chat completions| LLM
    Worker -.->|OTLP traces| Phoenix
    MCP -.->|OTLP traces| Phoenix
    Prom -.->|scrape| API
    Prom -.->|scrape| Worker
    Prom -.->|scrape| LLM
    Prom --> Grafana
```

The API creates an investigation and its job in one transaction. A worker claims the job under a
lease and runs the workflow. Each step is checkpointed under the lease fence, and evidence is
committed atomically with the checkpoint writes that record it. The API streams evidence and
status to the browser from the database.

[ARCHITECTURE.md](ARCHITECTURE.md) describes the target design, with sequence
diagrams and security contracts, and marks what is not implemented yet.

### Key decisions

- **[Modular monolith](docs/adr/ADR-001-modular-monolith-api-worker.md)** with separate API, worker,
  and MCP processes: clear boundaries without the cost of microservices.
- **[PostgreSQL as job queue and system of record](docs/adr/ADR-002-postgresql-backed-job-queue-and-persistence.md)**:
  jobs, state, and evidence stay transactionally consistent, with no separate broker.
- **[Purpose-specific MCP tools](docs/adr/ADR-004-mcp-for-knowledge-access.md)**: a narrow, authorized
  interface instead of arbitrary queries.
- **[Authorization in application code](docs/adr/ADR-007-authentication-authorization-human-approval.md)**:
  security never depends on LLM instructions.

The [decision records](docs/adr/) cover the rest, including LangGraph, inference, and observability.

## Evaluation

The evaluation runner sends versioned synthetic scenarios through the real worker and inference
provider, then records separate deterministic checks and LLM judgments in Phoenix. The largest
comparison tested whether a hypothesis-driven redesign beat the simpler evidence-driven workflow:

| 33 investigations per workflow | Evidence-driven | Hypothesis-driven | Hypothesis-driven, no formulation step |
| --- | --- | --- | --- |
| Completed with an accepted diagnosis | 26 | 20 | 20 |
| Root cause judged correct | 6 | 10 | 5 |
| Root cause judged correct or partially correct | 20 | 15 | 14 |

*Historical results: 11 synthetic scenarios, 3 runs each, Gemma 4 26B-A4B (4-bit) with thinking
disabled. Root causes are as judged by one LLM, before a documented manual correction. The
evidence-driven column is workflow version 3. The current version 7 has the same steps but has only
had a six-case smoke test, so these are not measurements of the current implementation.*

The redesign completed fewer investigations and used more tokens. It named the correct root cause
more often, but had no more diagnoses that were both correct and supported by evidence, so it was
discontinued. See the [validation index](docs/validation/README.md) for every experiment, including
negative findings.

### Evaluation limitations

- **Small, curated data.** There are 11 fictional scenarios in three categories: API authentication,
  data imports, and service incidents. They were written with knowledge of the tools and earlier
  agent failures, and do not represent the variety of real support cases.
- **Scenario reuse.** Six scenarios guided development. The other five were held out at first, but
  the architecture comparison used both sets, so none is now a strictly unseen test.
- **Limited statistics.** Most configurations ran once per scenario, and the comparison above ran
  three times. Sampling was unseeded, and one investigation is 3 percentage points of 33, or about
  17 of six. Small differences are within run-to-run variation, and no result is statistically
  conclusive.
- **Imperfect LLM judges.** Judgments were not systematically checked against human review, and the
  reports document inconsistent ratings. In the earliest runs, a model judged its own diagnoses.
- **Unproven semantic validation.** The validator rejected all four planted errors in fixed test
  cases, but accepted every diagnosis it reviewed in the evaluated workflows, including ones judged
  incorrect.

**Useful for:** finding regressions and large differences on these scenarios, exposing failure modes
such as overconfidence, and checking citations, customer isolation, and recovery end to end.

**Not evidence of:** accuracy on real support cases, production readiness, a general ranking of
models or architectures, or calibrated confidence.

## Demo Mode

Guided tours over the real application, using synthetic data and never canned results:

- **AI investigation:** follows a live investigation from evidence to diagnosis.
- **Worker recovery:** interrupts the worker, then resumes from the checkpoint after the lease expires.
- **SSE reconnection:** drops the event stream and verifies that missed evidence is replayed.
- **Customer isolation:** requests an assigned and an unassigned customer's investigation, showing
  `200` and `404`.

Demo Mode is off by default, works only with `APP_ENVIRONMENT=development`, and requires the
`demo_operator` role. See [setup and walkthroughs](docs/local-development.md#demo-mode).

## Technology stack

| Area | Technologies |
| --- | --- |
| Backend | Python 3.13, FastAPI and Uvicorn, SQLAlchemy and psycopg, Alembic, PyJWT |
| Agent and tools | LangGraph with the PostgreSQL checkpoint saver, MCP Python SDK (Streamable HTTP) |
| Data | PostgreSQL 17+ (18 in Compose) |
| Frontend | React, TypeScript, Vite, Tailwind CSS, React Router; REST and server-sent events |
| Inference | OpenAI-compatible chat completions; vLLM (ROCm, CUDA) in Compose, vLLM Metal on macOS |
| Observability | OpenTelemetry with OpenInference, Arize Phoenix, Prometheus, Grafana, node_exporter (AMD GPU), DCGM exporter (NVIDIA GPU) |
| Local infrastructure | Docker Compose, Keycloak (demo OIDC provider) |
| Development tooling | uv, Ruff, Pyrefly, pytest and pytest-xdist, ESLint, Prettier, Vitest, Testing Library, GitHub Actions |
| Supply-chain security | pip-audit, npm audit, CycloneDX SBOMs (uv, cyclonedx-npm) |

## Quickstart

You need uv, Docker with Compose, and Node.js 22.22.2+, 24.15.0+, or 26+. You also need a supported
GPU, an Apple Silicon Mac, or an inference endpoint. Then:

```bash
uv sync
cp .env.example .env    # replace the placeholder password in POSTGRES_PASSWORD and DATABASE_URL
```

Set `APP_ENVIRONMENT=development` and `DEMO_MODE_ENABLED=true` in `.env` to include Demo Mode. Then
choose one path:

**Linux with an AMD or NVIDIA GPU.** In `.env`, set `GPU_BACKEND=rocm` or `cuda` and keep
`INFERENCE_BASE_URL=http://127.0.0.1:8002/v1`. The default model,
`RedHatAI/Qwen3-8B-quantized.w4a16`, is validated on a Radeon AI PRO R9700 and a 12 GB RTX 5070.

```bash
scripts/run_local.sh
```

**Apple Silicon Mac with vLLM Metal.** Install [vLLM Metal](https://github.com/vllm-project/vllm-metal)
once. In `.env`, set an MLX model and keep the loopback endpoint:

```bash
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
# .env: INFERENCE_MODEL=mlx-community/Qwen3-8B-4bit
#       INFERENCE_BASE_URL=http://127.0.0.1:8002/v1
scripts/run_local_mac.sh
```

**Remote inference (Linux and macOS).** No local GPU or vLLM installation is required.
Follow the [remote inference setup](docs/local-development.md#remote-inference-linux-and-macos)
to configure OpenAI or another OpenAI-compatible endpoint. Then run `scripts/run_local.sh`
on Linux or `scripts/run_local_mac.sh` on macOS.

Each launcher runs the migrations and seed scripts. When it prints `Ready`, it opens the frontend
at <http://localhost:5173>, Phoenix at <http://localhost:6006>, and Grafana at
<http://localhost:3000>. Sign in as `alice` / `alice-demo` or `ben` / `ben-demo`. These fictional
accounts have public credentials: use them only on your own machine. `Ctrl+C` stops the stack and keeps the data.

To try an investigation, choose customer `CUST-2001` and describe a problem such as "Our production
warehouse export started returning HTTP 401 over the last few days." Launcher settings, manual
startup, and hardware notes are in [docs/local-development.md](docs/local-development.md).

## Testing and quality checks

```bash
uv sync --locked
uv run ruff format --check .
uv run ruff check .
uv run pyrefly check
uv run --env-file .env pytest -n auto      # integration tests need PostgreSQL running
```

Integration tests are marked `integration`. Each migration test uses its own temporary database. If
`DATABASE_URL` is not set, integration tests are skipped locally but fail in CI. Run only unit tests
with `uv run pytest -m "not integration"`.

```bash
cd frontend
npm ci
npm run format:check && npm run lint && npm run typecheck && npm test && npm run build
```

GitHub Actions runs both sets on pull requests and pushes to `main`. A separate workflow scans
dependencies for known vulnerabilities and publishes CycloneDX SBOMs, on pull requests and weekly
([details](docs/local-development.md#dependency-security)).

## Documentation

| Document | Purpose |
| --- | --- |
| [Architecture](ARCHITECTURE.md) and [decision records](docs/adr/) | Design, security contracts, and trade-offs |
| [Validation index](docs/validation/README.md) | Experiments, outcomes, and smoke tests |
| [Local development](docs/local-development.md) | Setup, configuration, API usage, and Demo Mode |
| [Debugging](docs/debugging.md), [Phoenix](docs/phoenix.md), [Grafana](docs/grafana.md) | Troubleshooting, tracing, and metrics |
| [Synthetic dataset](data/synthetic/README.md) | Scenarios, ground truth, and evaluation limits |
| [Project brief](PROJECT_BRIEF.md) and [requirements](docs/requirements/SOFTWARE_REQUIREMENTS_SPECIFICATION.md) | Vision, scope, and target requirements |
| [UI style guide](docs/ui/STYLE_GUIDE.md) | Frontend conventions and wireframes |
| [AGENTS.md](AGENTS.md) | Engineering rules for AI-assisted development |

## Project status

**Implemented (v0.1.0):** the capabilities described above, including four read-only diagnostic
tools, the web interface, Demo Mode, engineer accuracy feedback, evaluation experiments, and local
launchers for Linux and Apple Silicon.

**Not implemented:** human approval and state-changing actions, engineer-initiated cancellation,
engineer input during an investigation, escalation workflows (a diagnosis can only recommend
escalation), and cloud deployment.

**Direction, not yet built:**

1. Stronger independent validation of diagnoses.
2. Validator-driven reinvestigation when evidence is insufficient.
3. Human-in-the-loop investigations.
4. Platform-level multi-agent orchestration.

**Known limitations:** diagnosis quality depends on the model, and overconfidence is common in the
recorded evaluations. The platform is for local development, evaluation, and demonstration. Do not
expose it publicly: the demo credentials are public and the API's `/metrics` endpoint is
unauthenticated.

## Usage terms

This repository is publicly viewable, but no general license to reuse, modify, or redistribute the code
is granted. This is subject to applicable law, GitHub's Terms of Service, and the existing licenses
of third-party components.
