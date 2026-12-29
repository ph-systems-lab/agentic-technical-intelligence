# Local development

This guide covers running the platform locally in detail: the launchers, starting each component by
hand, sign-in and customer access, seed data, inference configuration, the HTTP API, Demo Mode,
and dependency security checks.
The [README](../README.md#quickstart) has the shortest path to a running stack. Tracing, metrics,
and debugging have their own guides: [Phoenix](phoenix.md), [Grafana](grafana.md), and
[debugging and troubleshooting](debugging.md).

Exact defaults live in `.env.example`, `compose.yaml`, and the launcher scripts; this guide explains
them. Everything here is for local development and demos with synthetic data.

## Prerequisites

- [uv](https://docs.astral.sh/uv/), which installs the Python version pinned in `.python-version`.
- [Docker](https://docs.docker.com/get-docker/) with Docker Compose.
- PostgreSQL 17 or later. Compose runs PostgreSQL 18. The worker relies on `transaction_timeout`
  and refuses to start on older servers.
- [Node.js](https://nodejs.org/) with npm, for the frontend: 22.22.2 or later in the 22.x line,
  24.15.0 or later in the 24.x line, or 26.0.0 or later.
- An inference server: one of the GPU options in [LLM inference](#llm-inference), vLLM Metal on an
  Apple Silicon Mac, or an OpenAI-compatible endpoint you run or rent.

## Configure the environment

```bash
uv sync
cp .env.example .env
```

Replace the placeholder password in both `POSTGRES_PASSWORD` and `DATABASE_URL`. The OIDC settings
in `.env.example` point at the local demo provider (see [Local demo sign-in](#local-demo-sign-in)).
`.env` is ignored by Git; never commit it. Commands that use the database read `DATABASE_URL` from
the environment, so pass `--env-file .env` to `uv run` or export the variables in your shell.

## Start with a launcher

### Linux launcher

`scripts/run_local.sh` starts the whole stack in the foreground: PostgreSQL and Keycloak, Phoenix,
Prometheus, Grafana and the GPU metrics exporter, the migrations, the demo and synthetic seed data,
vLLM, the API, the MCP server, the workers, and the frontend. When it prints `Ready`, it opens
<http://localhost:5173>, Phoenix at <http://localhost:6006>, and Grafana at <http://localhost:3000>
in the default browser (`$BROWSER` if set, otherwise when a graphical session is available). Sign
in as `alice` or `ben`.

For a hosted model, follow the [remote inference setup](#remote-inference-linux-and-macos).

The launcher reads these additional settings from `.env`.

| Variable | Default | Description |
| --- | --- | --- |
| `GPU_BACKEND` | required | `rocm` (AMD) or `cuda` (NVIDIA) starts the `vllm-rocm` or `vllm-cuda` Compose service; `INFERENCE_BASE_URL` must then be `http://127.0.0.1:8002/v1`. `none` uses an inference server you run yourself at `INFERENCE_BASE_URL`. |
| `NUM_WORKERS` | `1` | Investigation worker processes. Each runs one investigation at a time. |
| `PHOENIX_ENABLED` | `true` | `false` starts the stack without Phoenix. |
| `MONITORING_ENABLED` | `true` | `false` starts the stack without Prometheus, Grafana, and the GPU exporter. |

It also uses `PHOENIX_PORT` and passes `VLLM_REASONING_PARSER` to vLLM (see
[Model reasoning](phoenix.md#model-reasoning)).

Behavior that affects a start:

- Every step has a time limit. The script exits with a nonzero code if a service, including Phoenix
  when enabled, does not become ready, the vLLM it starts does not serve `INFERENCE_MODEL`, or a
  process or container other than Phoenix stops. If Phoenix stops after it started, the script
  only warns: investigations continue, but their traces are dropped.
- Monitoring is optional. If Prometheus, Grafana, or the GPU exporter for `GPU_BACKEND` does not
  start within 2 minutes in total, including image pulls, the script warns and continues. On a slow
  connection, pull first with `docker compose --profile monitoring --profile gpu-metrics-rocm pull`
  (or `gpu-metrics-cuda`). A monitoring service whose port (3000, 9090, 9100, or 9400) an
  application setting such as `MCP_SERVER_PORT` uses is skipped. Monitoring services already
  running are left as they are, never recreated.
- With `GPU_BACKEND=rocm` or `cuda`, the script checks that the vLLM it started lists
  `INFERENCE_MODEL`, without credentials or your curl configuration (`~/.curlrc`). It stops the
  start if vLLM cannot be reached or does not list the model. Any other HTTP status than `200` skips
  the check with a warning; investigations then fail if the model is not served.
- With `GPU_BACKEND=none`, the script does not contact your inference server. The workers validate
  the inference settings, such as the `INFERENCE_BASE_URL` transport rules, when they start, so an
  invalid setting stops the start. Whether the server is reachable, accepts `INFERENCE_API_KEY`, and
  serves `INFERENCE_MODEL` is verified only by the first investigation, which fails if not.
- If uv cannot read `.env`, for example because a value with spaces is not quoted, the script stops
  without showing uv's message, which can quote `.env` lines, including secrets. Variables exported
  in your shell override `.env`, for the script and the application alike.
- Only one copy runs at a time. It refuses to start if the API (8000), MCP server, or frontend
  (5173) port is in use, for example by a process you started by hand.
- Logs are in `~/.local/state/ati-local/` (`$XDG_STATE_HOME/ati-local/` if set); vLLM's are in
  `docker compose logs vllm-rocm` (or `vllm-cuda`).

`Ctrl+C`, termination, or a failed start stops the processes it started and this project's Compose
services, including ones you started by hand. Of the monitoring services, it stops only the ones it
started. Other containers are not touched. The PostgreSQL, Prometheus, and Grafana volumes, the
Keycloak container, and downloaded models are kept. To debug one component, start the components
by hand instead.

### Apple Silicon launcher

`scripts/run_local_mac.sh` starts the same stack on an Apple Silicon Mac. `INFERENCE_PROVIDER`
selects the inference: `vllm` (the default) runs
[vLLM Metal](https://github.com/vllm-project/vllm-metal) natively instead of a vLLM container,
because Docker cannot use the Metal GPU; `openai_compatible` uses a
[remote endpoint](#remote-inference-linux-and-macos) instead. vLLM Metal was validated with version 0.33.0
and `mlx-community/Qwen3-8B-4bit` on an M4 Max with 36 GB of memory.

For vLLM Metal, once:

1. Run the official vLLM Metal installer. It automatically creates a separate virtual environment
   at `~/.venv-vllm-metal` and installs vLLM Metal into it. You do not need to create or activate
   this environment manually.

   ```bash
   curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
   ```

2. In `.env`, keep `INFERENCE_PROVIDER=vllm` and set an MLX model that vLLM Metal serves. W4A16
   checkpoints are not supported on Metal. `GPU_BACKEND` is not used on macOS.

   ```bash
   INFERENCE_MODEL=mlx-community/Qwen3-8B-4bit
   INFERENCE_BASE_URL=http://127.0.0.1:8002/v1   # a loopback address other than port 8000
   OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006
   ```

3. Start Docker, for example `colima start --memory 4`. 4 GiB is enough for PostgreSQL, Keycloak,
   and Phoenix and leaves memory for the model. Grafana additionally needs host networking; see
   [Grafana on macOS](grafana.md#on-macos).

Then run `scripts/run_local_mac.sh`. Optional environment variables for vLLM Metal:

| Variable | Default | Description |
| --- | --- | --- |
| `VLLM_METAL_VENV` | `~/.venv-vllm-metal` | The vLLM Metal environment. |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.6` | Share of unified memory vLLM may reserve. |
| `VLLM_MAX_MODEL_LEN` | `16384` | Maximum context length. |
| `VLLM_EXTRA_ARGS` | none | Extra `vllm serve` arguments, such as `--reasoning-parser gemma4`. |

Unlike the Linux launcher, it reuses services that are already running, such as PostgreSQL started
by hand or a worker in a debugger, and leaves them running. The first run downloads the model
(about 4.6 GB for Qwen3-8B). Logs, including vLLM's, are in `~/Library/Logs/ati-local/`. `Ctrl+C`,
termination, or a failed start stops the processes and removes the containers it started, keeping
the PostgreSQL and Phoenix volumes. A removed Keycloak container imports the demo realm again on
the next start. GPU metrics are not collected on macOS.

The launcher reads `INFERENCE_PROVIDER` as the application does: through
`uv run --env-file .env`, so an exported variable takes precedence over `.env`. For vLLM Metal, it
reads `INFERENCE_MODEL` and `INFERENCE_BASE_URL` from `.env` only: an exported override of those
reaches the workers but not vLLM Metal, so set them in `.env`.
If uv cannot parse `.env`, the launcher stops without showing uv's message, which can quote the
file; run `uv run --env-file .env true` to see it.

### Remote inference (Linux and macOS)

Both launchers use the same remote inference settings. You can skip local GPU setup and
vLLM installation.

#### Configure OpenAI

Create an [OpenAI API key](https://platform.openai.com/api-keys) and update the existing
settings in your local `.env`. Replace the key placeholder only in that Git-ignored file.
Never commit your key.

```dotenv
GPU_BACKEND=none
INFERENCE_PROVIDER=openai_compatible
INFERENCE_BASE_URL=https://api.openai.com/v1
INFERENCE_MODEL=gpt-6-luna
INFERENCE_API_KEY=replace-with-your-key
```

The Linux launcher uses `GPU_BACKEND=none` to skip local inference. The macOS launcher
ignores that setting. The example uses `gpt-6-luna` from the
[hosted model comparison](validation/local-inference-e2e.md#comparison-hosted-gpt-6-luna).
Set `INFERENCE_MODEL` to the exact ID of a model your account can access.

For another OpenAI-compatible provider, use its API base URL, exact model ID and API key
(if required). The endpoint must support the OpenAI Chat Completions API and follow the
[transport rules](#llm-inference). The model must return the structured JSON decisions and
diagnoses the workflow validates.

**Privacy and cost** — Investigations send customer data to the provider and may incur API
charges. The [diagnosis validator](#diagnosis-validator) uses the same endpoint by default.

#### Start and verify remote inference

- On Linux, run `scripts/run_local.sh`.
- On macOS, run `scripts/run_local_mac.sh`.

Workers validate the settings at startup. If validation fails, the launcher stops and shows
the end of the worker log. Neither launcher contacts the remote endpoint. Once the launcher
prints `Ready`, run a [demo investigation](#ai-investigation) to verify connectivity,
credentials and model access. If it fails, check the worker log.

| Worker log | What to check |
| --- | --- |
| `request rejected (status 401)` | Check the API key. |
| `model or endpoint not found (status 404)` | Check the API base URL and exact model ID. |
| Connection error | Check that the endpoint is reachable from your machine. |

Grafana inference panels show **No data** when using remote inference.

## Start components by hand

Start the components individually when you need to develop, test, or debug them independently.
For a complete local setup with demo sign-in and data, follow the order below.

1. Start PostgreSQL and Phoenix and apply the migrations ([Database and
   migrations](#database-and-migrations)).
2. Start the demo OIDC provider ([Local demo sign-in](#local-demo-sign-in)), or configure your own
   ([OIDC configuration](#oidc-configuration)).
3. Run the seed scripts in the documented order ([Seed data](#seed-data)).
4. Make sure the inference endpoint is serving `INFERENCE_MODEL` ([LLM inference](#llm-inference)).
5. Start the [API](#api), the [MCP server](#mcp-server), one or more [workers](#worker), and the
   [frontend](#frontend), each in its own terminal.

### Database and migrations

```bash
docker compose up -d --wait                        # PostgreSQL and Phoenix
uv run --env-file .env alembic upgrade head
```

Data is kept in the `postgres-data` volume. `docker compose down` stops the services, and
`docker compose down -v` also deletes the data. Other migration commands:

```bash
uv run --env-file .env alembic current             # show the applied revision
uv run --env-file .env alembic history             # list revisions
uv run --env-file .env alembic upgrade head --sql  # print the SQL without running it
uv run --env-file .env alembic downgrade -1        # revert the latest revision
uv run alembic revision -m "describe the change"   # create a new revision
```

### API

```bash
uv run --env-file .env uvicorn agentic_technical_intelligence.api.main:app --reload
curl http://127.0.0.1:8000/health                  # {"status":"ok"}
```

The API listens on <http://127.0.0.1:8000>, with interactive documentation at `/docs`.

The API, worker, and MCP server log to stderr in one format, such as
`2026-11-06 12:00:00,000 INFO [agentic_technical_intelligence.api.main] API started.`. Application
logs include `INFO`; other libraries log only warnings and errors. The API and MCP server replace
every query string with `[redacted]` in HTTP access logs and WebSocket request lines, because
queries can carry authorization codes, credentials, or customer data. A client address that is not
an IP address, which Uvicorn can take from a trusted proxy's `X-Forwarded-For` header, is also
shown as `[redacted]`. WebSocket handshake header lines at `DEBUG`, which would include cookies and
`Authorization`, are dropped. Uvicorn's ASGI scope and message records at `TRACE`
(`--log-level trace`) keep only the message type, method, path, status, similar protocol fields,
and client addresses that are IP addresses; query strings, headers, bodies, forwarded client values
that are not IP addresses, and other content show `[redacted]`. If a custom logging configuration
sets up root handlers, other libraries follow it, while application logs still go to stderr in this
format.

### MCP server

```bash
uv run --env-file .env python -m agentic_technical_intelligence.mcp_server
```

It serves the MCP Streamable HTTP transport at <http://127.0.0.1:8001/mcp>. `MCP_SERVER_HOST` and
`MCP_SERVER_PORT` change the address; the default listens on loopback only. Do not expose it beyond
your machine or the internal network of your deployment. `DATABASE_URL` is required, but the server
connects only when a tool needs it, so `get_health` works while PostgreSQL is down.

Against DNS rebinding, it always validates the `Host` and `Origin` headers: other hosts get `421`,
and browser requests from other origins `403`. If clients use another name, such as a Docker
service name, add it to `MCP_SERVER_ALLOWED_HOSTS` (for example `mcp-server:8001`) for both the
server and the worker.

Its tools are read-only:

| Tool | Returns |
| --- | --- |
| `get_health` | `{"status": "ok"}`, without a credential or the database. |
| `get_customer` | The customer's ID, reference, name, and `customer_since`. |
| `get_api_authentication_diagnostics` | API keys (non-secret `key_prefix`, status, scopes, and creation, expiry, revocation, and last-use times), the last seven days' authentication failures by reason, and the 20 most recent failures. Key values are never stored or returned. |
| `get_import_diagnostics` | Integrations (provider, status, last success and failure), failed or partial imports in the last seven days, and the 20 most recent with reason, error summary, and row counts. Optional `integration_id` or `import_job_id`. Connection settings and credentials are never stored or returned. |
| `get_service_incidents` | Incidents affecting all customers or this one that are ongoing or resolved in the last seven days, newest 20 first, with impact, services, and the five latest updates. Optional `status` or `service`. Other affected customers are never returned; long text is redacted and truncated with ` [truncated]`. |

Customer data tools take the internal `customer_id` and require the running job's lease token as
`Authorization: Bearer <lease-token>`; the token, not the arguments, determines the investigation,
customer, and initiating engineer. Errors start with a code after the SDK's
`Error executing tool <name>: ` prefix: `access_denied`, `not_found`, `invalid_input`, or
`temporarily_unavailable`. [ARCHITECTURE.md](../ARCHITECTURE.md#4-knowledge-sources-and-mcp) owns
the authorization, redaction, and error contracts.

Connect with any MCP client, for example the official Python SDK:

```python
import anyio
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client


async def main() -> None:
    async with Client("http://127.0.0.1:8001/mcp") as client:
        print(await client.call_tool("get_health", {}))

    # Customer data tools need the lease token of a running job.
    headers = {"Authorization": "Bearer <lease-token>"}
    async with (
        httpx2.AsyncClient(headers=headers) as http_client,
        Client(
            streamable_http_client("http://127.0.0.1:8001/mcp", http_client=http_client)
        ) as client,
    ):
        print(await client.call_tool("get_customer", {"customer_id": "<customer-id>"}))


anyio.run(main)
```

`Ctrl+C` or SIGTERM shuts it down cleanly, exit code `0`. A missing `DATABASE_URL`, invalid port,
or port in use logs the error and exits with code `1`.

### Worker

With the database migrated, the MCP server running, and [inference](#llm-inference) configured:

```bash
uv run --env-file .env python -m agentic_technical_intelligence.worker
```

`MCP_SERVER_URL` defaults to `http://127.0.0.1:8001/mcp`. Because tool calls carry a credential,
it must use HTTPS except for loopback hosts and hosts in `MCP_SERVER_ALLOWED_HOSTS`; plain HTTP
connects only to loopback or private addresses, checked once and connected to directly, ignoring
proxy variables. `WORKER_METRICS_PORT` serves the worker's Prometheus metrics on `127.0.0.1`.

Workers check every limit below at startup and refuse to start if one is invalid. The application
enforces all but `INVESTIGATION_MAX_ASSESSMENT_SECONDS` before every model decision and keeps their
counters in checkpointed state, so a recovered job keeps the remaining budget. The assessment limit
sets a deadline, checkpointed when evidence collection stops, for everything after it; a recovered
job keeps that deadline.

| Variable | Default | Description |
| --- | --- | --- |
| `INVESTIGATION_MAX_STEPS` | `8` | LLM decisions per investigation, including rejected ones. |
| `INVESTIGATION_MAX_TOOL_CALLS` | `5` | Tool calls per investigation. |
| `INVESTIGATION_MAX_DURATION_SECONDS` | `600` | Evidence collection time from the first start, including recoveries. Calls running at the deadline are stopped. The assessment continues under its own limit. |
| `INVESTIGATION_MAX_ASSESSMENT_SECONDS` | `600` | Wall-clock time from the end of evidence collection for the diagnosis and its validation: corrections, validator retries, the revision, and revalidation share it, and time spent waiting for recovery counts. No model request starts after it, and each is cut off at it. Changing the setting does not change the deadline of an investigation that already stopped. It is an upper bound, not a guarantee that every step fits. |
| `INVESTIGATION_MAX_CONTEXT_TOKENS` | `6000` | Estimated prompt tokens per decision, at least `3000`, at three characters per token. Keep it at most about half the model's context window, which must also fit the response, including thinking. |

An investigation also stops after two consecutive tool calls that add no new evidence, and fails
after two consecutive rejected decisions or any inference failure. Logs record each step, tool,
rejection, and stop reason, never prompts, model responses, or problem descriptions.

`Ctrl+C` or SIGTERM cancels the running job cooperatively and exits with code `0`. An LLM request
or tool call in progress is interrupted within about 0.1 seconds, so vLLM aborts generation. The
canceled job is recovered from its last checkpoint after its 30-second lease expires; a killed
worker's job is recovered the same way. Startup fails with code `1`, before claiming any job, if
`DATABASE_URL` or `INFERENCE_MODEL` is missing, `MCP_SERVER_URL` would send credentials over plain
HTTP to another host, a setting is invalid, PostgreSQL is unreachable, or the server is older than
PostgreSQL 17. If the startup database check does not finish within 10 seconds, the worker exits
with code `1` after logging `Checking PostgreSQL (timeout: 10 seconds).`

### Frontend

```bash
cd frontend
npm ci
npm run dev
```

Open <http://localhost:5173>. The development server forwards `/api` to the API at
<http://127.0.0.1:8000> with the prefix removed (`ATI_API_URL` changes the address), and rewrites
the path of the API's login state cookie from `/auth` to `/api/auth`, so the browser keeps one
origin. Another deployment must serve the frontend and API on one origin in the same way. Its
reverse proxy must also rewrite that cookie's path, or every sign-in fails. It must also keep query
strings, `Location` response headers, and `Referer` out of its request logs, which would otherwise
record authorization codes, OAuth state, and nonces. See the
[verified Caddy settings](validation/oidc-real-provider-smoke-test.md#deployment-requirements-found)
for both. Every
page except `/login` requires a session. `npm run build` writes the production bundle to
`frontend/dist/`, and `npm run preview` serves it.

## Upgrading to an incompatible workflow

Workflow checkpoints record a workflow version and are not migrated. When a worker finds a
checkpoint of another version, it fails that investigation and logs `Investigation checkpoint is
incompatible with this workflow version` instead of resuming it. The checkpoint and stored evidence
are kept. This affects every unfinished investigation with a checkpoint, whatever its job's status,
including one whose workflow finished but whose result was not committed yet: its diagnosis would
never be published. Finished investigations, and unfinished ones without a checkpoint, are not
affected.

The current workflow is version 7. Checkpoints of versions 3 to 6 are incompatible with it, including
those of the discontinued redesign (versions 4 to 6). Databases created by those versions are at
the same migration revision, so switching needs no schema change, only the drain or
reset below for unfinished investigations.

Never run old and new workers at the same time, because each fails the other's checkpoints. Before
upgrading, either drain or reset.

**Drain**, which keeps all data:

1. Stop creating investigations, and keep the old workers and the MCP server running. SIGTERM does
   not drain a worker: it cancels execution and leaves the job for recovery.
2. Wait until this query returns no rows. The old workers recover jobs left by a stopped or crashed
   worker after their leases expire, and commit workflows that had already finished.

   ```sql
   SELECT i.id, i.status, j.status AS job_status, j.lease_expires_at
   FROM investigations.investigations i
   LEFT JOIN investigations.jobs j ON j.investigation_id = i.id
   WHERE i.status NOT IN ('completed', 'failed')
     AND EXISTS (SELECT 1 FROM investigations.checkpoints c WHERE c.thread_id = i.id::text);
   ```

   If a row remains although the old workers are idle, its job cannot be claimed. Resolve it before
   upgrading; do not assume that a job that is not `running` has no checkpoint.
3. Stop the old workers, then run the query again. If a worker had just claimed another job, start
   the old workers again and repeat from step 2.
4. Stop the old API and MCP server, update the code, run
   `uv run --env-file .env alembic upgrade head`, and start the new processes.

**Reset development state**, which deletes all investigations and other application data. Stop the
API, MCP server, and workers, but not PostgreSQL: the reset runs inside its container, so it must be
running. The first command starts it if needed. Then recreate only the application database:

```bash
docker compose up -d --wait postgres
docker compose exec postgres sh -c 'dropdb --force -U "$POSTGRES_USER" "$POSTGRES_DB" && createdb -U "$POSTGRES_USER" "$POSTGRES_DB"'
uv run --env-file .env alembic upgrade head
```

Then [seed the data](#seed-data) again. Do not use `docker compose down -v` for this: it also deletes
the Phoenix volume, with all traces, experiments, and the
[evaluation baseline](validation/pre-redesign-baseline.md).

## Authentication and customer access

### OIDC configuration

Engineers sign in with an OpenID Connect provider, such as Keycloak, Microsoft Entra ID, or Google.
The API is a Backend-for-Frontend: it runs the authorization code flow with PKCE as a confidential
client and gives the browser only an opaque `HttpOnly` session cookie. Provider tokens never reach
the browser and are not stored.

Register the API as a confidential client with the redirect URI
`http://localhost:5173/api/auth/callback` (or your deployment's), then set `OIDC_ISSUER`,
`OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET`, and `OIDC_REDIRECT_URI`. `OIDC_ISSUER` must exactly match
the provider's issuer; metadata is read from `<OIDC_ISSUER>/.well-known/openid-configuration`. The
issuer, redirect URI, and provider endpoints must use HTTPS. `OIDC_ALLOW_LOOPBACK_HTTP=true` allows
plain HTTP to loopback addresses for local development only; never enable it in production. The API
does not follow redirects from the provider.

| Endpoint | Description |
| --- | --- |
| `GET /auth/login` | Redirects the browser to the provider. |
| `GET /auth/callback` | Completes sign-in and sets the `ati_session` cookie. |
| `GET /auth/me` | Returns the signed-in engineer and the session's CSRF token. |
| `POST /auth/logout` | Ends the session, if any, and returns the provider logout URL, if any. |

- After sign-in, the API redirects to `POST_LOGIN_REDIRECT_PATH` (`/` in `.env.example`; default
  `/auth/me`). On failure it redirects to `LOGIN_ERROR_REDIRECT_PATH`, or returns `401`; the reason
  is only logged. Engineers are identified by issuer and subject, and an engineer record is created
  at first sign-in.
- Sessions are stored in PostgreSQL and expire after `SESSION_LIFETIME_SECONDS` (default eight
  hours). Cookies are `Secure` unless `SESSION_COOKIE_SECURE=false`, for local HTTP only.
- Logout also ends the provider session through RP-Initiated Logout when
  `OIDC_POST_LOGOUT_REDIRECT_URI` is set and registered and the provider advertises an
  `end_session_endpoint`. No `id_token_hint` is sent, so the provider may ask for confirmation.
  Otherwise only the application session ends, and the login page says so. `POST /auth/logout`
  also returns the provider logout URL without a valid session, changing nothing, so the login page
  can offer **Sign out of your identity provider** after expiry.
- `/customers`, `/investigations`, and `/demo` endpoints require a session (`401` without one).
  Requests other than `GET`, `HEAD`, and `OPTIONS` must send the CSRF token in `X-CSRF-Token`
  (`403` without it). `/health` and `/metrics` need no session.

### Customer access

Engineers can access only customers explicitly assigned to them, and only while they hold the
`support_engineer` role. `admin` and `demo_operator` alone grant no customer access. Access is
checked on every request and again by the worker and MCP server, so removing an assignment or role
takes effect immediately. New engineers have no roles or assignments.

There is no management interface yet, so grant access with `psql`, by the engineer's internal UUID,
never by email or display name:

1. Have the engineer sign in once so their record exists.
2. Find the UUID by issuer and subject (also shown as `engineer.id` in `GET /auth/me`):

   ```sql
   SELECT id, email, display_name, last_login_at FROM identity.engineers
   WHERE oidc_issuer = '<oidc-issuer>' AND oidc_subject = '<oidc-subject>';
   ```

3. Grant the role and assignment:

   ```sql
   INSERT INTO customers.customers (id, reference, name)
   VALUES (gen_random_uuid(), 'CUST-1001', 'Example Analytics Ltd');
   INSERT INTO identity.engineer_roles (engineer_id, role)
   VALUES ('<engineer-uuid>', 'support_engineer');
   INSERT INTO identity.customer_access_assignments (engineer_id, customer_id)
   SELECT '<engineer-uuid>', id FROM customers.customers WHERE reference = 'CUST-1001';
   ```

Delete the row from `identity.customer_access_assignments` or `identity.engineer_roles` to revoke
access.

### Authentication audit events

`audit.authentication_events` records logins, logouts, and CSRF rejections. Each row holds
an event ID, event type, outcome, timestamp, a fixed reason for failures, and, when known, the
engineer's and session's internal IDs. Audit rows exclude tokens, authorization codes, OAuth
state, nonces, PKCE verifiers, CSRF tokens, provider error text, and email addresses. Failure
reasons are `provider_unavailable`,
`provider_error`, `missing_callback_parameters`, `state_mismatch`, `login_request_invalid`,
`code_exchange_failed`, and `storage_unavailable` for logins, `storage_unavailable` for logouts,
and `csrf_token_invalid` for CSRF validation. API logs can provide additional context.

- A successful sign-in is recorded with its session; if the event cannot be stored, sign-in fails.
- Failed sign-ins, logouts, and CSRF rejections are recorded on a best effort basis: if the event
  cannot be stored, for example while PostgreSQL is unavailable, the response is unchanged, the
  event is lost, and the API logs `Authentication audit event not recorded`. A successful logout
  commits session revocation before auditing. If revocation fails, the API returns 503 and
  attempts to record a logout failure.
- Requests with a missing, unknown, or expired session cookie, and logouts without a session, are
  not recorded.

Operators with authorized database access query the table with `psql`. Replace
`<engineer-uuid>` with the engineer's internal UUID before running the second query.

```sql
-- Recent events
SELECT occurred_at, event_type, outcome, reason, engineer_id, session_id
FROM audit.authentication_events ORDER BY occurred_at DESC LIMIT 50;

-- One engineer's events, by internal UUID
SELECT occurred_at, event_type, outcome, reason, session_id
FROM audit.authentication_events WHERE engineer_id = '<engineer-uuid>' ORDER BY occurred_at DESC;

-- Failures by reason in the last day
SELECT event_type, reason, count(*) FROM audit.authentication_events
WHERE outcome = 'failure' AND occurred_at > now() - interval '1 day'
GROUP BY event_type, reason ORDER BY count(*) DESC;
```

Limitations, to resolve before any production deployment:

- **Protection is not tamper-proof.** A trigger rejects `UPDATE`, `DELETE`, and `TRUNCATE` on the
  table, which stops changes through the application and accidental edits. The application
  connects as the database role that owns the table, so that role, or anyone with its credentials,
  can read all events, disable or drop the trigger, and change history. Downgrading below
  revision `0018` deletes the table. Separate database roles are needed to protect the records.
- **No retention policy.** Events are kept indefinitely and never pruned. Deleting rows requires
  disabling or dropping the trigger. `docker compose down -v` deletes the events with the rest
  of the local data. A retention and deletion policy must be defined before production.
- **No rate limiting.** Anyone who can reach `/auth/login` or `/auth/callback` can add failed
  sign-in events without limit.

### Local demo sign-in

Compose can run a Keycloak provider with fictional engineers. Its realm,
`demo/keycloak/ati-demo-realm.json`, contains a public client secret and fixed passwords, so never
use it, or the `.env.example` OIDC values, outside your machine.

| Username | Password | Engineer | Customers from `seed_demo_engineers.py` |
| --- | --- | --- | --- |
| `alice` | `alice-demo` | Alice Moreau | `CUST-1001`, `CUST-1002` |
| `ben` | `ben-demo` | Ben Okafor | `CUST-1003` |

```bash
docker compose --profile demo up -d --wait
uv run --env-file .env alembic upgrade head
uv run --env-file .env python scripts/seed_demo_engineers.py
```

Keycloak listens on <http://localhost:8080> and keeps its data only in its container; the realm is
imported again whenever the container is recreated. After changing the realm file, run
`docker compose --profile demo up -d --wait --force-recreate keycloak`. The seed script matches the
engineers by issuer and subject, so their access exists before the first sign-in, and running it
again restores the assignments above. Logging out also ends the Keycloak session after a
confirmation. The realm asks for the password at every sign-in; use a private window to compare two
engineers side by side.

## Seed data

All seed scripts refuse any database destination that is not on this machine, before writing
anything: every host and address that libpq could try must be a loopback address or a Unix socket
directory. That includes failover lists, `host` and `hostaddr` query parameters, `PGHOST` when the
URL names no host, and `PGHOSTADDR` when it names no `hostaddr`, even if it names `localhost`:
libpq then connects to that address instead. Connection services (`service` or `PGSERVICE`) are
refused. Each new connection's actual target is checked again before use. The scripts can be
rerun without duplicates. Apart
from one exception, they never change records they did not create: `seed_demo_engineers.py` resets
the roles and customer assignments of the managed demo accounts, `alice` and `ben`, so it removes any
assignment granted to them by hand. Times are relative to when they run. The launchers run them in
this order on every start, and stop if one fails:

```bash
uv run --env-file .env python scripts/seed_demo_engineers.py
uv run --env-file .env python scripts/seed_api_authentication.py
uv run --env-file .env python scripts/seed_import_diagnostics.py
uv run --env-file .env python scripts/seed_service_incidents.py
uv run --env-file .env python scripts/seed_synthetic.py
```

With a VPN that blocks host-to-container traffic, run them from the container in
[Troubleshooting](debugging.md#cannot-connect-to-postgresql-while-a-vpn-is-active).

### Demo engineers

`seed_demo_engineers.py` creates the demo customers and resets `alice`'s and `ben`'s roles and
assignments; `alice` is also a `demo_operator`. It also stores two completed investigations with
fixed IDs and no job for the [customer isolation demonstration](#customer-isolation). It never
changes an existing investigation: it stops, changing nothing, if one with a prepared ID differs in
any identifying field or has a job.

### Diagnostic seed data

These scripts write data only for the synthetic customers that already exist, `CUST-1001` and
`DEBUG-1001` (the [debug investigation](debugging.md) customer), and exit with code `1`, writing
nothing, if neither exists.

- `seed_api_authentication.py` (`api_management` schema): a revoked key a nightly import still
  uses, an expired key, a key missing a required scope, unknown-key and missing-credential
  requests, and a failure older than the lookback. Reasons: `missing_credentials`, `unknown_key`,
  `revoked_key`, `expired_key`, `insufficient_scope`.
- `seed_import_diagnostics.py` (`api_management` schema): a nightly SFTP import failing after a
  column rename, a disconnected CRM integration failing to authenticate, a paused integration, an
  upload with rejected rows, a running import, and an old failure. Reasons: `invalid_file`,
  `schema_mismatch`, `validation_errors`, `source_authentication_failed`, `source_unavailable`,
  `timeout`, `internal_error`.
- `seed_service_incidents.py` (`incidents` schema): `INC-9001` to `INC-9004`, a dashboard incident
  linked to each existing synthetic customer (`identified`), delayed scheduled reports for all
  customers (`monitoring`), API authentication errors resolved three days ago, and an import outage
  resolved before the lookback.

### Synthetic operational dataset

`seed_synthetic.py` loads `data/synthetic/`: customers `CUST-2001` to `CUST-2011` with months of
history and eleven investigation scenarios (see the
[dataset contract](../data/synthetic/README.md)). It adds access for the demo engineers (`alice`:
all eleven; `ben`: `CUST-2003`, `CUST-2005`, `CUST-2007`, `CUST-2009`, `CUST-2011`) without removing
assignments. Because `seed_demo_engineers.py` resets assignments, run `seed_synthetic.py` after it.
It refuses to write anything if a customer or incident with one of its references exists but was
not created by it. Records older than the tools' seven-day lookbacks are stored too. The expected
answers in `data/synthetic/ground_truth/` are never loaded into the database.

## LLM inference

Each deployment uses one explicitly configured provider and model, with no automatic fallback:

- `vllm` (default): a [vLLM](https://docs.vllm.ai) server's OpenAI-compatible API. The application
  has no hardware-specific logic; choose the vLLM build for your hardware and configure
  quantization and speculative decoding on the server.
- `openai_compatible`: another server implementing the OpenAI chat completions API, such as a
  hosted provider. `INFERENCE_BASE_URL` is required.

Prompts carry customer data, so `INFERENCE_BASE_URL` must use HTTPS. Plain HTTP is allowed only for
loopback hosts and hosts in `INFERENCE_ALLOWED_HTTP_HOSTS` (such as `vllm:8000`), and only if every
resolved address is loopback or private; the request then goes to that checked address. Inference
requests ignore proxy variables and do not follow redirects.

| Variable | Default | Description |
| --- | --- | --- |
| `INFERENCE_PROVIDER` | `vllm` | `vllm` or `openai_compatible`. |
| `INFERENCE_BASE_URL` | `http://127.0.0.1:8000/v1` for `vllm` | The API base URL. Locally use port 8002, because the API uses 8000. |
| `INFERENCE_MODEL` | required | The model name exactly as the server serves it. |
| `INFERENCE_API_KEY` | unset | Sent as a bearer token. Never logged. |
| `INFERENCE_ALLOWED_HTTP_HOSTS` | unset | Comma-separated `host` or `host:port` entries that may use plain HTTP. |
| `INFERENCE_TIMEOUT_SECONDS` | `120` | Maximum request duration, including connecting. |
| `INFERENCE_TEMPERATURE`, `INFERENCE_TOP_P`, `INFERENCE_MAX_TOKENS` | unset | Unset uses the server's defaults. |
| `INFERENCE_THINKING` | unset | `true` or `false` sets vLLM's `enable_thinking` chat template argument. Unset or empty preserves the request payload and inherits the served configuration. `vllm` only. See [Model reasoning](phoenix.md#model-reasoning). |

For local vLLM, `INFERENCE_MODEL` must exactly match a name in
`curl http://127.0.0.1:8002/v1/models`; otherwise
every investigation fails with `ModelNotAvailableError`. vLLM serves a model under its Hugging Face
ID unless started with `--served-model-name`. Restart the worker after changing either setting.
Logs record the provider, model, duration, token counts, and failure reasons, never prompts,
responses, error bodies, or the key.

### Diagnosis validator

The semantic validator asks a model whether the collected evidence supports a candidate diagnosis.
Every diagnosis a model writes is validated before it is published; see
[Diagnosis validation](../ARCHITECTURE.md#diagnosis-validation). Workers check its settings at
startup and refuse to start if any is invalid; see below.

By default it uses the primary `INFERENCE_*` settings, except for its token limits and timeout. Each
`VALIDATOR_*` variable overrides one; an empty variable counts as unset.

| Variable | Default | Description |
| --- | --- | --- |
| `VALIDATOR_PROVIDER` | primary | `vllm` or `openai_compatible`. |
| `VALIDATOR_BASE_URL` | primary | Must use HTTPS, like `INFERENCE_BASE_URL`. No query or fragment. |
| `VALIDATOR_MODEL` | primary | Required for another provider or endpoint. |
| `VALIDATOR_API_KEY` | primary, same endpoint only | Printable ASCII. Never logged. |
| `VALIDATOR_ALLOWED_HTTP_HOSTS` | unset | Plain HTTP hosts of another endpoint. The primary endpoint keeps `INFERENCE_ALLOWED_HTTP_HOSTS`. |
| `VALIDATOR_TEMPERATURE`, `VALIDATOR_TOP_P`, `VALIDATOR_THINKING` | primary, same endpoint only | As for the primary settings. |
| `VALIDATOR_TIMEOUT_SECONDS` | `300` | Seconds per request, including connecting. Never inherited: a full response allowance took about 97 seconds on a local GPU, and longer with other investigations running. |
| `VALIDATOR_MAX_TOKENS` | `8192` | The response allowance, including reasoning. Never inherited. |
| `VALIDATOR_MAX_INPUT_TOKENS` | `8000` | The largest estimated request, including instructions. Never inherited. |
| `VALIDATOR_CONTEXT_WINDOW_TOKENS` | `16384` | The context window the model is served with. Must fit the two limits above together. |

**Another endpoint is isolated.** If the provider differs, or the base URL differs in anything but a
trailing slash, even only its path, the validator inherits nothing but the provider name.
`INFERENCE_API_KEY` is never sent to it. Unset sampling settings then have the defaults of unset
primary settings.

The input size is estimated at two bytes per token. A request that does not fit is never shortened:
the validation fails. Failures such as an unavailable model or an invalid setting are reported
separately from verdicts, and at most one is retried, only if it may be temporary or the response
was malformed. `output_limit` means that the model reached its token limit, often while reasoning;
it is not retried. Raise `VALIDATOR_MAX_TOKENS`, within the context window.

Workers check these settings at startup, with the primary ones, and refuse to start if any is
invalid, such as limits that do not fit the context window or another endpoint without a model.

#### Upgrading validator token limits

The defaults changed from 4096 response and 12000 input tokens to 8192 and 8000, and the timeout is
no longer inherited from `INFERENCE_TIMEOUT_SECONDS`. Unset limits take the new defaults, so a
setting that fit before can now fail with the other default. With
`VALIDATOR_MAX_INPUT_TOKENS=12000` and `VALIDATOR_MAX_TOKENS` empty, the two need 20,192 tokens of a
16,384-token window, and workers refuse to start:

```text
Worker startup failed: VALIDATOR_MAX_INPUT_TOKENS (12000) plus VALIDATOR_MAX_TOKENS (8192) must not exceed VALIDATOR_CONTEXT_WINDOW_TOKENS (16384).
```

Set both limits explicitly so they fit together, then start the workers again:

- **New defaults (recommended):** empty both, or set `VALIDATOR_MAX_INPUT_TOKENS=8000` and
  `VALIDATOR_MAX_TOKENS=8192`. Reasoning models then rarely run out of tokens, at the cost of less
  room for evidence.
- **Keep the old budget:** set `VALIDATOR_MAX_TOKENS=4096` with `VALIDATOR_MAX_INPUT_TOKENS=12000`.
  Gemma 4 with thinking exceeded 4096 tokens on a hard case, which fails the validation as
  `output_limit`.
- **A larger window:** only if the validator's model is served with one, set
  `VALIDATOR_CONTEXT_WINDOW_TOKENS` to it, for example `24576` for 12000 plus 8192. The `vllm-rocm`
  and `vllm-cuda` services use 16384.

To keep the old timeout, set `VALIDATOR_TIMEOUT_SECONDS` to the value of `INFERENCE_TIMEOUT_SECONDS`.

### vLLM in Compose

`compose.yaml` has a service per GPU platform: `vllm-rocm` (validated on a Radeon AI PRO R9700) and
`vllm-cuda` (validated on a 12 GB GeForce RTX 5070), both vLLM 0.33.0. Set the model and endpoint
in `.env`, then start the service. Compose reads `INFERENCE_MODEL` and `VLLM_REASONING_PARSER` from
`.env` for the vLLM command; the container receives no other `.env` variables. Models are stored in
`~/vllm-models`, and the first start downloads the model:

```bash
INFERENCE_MODEL=RedHatAI/Qwen3-8B-quantized.w4a16
INFERENCE_BASE_URL=http://127.0.0.1:8002/v1
```

```bash
# AMD ROCm; RENDER_GID is the host's render group, which may access the GPU
RENDER_GID="$(getent group render | cut -d: -f3)" \
  docker compose up -d --wait --wait-timeout 900 vllm-rocm

# NVIDIA CUDA; needs the NVIDIA Container Toolkit
docker compose up -d --wait --wait-timeout 900 vllm-cuda
```

Set `RENDER_GID` whenever you start or recreate `vllm-rocm`; otherwise the container gets the
image's own `render` group, whose ID may differ. The Linux launcher sets it. Follow progress with
`docker compose logs -f vllm-rocm` and stop with `docker compose stop vllm-rocm` (or `vllm-cuda`).
Run the start command again after changing `INFERENCE_MODEL`.

Hardware notes:

- **R9700 (gfx1201):** W4A16 checkpoints worked best; the 8B model generates about 105 tokens/s,
  while a tested AWQ checkpoint was about seven times slower on a generic kernel. GPTQ and FP8 were
  not validated. With several GPUs, change `HIP_VISIBLE_DEVICES` in `compose.yaml` (it uses GPU 0).
- **RTX 5070 (12 GB, also driving the desktop):** `vllm-cuda` uses
  `--gpu-memory-utilization 0.86` and a 16k context, reserving about 9.9 GiB with room for one 16k
  request at a time; keep `NUM_WORKERS=1`. At 0.85 the KV cache is about 10 MiB too small; from
  0.88 vLLM refuses to start whenever the desktop uses more than about 1 GB. On `Free memory on
  device ... is less than desired GPU memory utilization`, close GPU-heavy applications or lower the
  value; on `KV cache is needed, which is larger than the available KV cache memory`, raise it or
  lower `--max-model-len`. Larger models, other GPUs, and higher concurrency were not tested.

## HTTP API

Interactive documentation is at <http://127.0.0.1:8000/docs>. From the command line, copy the
`ati_session` cookie from your browser and read the CSRF token from `GET /auth/me`:

```bash
curl -b "ati_session=<session-cookie>" "http://127.0.0.1:8000/auth/me"

curl -i -X POST "http://127.0.0.1:8000/investigations" \
  -b "ati_session=<session-cookie>" -H "X-CSRF-Token: <csrf-token>" \
  -H "Content-Type: application/json" \
  -d '{"customer_reference": "CUST-1001", "problem_description": "Nightly CSV import fails."}'

curl -b "ati_session=<session-cookie>" "http://127.0.0.1:8000/investigations/<id>"
curl -N -b "ati_session=<session-cookie>" "http://127.0.0.1:8000/investigations/<id>/events"
```

- `POST /investigations` returns `201` with a `pending` investigation and queues its job in the same
  transaction. Invalid bodies return `422`; an unassigned or unknown customer returns `403`.
- `GET /investigations/<id>` returns `404` alike for unknown and inaccessible investigations. A
  completed investigation has a `result` and a `diagnosis`: `confidence` (`high`, `moderate`, `low`,
  or `insufficient_evidence`, never a probability), `root_cause` with supporting evidence IDs,
  `verified_facts`, `hypotheses`, `limitations`, `next_steps`, `escalation`, and
  `supporting_evidence` with a summary derived from the stored, redacted result (counts, statuses,
  and identifiers only). `validation_outcome`, separate from confidence, is the result of
  semantic diagnosis validation: `accepted`, `unavailable` (shown without validation), or
  `not_required` on a completed investigation, `unsuccessful` on a failed one, and `null` otherwise,
  including investigations finished before semantic validation. The `result` of an `unavailable`
  diagnosis begins with `Not validated: semantic validation was unavailable.`
- `GET /customers` lists accessible customers (`q` searches; `limit` up to 100).
  `GET /investigations` lists investigations of accessible customers, newest first, filtered by
  `customer_reference`, `status`, or `mine=true`, paged with `limit` and `offset`.
- `GET /investigations/<id>/events` streams server-sent `evidence`, `activity`, `status`, and `end`
  events from persisted state. `activity` events (`id`, `kind`, `created_at`) mark workflow phases
  that produce no evidence, such as `diagnosis_started` or `review_started`; clients ignore kinds
  they do not know. Reconnect with `Last-Event-ID`, or `?last_event_id=` for a new stream, to
  receive only later evidence; an ID that is not this investigation's evidence replays all
  evidence. Every stream sends all activity once, without an event ID, so activity never moves the
  evidence cursor; recognize activity already received by its `id`. Intermediate status changes are
  not replayed. `status` and
  `end` events, like `GET /investigations/<id>`, include `customer_access_verified_at`: when a worker
  first confirmed the initiating engineer's access to the customer, or `null`. It records that check,
  not current authorization. The session and customer access are rechecked about every second; if
  either ends, the stream closes.

- `GET /investigations/<id>/feedback` returns the engineer's own rating of a completed
  investigation (`rating`, `created_at`, `updated_at`), or `null` if they have not rated it.
  `PUT /investigations/<id>/feedback` with `{"rating": "correct"}`, `"partially_correct"`, or
  `"incorrect"` creates or replaces it; any other field returns `422`. Both return `404` for unknown
  and inaccessible investigations and `409` for investigations that are not completed. Saved ratings
  are published to Phoenix when `PHOENIX_BASE_URL` is set; see
  [Engineer accuracy ratings](phoenix.md#engineer-accuracy-ratings), which also covers exporting
  ratings for evaluation curation with `scripts/export_feedback.py`.

[ARCHITECTURE.md](../ARCHITECTURE.md) owns the diagnosis validation rules and the stream contract.

## Demo Mode

Demo Mode runs instructional walkthroughs over the real application with synthetic data. It is off
unless `DEMO_MODE_ENABLED=true`, and the API refuses to start with it unless
`APP_ENVIRONMENT=development` (unset means `production`). Only engineers with the `demo_operator`
role may use it; the API checks this on every `/demo` request (`403` for others, and `404` for
every authenticated request while disabled; requests without a valid session get `401`). The role grants no customer access. The access rules are recorded in
[ADR-007](adr/ADR-007-authentication-authorization-human-approval.md).

To enable it:

1. Set `APP_ENVIRONMENT=development` and `DEMO_MODE_ENABLED=true` in `.env`.
2. Apply migrations and run `seed_demo_engineers.py` and `seed_synthetic.py`, which make `alice` a
   demo operator and assign the demo customers; the launchers do this on every start.
3. Restart the API **and the workers**: workers honor interruption requests only when they run
   with Demo Mode enabled. Sign in as `alice` and open **Demo mode**, or call
   `GET /api/demo/access`.

To make another engineer a demo operator, grant the role as in [Customer access](#customer-access)
with `'demo_operator'`.

Each **Run demonstration** rechecks Demo Mode access, starts an ordinary investigation through
`POST /investigations` where needed, and opens its normal detail page with a `?tour=` parameter.
The parameter grants nothing: the tour appears only after a fresh access check. Closing or skipping
a tour, including with Escape, only removes the parameter and never changes the investigation.

### AI investigation

Starts the prepared `CUST-2010` problem (scenario `SYN-IMPORT-003`), which asks about both import
failures and a suspected platform outage, and explains the live run in four steps: Activity,
Evidence collection, Diagnosis, and Findings & Evidence. Each step waits until what it describes
exists. Nothing about the result is prepared: the tools called, the confidence, and whether a root
cause is established or escalation is recommended can differ between runs.

### Worker recovery

Starts the same prepared problem as the AI investigation with `?tour=worker-recovery`. Once the
stream reports an observed diagnostic tool result (not an unavailable tool), the page asks the API to interrupt the worker once, then polls the recovery phase every two seconds. The
tour shows only phases the API reports: interruption acknowledged, lease expiry (up to 30 seconds)
and reclaim, and `recovered` or `recovery_failed`. The page rereads stored state before requesting,
so reloads and other tabs follow the same interruption. If no worker acknowledges within 30
seconds, check that the workers run with Demo Mode enabled.

- `POST /demo/worker-recovery/<id>/interruption` returns `202`; `409` when the investigation is not
  running under an active lease, has no stored evidence, or was already interrupted; `404` for
  investigations the operator did not start or cannot access.
- `GET /demo/worker-recovery/<id>` returns a phase from persisted state: `requested`,
  `not_interrupted`, `interrupted`, `reclaimed`, `recovered`, or `recovery_failed`; see
  [ARCHITECTURE.md](../ARCHITECTURE.md#roles-and-authorization).

Workers are shared, so the interrupted worker keeps running other jobs; only the investigation's
current attempt stops.

### SSE reconnection

Starts the same prepared problem as the AI investigation, which usually needs several tools. After
the first diagnostic evidence arrives, the page closes only its own event stream, polls
`GET /demo/sse-replay/<id>?after=<last evidence ID>` for the count of evidence stored since, and
reopens the stream with `?last_event_id=` once it is positive, the investigation finishes, or two
minutes pass. The probe answers only for investigations the operator started and can still access (`404` otherwise) and
returns `422` when `after` is not the investigation's evidence, so it never counts from the
beginning instead of the cursor. The missed evidence counts as recovered only if the replay delivers at least the
confirmed count, all of it new and in order; otherwise the tour says so and offers **Try again**.
The worker, the investigation, and other viewers are unaffected.

### Customer isolation

**Send requests** sends two ordinary `GET /investigations/<id>` requests with the operator's own
session: one for a prepared `CUST-1001` investigation (assigned to `alice`) and one for a prepared
`CUST-1003` investigation (assigned only to `ben`). The page has no input. It reports the expected
outcome only for `200` with the requested investigation and `404` for the other; `403`, errors,
timeouts (10 seconds), or any `2xx` for the restricted request are reported as unexpected. The
requests are authorized like any other, from customer assignments; Demo Mode only shows the page.

A `404` alone does not prove the investigation exists, because the API answers alike for missing and
inaccessible investigations. To confirm it, sign in as `ben` and open
`/api/investigations/b1f08512-636b-4b59-88f1-cbc70e702dd6`, which returns `200`. The browser still
receives the restricted response body, visible in its network tools; the page uses only the status.

## Dependency security

```bash
uv run python scripts/audit_dependencies.py python
uv run python scripts/audit_dependencies.py npm
uv export --locked --no-default-groups --format cyclonedx1.5 --output-file backend-sbom.cdx.json
(cd frontend && npm ci && npm run sbom)   # writes frontend/frontend-sbom.cdx.json
```

The Python audit covers every package in `uv.lock`, across all dependency groups and platforms,
and fails on any known vulnerability. The npm audit covers every package in
`frontend/package-lock.json`, including development dependencies, and fails on advisories of
`moderate` severity or higher; `low` and `info` advisories are only reported. It needs access to
the npm registry. Both fail if the audit cannot be completed or does not cover every locked
package. `.github/workflows/supply-chain.yml` runs both on pull requests, weekly, and on demand.

**Known advisories outside the audit.** LangGraph and LangSmith depend on `meteorjson` 3.13.0, a
temporary fork of `orjson`. As of 2026-12-17, three medium advisories affect it
(GHSA-qqhf-38q8-r27p, GHSA-qrww-563p-hxwh, and GHSA-42ff-wvjr-wm4m), and `pip-audit` does not report
them. No reachable vulnerable path was identified in the current configuration and tested
workloads. Upgrade when a fixed release is available; the fork's maintenance ends on 2027-05-31.

Keep LangSmith tracing disabled. It would send investigation content to a third party, and the
application does not enforce this in code. Phoenix is the supported tracing backend.

To accept a vulnerability, add it to `scripts/pip_audit_exceptions.txt` or
`scripts/npm_audit_exceptions.txt` in a reviewed pull request, following the format in the file.
Each exception needs a justification and a review-by date at most 90 days ahead, after which the
check fails again. Every finding an exception suppresses is still printed.

The SBOMs list the runtime dependencies; the frontend SBOM also includes type-only packages that
npm counts as production because runtime packages declare them as optional peers. These checks
cover application dependencies only, not the Python interpreter, Node.js, Docker images, operating
system packages, or the other services in `compose.yaml`.
