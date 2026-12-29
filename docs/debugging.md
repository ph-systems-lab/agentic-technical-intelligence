# Debugging and troubleshooting

This guide covers IDE debugging of the API and worker, debug-only settings and cleanup, and
[troubleshooting](#troubleshooting) of common local problems. The repository includes shared run/debug configurations for the API and the worker:

| IDE | File | Configurations |
| --- | --- | --- |
| VS Code (Python Debugger extension) | `.vscode/launch.json` | `Worker (debug)`, `API (debug)` |
| PyCharm | `.idea/runConfigurations/*.xml` | `Worker (debug)`, `API (debug)` |

Both IDEs run the same modules with the project's `.venv` interpreter, read your `.env`, and add
the same development-only settings. Nothing needs to be typed or edited per session. The MCP
server is not debugged; run it normally.

## Setup

Once:

1. [Configure the environment](local-development.md#configure-the-environment) and run `uv sync`,
   so `.venv` exists.
2. Configure [LLM inference](local-development.md#llm-inference) in `.env`: set `INFERENCE_MODEL` to
   exactly the model vLLM serves, and `INFERENCE_BASE_URL=http://127.0.0.1:8002/v1`. vLLM must use
   port 8002 because `API (debug)` uses 8000.

For each worker debug session, have PostgreSQL, the MCP server, and the configured inference
endpoint running before you queue an investigation. Start PostgreSQL and apply the migrations.
Run the MCP server in its own terminal.

```bash
docker compose up -d --wait                                            # PostgreSQL
uv run --env-file .env alembic upgrade head
uv run --env-file .env python -m agentic_technical_intelligence.mcp_server
```

The IDE leaves inference startup to you. For local vLLM on Linux, follow the startup commands in
[vLLM in Compose](local-development.md#vllm-in-compose). If you use an existing inference server,
check that the configured endpoint is reachable and serves `INFERENCE_MODEL` before queuing a job.

If a VPN blocks connections from the host to Docker containers, the API and worker cannot reach
PostgreSQL from the IDE, and the container workaround in
[Troubleshooting](#cannot-connect-to-postgresql-while-a-vpn-is-active) does not help for them.
Allow Docker's bridge subnets in the VPN instead, or disconnect it.

### Seed the debug customer's data

Seed all the diagnostic data before you debug. Without it, the diagnostic tools find no records for
`DEBUG-1001`, so the investigation has no evidence to diagnose the default problem from. Skip
seeding only to test how the agent handles a customer without data.

Keep the worker stopped while you seed. The seed scripts skip customers that do not exist, so
the first time, or after `--cleanup`, create `DEBUG-1001` first. This also queues your first
investigation:

```bash
uv run --env-file .env python scripts/debug_investigation.py
```

Then seed all three diagnostic sources:

```bash
uv run --env-file .env python scripts/seed_api_authentication.py
uv run --env-file .env python scripts/seed_import_diagnostics.py
uv run --env-file .env python scripts/seed_service_incidents.py
```

If the worker was already running, it may have investigated before the data existed. Ignore that
result and queue another investigation.

- `seed_api_authentication.py` seeds API keys and authentication failures for
  `get_api_authentication_diagnostics`.
- `seed_import_diagnostics.py` seeds integrations and import jobs for `get_import_diagnostics`,
  including the failing nightly SFTP import that matches the default debug problem.
- `seed_service_incidents.py` seeds service incidents for `get_service_incidents`: incidents that
  affect all customers, and a dashboard incident linked to `DEBUG-1001` and `CUST-1001`.

Seeded times are relative to when the scripts run, and the tools look back seven days, so rerun the
three seed scripts if the data is more than a few days old. Reruns create no duplicates. See
[Diagnostic seed data](local-development.md#diagnostic-seed-data) for the seeded scenarios.

`seed_synthetic.py` is not needed here: it seeds the `CUST-2001` to `CUST-2011` evaluation
customers, not `DEBUG-1001`.

### Start the worker

Start `Worker (debug)` from the IDE's Run and Debug view (VS Code) or the run configuration
selector (PyCharm). If you queued an investigation to create `DEBUG-1001`, the worker claims
that job within a second. Otherwise, queue an investigation as shown below.

`API (debug)` is needed only to debug the API, which requires an OIDC provider to sign in.

### Queue an investigation without signing in

Worker debugging needs only a queued investigation, not a signed-in engineer. Queue one with the
development-only script:

```bash
uv run --env-file .env python scripts/debug_investigation.py # default: "Nightly CSV import fails for this customer."
uv run --env-file .env python scripts/debug_investigation.py --problem "Exports time out."
```

Each run queues one investigation and logs its `investigation_id`. The script creates, once, a
local debug engineer with the `support_engineer` role, assigned to the customer `DEBUG-1001`, and
starts the investigation as that engineer through the same customer access check and job queue as
the API. The worker and MCP server then authorize it like any other investigation.

The script is not part of the application package, refuses any database destination that is not on
this machine (see [Seed data](local-development.md#seed-data)), and changes no authentication or
authorization code. The debug
engineer's OIDC issuer, `urn:ati:local-debug`, is not an HTTPS URL, so no sign-in can authenticate
as it.

### While paused at a breakpoint

PostgreSQL, the MCP server, and vLLM keep running while a breakpoint pauses the Python process.
Their own timers continue, which is why the worker needs the settings below.

## Development-only worker settings

By default, both IDEs suspend all threads at a breakpoint, including the worker's lease
heartbeat. `Worker (debug)` therefore sets:

| Variable | Debug value | Normal value | Why |
| --- | --- | --- | --- |
| `WORKER_DEBUG_LEASE_DURATION_SECONDS` | `1800` | unset (30-second lease) | A paused worker keeps its job's lease, so the MCP server still accepts its credential and no worker reclaims the job. |
| `INVESTIGATION_MAX_DURATION_SECONDS` | `3600` | `600` | Paused time counts toward the investigation's duration budget. |

`WORKER_DEBUG_LEASE_DURATION_SECONDS` only lengthens leases: values below 30 seconds are rejected,
and the worker logs a warning at startup whenever it is set. Lease-token fencing, customer
authorization, tool permissions, and cancellation work exactly as in production; the longer lease
only delays recovery of a job whose worker stopped. Never set it outside local debugging. It is
deliberately not in `.env.example`.

Pauses longer than 30 minutes can still expire the lease. After resuming, the heartbeat renews it
if no other worker reclaimed the job; but a tool call made before that renewal is rejected by the
MCP server, and the worker then leaves the job to recovery, claims it again on its next poll, and
resumes from the last checkpoint. Run only one worker while debugging.

## Where to break

| To inspect | Breakpoint |
| --- | --- |
| Job claiming, leases, and fencing | `investigations/job_queue.py`, `claim_next_job`; inspect the claimed job's `lease_token` and `lease_expires_at` |
| Job claiming and authorization | `investigations/processing.py`, `process_next_job`, after `claim_next_job` |
| Prompt before inference | `investigations/workflow.py`, `decide`, at `response = run_until_canceled(...)`; inspect `messages` and `state` |
| Model response and selected tool | `decide`, at `decision = parse_decision(...)`; inspect `response.content`, then step over to see `decision` |
| Argument validation | `investigations/tool_execution.py`, `validate_tool_call` |
| MCP request and response | `InvestigationTools.execute`, at and after `self.transport.call_tool(...)`; inspect `arguments` and `result` |
| Evidence updates | `workflow.py`, `collect_evidence`, at its `return`; inspect `evidence` and `is_new` |
| Checkpoints | `investigations/checkpoints.py`, the first line of `LeaseFencedCheckpointSaver.put` and `put_writes` |
| Completion or termination | `workflow.py`, `_stop` and `diagnose`; `processing.py`, `_complete_if_owned` and `_fail_rejected_if_owned` |
| Diagnosis and its validation | `workflow.py`, `diagnose` and `_validate_diagnosis`; inspect the model's draft `content` and, on rejection, `exc.reason` |
| API request handling | `investigations/api.py`, `create_investigation` and `get_investigation`; `identity/dependencies.py`, `require_session` |

With a real model, pausing at both `decide` breakpoints lets you step through the actual vLLM
response. Avoid long pauses where a timer is already running:

- Inside an in-flight inference request or MCP call (the provider and transport coroutines): the
  request still times out after `INFERENCE_TIMEOUT_SECONDS` or 30 seconds respectively, measured
  across the pause. Break before and after the call instead.
- Inside a checkpoint transaction (after `_require_lease()`): PostgreSQL ends it after a sixth of
  the lease, about 5 minutes with the debug lease.

The debugger shows in-memory values that logs never contain, such as prompts, model responses,
lease tokens, and the inference API key. Do not copy them into issues, chats, or logs.

For repeatable debugging without vLLM, debug the workflow unit tests (for example
`tests/test_workflow.py`), which use the scripted models in `tests/model_fakes.py`.

## Cleanup

Stop the debug sessions and return to the normal commands in
[local development](local-development.md); the debug settings exist
only in the IDE configurations, so `.env` needs no change.

To delete everything the debug script created (the debug engineer, the `DEBUG-1001` customer, and
its investigations, jobs, checkpoints, and seeded API authentication, integration, and import
data, and its links to seeded incidents), stop the worker first, then run:

```bash
uv run --env-file .env python scripts/debug_investigation.py --cleanup
```

**Warning:** `--cleanup` deletes all debug investigations for `DEBUG-1001`,
including those from previous debugging sessions, not just the current session.

Cleanup deletes only the records the seed scripts wrote: API keys and authentication failures from
`seed_api_authentication.py`, integrations and import jobs from `seed_import_diagnostics.py`, and
`DEBUG-1001`'s links to incidents from `seed_service_incidents.py`. The seeded incidents themselves
are not the customer's and are kept. If `DEBUG-1001` has other such records, such as records or
incident links you created by hand, cleanup deletes nothing, says how many it found, and exits with
code `1`; delete them yourself, then run it again.

If you stopped the debugger while the worker was running a job, that job stays `running` until its
30-minute debug lease expires. To recover it immediately, expire its lease in your local database
by running this shell command from the repository root (it runs `psql` inside the PostgreSQL
container, so it also works while a VPN blocks the host):

```bash
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "UPDATE investigations.jobs SET lease_expires_at = now() WHERE status = '\''running'\'';"'
```

It prints `UPDATE` followed by the number of jobs released; `UPDATE 0` means none was stuck. The
next worker to poll claims the job and resumes from its last checkpoint.

When you are done, stop PostgreSQL with `docker compose down`, which keeps your data, or
`docker compose down -v`, which also deletes it; after `down -v`, run the migrations again before
the next session.

To recover from an incompatible workflow version after an upgrade, see
[Upgrading to an incompatible workflow](local-development.md#upgrading-to-an-incompatible-workflow).

## Troubleshooting

### Cannot connect to PostgreSQL while a VPN is active

Some VPN firewalls block connections from the host to Docker containers.
PostgreSQL reports healthy in `docker compose ps`, but `alembic` or `pytest` fails with
`connection timeout expired`, and the launchers report that migrations did not finish in time.

Without disconnecting the VPN, run migrations, seed scripts, and tests from a temporary container
that shares the PostgreSQL container's network, so `localhost:5432` in `.env` reaches the database
directly:

```bash
docker compose up -d --wait
docker run --rm \
  --network "container:$(docker compose ps -q postgres)" \
  --env-file .env \
  -e UV_PROJECT_ENVIRONMENT=/tmp/venv \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD":/app:ro -w /app \
  ghcr.io/astral-sh/uv:0.12.3-python3.13-trixie-slim \
  sh -c 'uv sync --locked -q &&
         uv run --locked alembic upgrade head &&
         uv run --locked pytest -p no:cacheprovider'
```

Run this from the repository root. The project is mounted read-only and the container is removed
afterward, so the local `.venv` and working tree are not modified. Credentials come from your local
`.env`. Inside the shared network the database listens on port 5432, so keep port `5432` in
`DATABASE_URL` even if you change `POSTGRES_PORT`. For a seed script, make
`uv run --locked python scripts/<script>.py` the last command.

Alternatively, allow Docker's bridge subnets (by default within
`172.16.0.0/12`) in your VPN settings. Host processes such as the launchers, the IDE
configurations, and the Phoenix check need this or a disconnected VPN.

### Port already in use

The API uses 8000, the MCP server 8001, the frontend 5173, and local vLLM 8002. The Linux launcher
refuses to start if the API, MCP server, or frontend port is in use, for example by a process started
by hand, and fails if port 8002 is used by something other than this project's vLLM service (set
`GPU_BACKEND=none` to use that server). Monitoring services whose port an application setting uses
are skipped. The macOS launcher instead reuses this project's services that are already running.
