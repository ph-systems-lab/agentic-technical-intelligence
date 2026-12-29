# Phoenix trace walkthrough

**Date:** 2026-11-17 · **Code:** local changes included · **Model:**
`RedHatAI/Qwen3-8B-quantized.w4a16` on vLLM 0.33.0 (ROCm), `--reasoning-parser=qwen3` ·
**Phoenix:** `arizephoenix/phoenix:version-21.1.0` from `compose.yaml` · **Data:** synthetic seed
data, customer `DEBUG-1001`, investigations queued with `scripts/debug_investigation.py`.

This records one manual validation run of the tracing against real inference,
PostgreSQL, the MCP server, and one worker. Traces were read in Phoenix through the REST and GraphQL
APIs that its UI uses. The developer guide is [docs/phoenix.md](../phoenix.md).

This run used workflow version 1. Since version 2, there is no `verify_context` step: the
workflow starts at `decide`, and the attempt span has `customer_access.verified`. See
[Workflow version 2 smoke test](#workflow-version-2-smoke-test).

## Scenarios

| Scenario | How | Result |
| --- | --- | --- |
| Successful investigation | "Our nightly integration started getting 401 errors from the API this week." | `completed`, `model_finished`, moderate confidence. Tree: `verify_context` → `decide` (LLM picks `get_api_authentication_diagnostics`) → `collect_evidence` → worker `tool_call` → MCP server `tools/call` and `tool` (`authorized`) in the same trace → `decide` (LLM `finish`) → `diagnose` → `validate_diagnosis` rejected (`high` from one source) → second draft accepted as `moderate`. Reasoning, token counts, and timings were present on every LLM span. |
| Model failure | Worker with `INFERENCE_MODEL` set to a model vLLM does not serve | `failed`, `inference_failed`. The root span is red. The `chat_completion` span is red with `ModelNotAvailableError: model or endpoint not found (status 404)`. |
| Tool authorization failure | Real `InvestigationTools` calls to the running MCP server: a call naming another customer, and a call with a lease token no job holds | Worker: `tool.outcome=rejected` ("names another customer"), not sent. Worker: `credential_rejected`. Server: `tool.authorization=unauthenticated` and `tool.error_code=access_denied`. No credential was recorded. |
| Worker interruption and checkpoint recovery | SIGTERM to the worker during the second decision, then a new worker | One session with two traces. Attempt 1: `canceled`, with the `decide` span red (`InvestigationCanceledError('worker shutdown')`). Attempt 2: `job.attempt=2`, `workflow.resumed=True`, starts at `decide`, collects two more sources, `completed`. |
| Content capture off | `OTEL_CAPTURE_CONTENT=false`, successful scenario | No problem text, customer ID, prompts, responses, reasoning, or tool results in any worker or MCP server span. Content attributes show `__REDACTED__`. Metadata remained: IDs, steps, model, token counts, tool names, outcomes, authorization, and validation verdicts and reasons. |

Phoenix filters such as `investigation.id == '<id>'`, `session.id == '<id>'`,
`attempt.outcome == 'canceled'`, `workflow.resumed == True`, `diagnosis.accepted == False`, and
`tool.authorization == 'unauthenticated'` returned the expected spans.

## Findings and changes

1. **Every attempt looked the same in the trace and session lists.** These lists show the root
   span's name, input, and output. The root span had no input or output, so each row read only
   `investigation_attempt`. **Changed:** the attempt span's input is the problem description,
   masked when content capture is off, and its output is the attempt's outcome. A session now
   reads, for example, "Reports and exports are failing…" → `canceled`, then `completed`.
2. **A misconfigured endpoint dropped every span.** The local `.env` had
   `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:6006/v1/traces`. The exporter appends
   `/v1/traces` to that variable, so Phoenix answered every export with 405, and the only sign was
   an export error in the worker log. **Changed:** the worker and MCP server warn at startup when
   the base endpoint ends with `/v1/traces`, and the README states that the endpoint is a base URL.
3. **Exception tracebacks in status messages (not changed).** The automatic LangGraph spans put
   the full traceback of an exception that leaves a step in the span status, and record it as an
   exception event, whatever `OTEL_CAPTURE_CONTENT` is set to. The attempt span records only the
   exception type. Database errors hide SQL parameters (`hide_parameters=True`), and the
   application's exception messages are written to be safe. This is mainly noise, and the guide
   points to the **Events** tab. Changing it would require post-processing spans before export.
4. **Small, documented oddities (not changed).** Each step adds a `_next_step` routing span, and each
   tool call adds MCP protocol spans (`server/discover`, `tools/list`). Both come from the
   libraries. After a failure stop reason, the `diagnose` step still runs as a no-op with the
   output `completed`.

## Annotations and replay

- **Annotations:** a `HUMAN` annotation added through `POST /v1/span_annotations` to an
  `investigation_attempt` span was stored and returned by
  `GET /v1/projects/agentic-technical-intelligence/span_annotations`. This is the same store the
  UI's **Annotate** panel writes to. The UI steps in the guide were not clicked through in this run.
- **Span Replay:** replay used the playground's `chatCompletion` GraphQL subscription with the
  messages and model of a recorded `chat_completion` span, the OpenAI provider, and a custom base
  URL. From the Compose Phoenix, both `http://127.0.0.1:8002/v1` and
  `http://host.docker.internal:8002/v1` failed with `Connection error.`: the container cannot reach
  vLLM on the host's loopback. A temporary Phoenix on the host network, listening on
  `127.0.0.1:6007`, replayed the request against `http://127.0.0.1:8002/v1` and returned a normal
  diagnosis from Qwen3-8B. With `maxTokens=64`, the answer was empty because Qwen3 spent the
  tokens on reasoning.

## Workflow version 2 smoke test

**Date:** 2026-12-08 · **Model:**
`amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` on vLLM 0.33.0 (ROCm), `--reasoning-parser=gemma4` ·
**Phoenix:** `arizephoenix/phoenix:version-21.1.0` · **Stack:** `scripts/run_local.sh` with one
worker, migration `0019`.

One investigation, started in Chrome as the demo engineer `alice` for `CUST-1001`: "API calls return
401 since the key rotation yesterday". The trace was read through Phoenix's REST API. This was not a
dataset evaluation and does not measure diagnosis quality.

| Check | Result |
| --- | --- |
| Outcome | `completed` on the first attempt, `model_finished`, high confidence, stored with workflow version 2. |
| Activity, live | "Customer access verified" appeared after "Started" and before any evidence, with its time. |
| Activity, finished and reloaded | The milestone appeared once, with the same time. After the reload, "Started" had no time, because the start time of a finished investigation is not stored. |
| Evidence | Three stored records, all from tools: `get_api_authentication_diagnostics`, `get_service_incidents`, and `get_import_diagnostics`. Findings & Evidence listed the same three and no customer verification. |
| Attempt span | `customer_access.verified=True`, `workflow.resumed=False`, `investigation.tool_calls=3`, `investigation.evidence_count=3`. |
| Span tree | One trace of 47 spans, none named `verify_context`. `LangGraph` starts at `decide`, then three `collect_evidence` and `decide` rounds, then `diagnose`. Each MCP server `tool` span has `tool.authorization=authorized`. |
| Citations | The first draft was accepted. It cites only `E1`, the first tool result. |
| Version 1 report | An earlier investigation still loaded. Its stored verification appeared only in Activity, without a time, because version 1 stored none. |

Phoenix's datasets and experiment list, including the
[baseline](pre-redesign-baseline.md) experiments, were the same before and after the run.
