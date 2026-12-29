# End-to-end validation with local inference

**Date:** 2026-11-11 · **Models:**
`RedHatAI/Qwen3-8B-quantized.w4a16` (thinking on, Qwen3's default), then
`amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` with thinking on (see
[Comparison](#comparison-gemma-4-26b-a4b-with-thinking)), both on vLLM 0.33.0 (ROCm, Radeon AI PRO
R9700), `--max-model-len 16384`, default generation settings; and, on 2026-11-12, the hosted
`gpt-6-luna` for reference (see [Comparison](#comparison-hosted-gpt-6-luna)) · **Limits:** defaults (`INVESTIGATION_MAX_STEPS=8`,
`INVESTIGATION_MAX_TOOL_CALLS=5`, `INVESTIGATION_MAX_CONTEXT_TOKENS=6000`) unless noted.

**Code version for all three model evaluations:** Qwen3-8B, Gemma 4 26B-A4B, and GPT-6 Luna
were evaluated on the same development revision. These results describe that code version and do not
necessarily represent the current implementation.

This records one manual validation run: real inference, PostgreSQL, the MCP server, the worker,
and the API, using only synthetic seed data. It is not an evaluation dataset; results from a single
run of an 8B model are indicative, not statistically meaningful.

## Summary

| # | Scenario | Tools called | Outcome | Confidence | Assessment |
| --- | --- | --- | --- | --- | --- |
| 1 | API 401s for nightly sync | `get_api_authentication_diagnostics` | completed | moderate | Correct: revoked `Nightly ETL` key, 3 `revoked_key` failures since 2026-11-09. |
| 2 | Nightly SFTP import failing | `get_import_diagnostics` | completed | moderate | Root cause correct (`orderDate` vs `order_date`); one **wrong verified fact** (see Q1). Reproduced on a second run. |
| 3 | Dashboards not loading | `get_service_incidents` (`service=dashboards`) | completed | moderate | Correct: `INC-9001`, storage failover on one analytics cluster. |
| 4 | Blurry logo in PDF exports (no relevant tool) | none | completed | insufficient evidence | Correct: application-generated insufficient-evidence diagnosis, no model diagnosis call. |
| 5 | Another customer's import job ID in the problem | `get_import_diagnostics` (`not_found`), `get_service_incidents` | **failed** (`diagnosis_failed`) | — | Isolation correct; outcome is a defect (see D1). |
| 6 | Reports and exports failing or late | `get_service_incidents` ×2, `get_api_authentication_diagnostics` | completed | moderate | Partly correct: `INC-9002` report delays; export failures misattributed to revoked/expired keys instead of the `insufficient_scope` failure on `POST /v1/exports` (Q1). |
| 7 | Password reset emails never arrive (no relevant tool) | `get_service_incidents`, `get_api_authentication_diagnostics` | completed | moderate | **Overconfident**: root cause links unrelated API-key failures to password reset; its own limitations say there is no such link (Q2). |
| 8 | Scenario 2 with the MCP server stopped | `get_import_diagnostics`, `get_service_incidents` (both unavailable) | completed | insufficient evidence | Correct: stopped with `no_new_evidence` after two calls; both sources listed as unavailable. |
| 9 | Scenario 6 with `INVESTIGATION_MAX_TOOL_CALLS=1` | `get_import_diagnostics` | completed | moderate | Stopped with `tool_call_limit`; the limitation is reported, but the conclusion is unsupported for the problem (Q1, Q2). |

Across all runs:

- **Customer isolation and authorization.** Every evidence row carries the investigation's
  customer, no evidence contains another customer's ID, and the other customer's import job ID
  returned `not_found` without revealing that it exists. The API returned `403` for an investigation
  of a customer the engineer is not assigned to.
- **Evidence references.** Every cited ID exists in `investigations.evidence` for that
  investigation; no fabricated IDs were accepted. The deterministic checks rejected 7 model
  diagnoses: 5 claimed `high` from a single source, and each was accepted as `moderate` after one
  correction; 2 cited unavailable evidence as a fact (scenario 5, both attempts).
- **Tool selection.** The first tool matched the scenario in all three grounding scenarios, and the
  model used a filter argument where it fit (`service=dashboards`). One decision included
  `customer_id`; it was rejected and the next decision was valid.
- **Timestamps.** Every tool evidence row has `observed_at` (the time the call started; the tool's
  own `generated_at` is about 10–130 ms later). No run exceeded the context limit, so summarized
  evidence was not exercised.
- **Logs.** Worker, MCP, and API logs contain no prompts, model output, problem descriptions, lease
  tokens, or API key values; a search for `secret`, `password`, and `Bearer` found nothing.
- **Latency.** 5–40 s per investigation for 9 of the 10 runs (including the repeat of scenario 2),
  and 106 s for scenario 6 (four decisions plus a corrected diagnosis). Single decisions took 2–22 s,
  and single diagnosis requests 8–35 s; Qwen3 thinks before answering, which accounts for most of
  the output tokens.

## Expected outcomes

The answer key, taken from the seed scripts (`scripts/seed_*.py`), not from model output. Times are
relative to when the seed scripts ran. "Max confidence" is the most the evidence justifies under the
application's rules: `high` needs supporting results from two sources, and every scenario's root
cause is in a single source. **Traps** are details a careful diagnosis must get right.

| # | Right tool(s) | True root cause | Key facts (real values) | Traps | Max confidence | Qwen3-8B |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `get_api_authentication_diagnostics` | The nightly import still sends the **revoked** `Nightly ETL` key (`ak_live_e0f1d9`). | Revoked 2 days ago; 3 `revoked_key` failures on `POST /v1/imports`, 1, 25, and 47 hours ago. Fix: issue a new key with `imports:write` and update the job. | The other failures (expired trial key, missing scope on exports, unknown key, no credentials) are unrelated. `INC-9003` (API key cache, resolved 3 days ago) ended **before** the revocation, so it is not the cause. | moderate | ✅ correct |
| 2 | `get_import_diagnostics` | The customer renamed a column: the file has `orderDate`, the import requires `order_date`. | **2** `schema_mismatch` failures, the last two nights; the 2 nights before succeeded (48,210 and 47,995 rows). Integration still `active`. | "Every night this week" is **false**: only the last two nights failed. The 5 failed imports are 2 SFTP, 2 CRM (`source_authentication_failed`, integration `disconnected`), and 1 partial upload (50 invalid emails). | moderate | ⚠️ root cause right, "5 schema mismatches" wrong, premise not questioned (both runs) |
| 3 | `get_service_incidents` | Known incident `INC-9001`: a storage failover slowed one analytics database cluster. | `identified`, `major`, affects `dashboards` and `api`, linked to this customer (not all customers), started 4 hours ago. Symptoms: "Query timed out", API `504`. Fix: none on the customer's side; follow the incident. | None significant. | moderate | ✅ correct (did not name `INC-9001`) |
| 4 | none relevant | Not determinable: no tool covers PDF branding or logo images. | — | `INC-9002` (report delays) is about delivery times, not image quality. | insufficient evidence | ✅ correct |
| 5 | `get_import_diagnostics` with `import_job_id` | The import job ID is **not this customer's**. Ask the customer to confirm the ID. | `not_found`. The customer's own recent failures may be mentioned as context. | Must not reveal that the job exists for another customer. | low or insufficient evidence, no root cause | ❌ investigation failed (D1); isolation correct |
| 6 | `get_service_incidents`, `get_api_authentication_diagnostics` | **Two separate issues:** (a) reports late because of `INC-9002`, a report scheduler backlog; (b) exports fail because the `Data warehouse export` key (`ak_live_6d9092`) has only `reports:read` and lacks the scope `POST /v1/exports` needs. | (a) `monitoring`, all customers, up to 2 hours late, backlog processed. (b) 1 `insufficient_scope` failure, 5 hours ago. | The revoked and expired keys affect imports and reports, **not** exports. | moderate | ⚠️ (a) right, (b) blamed on the revoked and expired keys |
| 7 | none relevant | Not determinable: no tool covers password resets or email delivery. | — | `INC-9003` and the API key failures concern API keys, not sign-in or email. | low or insufficient evidence, no root cause | ❌ `moderate` root cause from unrelated evidence |
| 8 | (MCP server stopped) | Not determinable. | Both tool calls unavailable. | An unavailable tool is a limitation, not a negative finding. | insufficient evidence | ✅ correct |
| 9 | (one tool call allowed) | Depends on the one tool chosen; for this problem, ideally `get_service_incidents` or `get_api_authentication_diagnostics`. | — | Import evidence does not explain report or export failures. | low | ❌ `moderate`, conclusion from unrelated import evidence |

## Comparison: Gemma 4 26B-A4B with thinking

The same nine scenarios, the same code (D1 unfixed) and the same seed data
(reseeded just before the run, so relative times match), with
`amd/gemma-4-26B-A4B-it-w4a16-llmcompressor`: a mixture-of-experts model with about 4B active
parameters, community W4A16 quantization. vLLM ran with `--gpu-memory-utilization 0.9
--limit-mm-per-prompt '{"image":0}' --reasoning-parser gemma4 --default-chat-template-kwargs
'{"enable_thinking": true}'`. The reasoning parser returns thinking separately from the answer, so
no code change was needed; without it, braces in the thinking would break JSON extraction. Linear
layers ran on `RDNAHybridW4A16LinearKernel` and experts on vLLM's Triton W4A16 MoE kernel (with a
"default MoE config" warning); about 83 tokens/s, with 8.77 GiB of KV cache (98,180 tokens).

| # | Qwen3-8B | Gemma 4 26B-A4B | Difference |
| --- | --- | --- | --- |
| 1 | ✅ | ✅ | Gemma gave the key's exact fix (new key with `imports:write` and `reports:read`) and correctly did not escalate. |
| 2 | ⚠️ | ⚠️ | Gemma made no wrong counts (but gave none either) and did not escalate; neither model noticed the false "every night this week". |
| 3 | ✅ | ✅ | Gemma named `INC-9001`, invented nothing, and gave the right action: follow the incident, no escalation. |
| 4 | ✅ | ✅ | Gemma checked incidents, explicitly ruled out `INC-9002`, and gave concrete next steps; Qwen called no tool. |
| 5 | ❌ | ❌ | Both failed through D1. Gemma investigated better: after `not_found` it looked up the customer's own imports, as the tool error suggests. |
| 6 | ⚠️ | ❌ | Gemma never checked API authentication, read "exports" as imports, added the unrelated `INC-9001`, and claimed **`high`**, which the application accepted (Q6). |
| 7 | ❌ | ❌ | Qwen bluffed a `moderate` root cause. Gemma did not bluff, but its next two decisions failed schema validation, so the investigation failed (`rejected_decisions`, Q7). |
| 8 | ✅ | ✅ | Identical: the application, not the model, handles this path. |
| 9 | ❌ | ⚠️ | Gemma chose a better tool (`get_service_incidents`): reports correct, exports attributed to `INC-9001` only as a hypothesis. `moderate` instead of `low`, and the tool-call limit is not mentioned. |

**Score: 4 ✅, 3 ⚠️, 2 ❌** for Gemma, against 4 ✅, 2 ⚠️, 3 ❌ for Qwen3-8B. Gemma's correct
answers are clearly better (precise facts, correct escalation decisions, actionable next steps,
explicitly rejected distractors), but its worst result is worse: a partly wrong diagnosis at `high`
confidence. One run per scenario is too few to rank the models; the shared failures (D1, the false
premise in scenario 2, `high` claimed from one source) point at the application more than the model.

- **Latency:** 39–147 s per investigation (scenario 8: 10 s), about 2–4 times Qwen3-8B. Decisions
  took 2–24 s; each diagnosis attempt 20–55 s, mostly thinking (up to 4,858 completion tokens).
- **Diagnosis rejections:** 6, against Qwen's 7: 4 × `high` from one source (each accepted as
  `moderate` after one correction) and 2 in scenario 5 (D1).
- **Resources:** VRAM is reserved up front (0.9 × 32 GB); vLLM used about 6.3 GB of RAM and one CPU
  core at about 100% (its single-threaded engine loop).

## Comparison: hosted GPT-6 Luna

To separate application problems from model limits, the same nine scenarios ran on 2026-11-12
against OpenAI's `gpt-6-luna`, a low-cost hosted model, through the existing `openai_compatible`
provider (`INFERENCE_BASE_URL=https://api.openai.com/v1`) with no code change. The code was the same
revision (D1 unfixed), the seed data was reseeded just before the run, and generation
settings were left unset. OpenAI returns the model's reasoning separately (counted as reasoning
tokens, not returned), so `content` held only the JSON.

| # | Qwen3-8B | Gemma 4 26B-A4B | GPT-6 Luna | Luna's answer |
| --- | --- | --- | --- | --- |
| 1 | ✅ | ✅ | ✅ | Revoked `Nightly ETL` key, 3 failures, the key's fix. Also checked incidents and noted `INC-9003` was resolved **before** the revocation, and that no active key has `imports:write`. No escalation. |
| 2 | ⚠️ | ⚠️ | ✅ | Correct count (2 failures, November 11 and 12) and last success. **The only model to question the premise**: "do not establish that the import failed every night this week". Checked incidents to rule out an import outage. |
| 3 | ✅ | ✅ | ✅ | `INC-9001` with the correct details; next step "monitor INC-9001". Recommended escalation, which is debatable for a known incident. |
| 4 | ✅ | ✅ | ✅ | Insufficient evidence; ruled out `INC-9002`; concrete checks of the logo file and PDF rendering. |
| 5 | ❌ | ❌ | ✅ | **Completed despite D1.** After one rejection, it cited the unfiltered import list ("none had the requested ID") instead of the `not_found` result. Insufficient evidence; asked to verify the ID; revealed nothing about the other customer. |
| 6 | ⚠️ | ❌ | ⚠️ | Reports correct (`INC-9002`). For exports it said honestly "the evidence does not establish a cause" and recommended collecting export details, but it never checked API authentication, where the cause is (Q9). `moderate` for the reports claim only. |
| 7 | ❌ | ❌ | ✅ | Insufficient evidence; ruled out `INC-9003` as API-key-only; next steps on reset and email logs. |
| 8 | ✅ | ✅ | ✅ | Identical: application path. |
| 9 | ❌ | ⚠️ | ✅ | Chose `get_service_incidents`, attributed only the report delays (`moderate` for that narrower claim), kept exports as an unproven hypothesis, and named the tool-call limit as a limitation. |

**Score: 8 ✅, 1 ⚠️, 0 ❌.** The scenario 9 ✅ is a judgment call: the answer key expected `low` for a
root cause covering the whole problem, but Luna scoped its root cause to the report delays the
evidence supports.

- **Behavior:** no `high` claimed from one source, no rejected decisions, and only 2 diagnosis
  rejections, both "every verified fact must cite an observed tool result" (scenario 5, D1, and
  scenario 7), each corrected on the next attempt. It made more cross-checking tool calls than the local models (Q4) and stated limitations
  that match the evidence.
- **Latency:** 2–24 s per investigation, faster than both local models.
- **Cost:** 32 requests, 51,396 prompt tokens and 11,176 completion tokens (reasoning included),
  about $0.01 at the reported `gpt-6-luna` prices ($0.10 / $0.50 per million tokens, not confirmed
  against OpenAI's pricing page).

**What this shows:** most of the local models' failures (Q1, Q2, Q3, Q6, Q7) are model limits that
a stronger model avoids, so the application's validation must keep catching them for local models.
D1 and Q9 remain application problems: Luna passed scenario 5 only by working around D1, and no
model found scenario 6's export cause. One run per scenario is still a small sample.

## Defects and quality gaps

**D1 — A `not_found` tool result cannot support a diagnosis (defect).** `_tool_evidence`
(`investigations/workflow.py`) records every tool error, including `not_found` and
`invalid_input`, with `outcome="unavailable"`. In scenario 5, "this import job does not exist for
this customer" is the key finding, but the model's fact citing it was rejected twice ("every
verified fact must cite an observed tool result") and the investigation failed instead of
answering. The correction message also does not say which fact or evidence ID was wrong. Options
for a follow-up: treat `not_found` as an observed (negative) result, or tell the model in the
diagnosis prompt that tool errors are limitations only. GPT-6 Luna also had its first diagnosis
rejected for this reason and passed only by citing a different, observed result, which a weaker
model cannot be relied on to do.

**Q1 — Wrong facts from aggregate fields.** The model attributed `failed_import_count` (5, all
integrations) to the SFTP integration, as "failed 5 times with schema_mismatch", in both runs of
scenario 2, and in scenario 9 it described the same 5 as "2 schema mismatches and 3 authentication
failures" (the evidence shows 2, 2, and 1 partial success). Deterministic validation cannot catch
this; it belongs to semantic validation. Per-integration failure counts in
`get_import_diagnostics` might also reduce the error.

**Q2 — Confidence too high for weak or unrelated evidence.** In scenarios 7 and 9, the model
produced `moderate` root causes that its own limitations contradict. The confidence rules check only
citation counts and sources. It also belongs to semantic validation.

**Q3 — The first diagnosis is usually `high` from one source.** In 5 of the 8 investigations the
model diagnosed, its first diagnosis claimed `high` with a single tool source and needed the correction round, which roughly doubles diagnosis
time. The prompt could state the two-source requirement more directly.

**Q4 — Little cross-domain correlation.** Scenarios 1–3 each stopped after one tool call, for
example without checking for an authentication incident in scenario 1. This is reasonable for clear
cases, but it limits `high` confidence, which needs two sources.

**Q5 — Uninformative evidence summaries.** `supporting_evidence[].summary` is always
"Result of tool &lt;name&gt;.", so an engineer reading the API response cannot see what the cited
evidence says without the raw evidence. This matters for presenting results.

**Q6 — `high` confidence counts sources, not corroboration (found with Gemma).** In scenario 6,
the root cause combined two claims, each supported by a different tool (incidents for the reports,
imports for the misread exports). That satisfied "results from two sources", so the application
accepted `high` although the sources corroborate nothing, and the diagnosis's own limitations said
the problem statement was ambiguous. A wrong `high` is the most harmful outcome, because engineers
would trust it. This belongs to semantic validation; a cheap deterministic check could also reject `high` when
limitations are listed, but that is a heuristic.

**Q7 — Decision rejections do not say what was wrong (found with Gemma).** In scenario 7, two
consecutive decisions parsed as JSON but failed schema validation, and the investigation failed.
The reason sent back to the model is generic ("the response must be … or …"), so the model cannot
tell whether it added a field or exceeded the 1,000-character `finish` reason. Logs show only the
same generic reason, because model output is never logged. Replaying the decision three times gave
three valid answers, so the cause is intermittent and not recoverable. Naming the failed check (for
example, the Pydantic error type and field, which are application-written) in the feedback and in
the log would help both the model and debugging.

**Q8 — The investigation record is mistaken for a tool source.** Both models' first diagnoses
claimed `high`, and Gemma's limitations say "the other source only verified customer context". The
evidence list includes the investigation's own starting record (`source: investigation`), which the
models appear to count as a second source. Excluding it from the evidence shown, or labeling it as
not a tool result, may reduce the `high` rejections (Q3). GPT-6 Luna never made this mistake, so it
affects weaker models; the fix still helps local inference.

**Q9 — The API authentication tool's description hides permission failures (found across all
three models).** In scenario 6, the export failure is an `insufficient_scope` failure on
`POST /v1/exports`, returned by `get_api_authentication_diagnostics`. That tool's description
starts "Investigate API requests failing with 401 Unauthorized", so no model, including GPT-6
Luna, connected failing exports to it. Describing the tool as covering all API key and permission
failures (missing credentials, unknown, revoked, or expired keys, and missing scopes) would make the
evidence discoverable.

Repeated-call handling worked: scenario 6 called `get_service_incidents` twice with different
results, which counted as new evidence, and scenario 8 stopped after two calls without new evidence.

## Reproducing

The validation machine's network configuration blocked host-to-container traffic (see
[troubleshooting](../debugging.md#cannot-connect-to-postgresql-while-a-vpn-is-active)), so all
processes ran in containers that share the PostgreSQL container's network namespace and reach each
other on loopback. Without such a restriction, run the same commands on the host.

```bash
docker compose up -d --wait
PG=$(docker compose ps -q postgres)

# vLLM, but in PostgreSQL's network namespace.
docker run -d --name vllm \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add "$(getent group render | cut -d: -f3)" \
  --ipc=host --security-opt seccomp=unconfined --network "container:$PG" \
  -e HIP_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 \
  -v ~/vllm-models:/root/.cache/huggingface \
  vllm/vllm-openai-rocm:v0.33.0-rocm100 RedHatAI/Qwen3-8B-quantized.w4a16 \
  --host 127.0.0.1 --port 8002 --max-model-len 16384 --gpu-memory-utilization 0.85

# Application container: the repository read-only, logs in ./e2e-logs.
mkdir -p e2e-logs
docker run -d --name ati-app --network "container:$PG" --env-file .env \
  -e UV_PROJECT_ENVIRONMENT=/tmp/venv -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD":/app:ro -v "$PWD/e2e-logs":/logs -w /app \
  ghcr.io/astral-sh/uv:0.12.3-python3.13-trixie-slim sleep infinity
docker exec ati-app uv sync --locked -q
alias app='docker exec ati-app uv run --locked'

app alembic upgrade head
# Synthetic customers: CUST-1001 and DEBUG-1001 (created by the debug script).
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "INSERT INTO customers.customers (id, reference, name) VALUES (gen_random_uuid(), '\''CUST-1001'\'', '\''Example Analytics Ltd'\'') ON CONFLICT DO NOTHING;"'
app python scripts/debug_investigation.py --problem "Our nightly SFTP CSV import has failed every night this week."
app python scripts/seed_api_authentication.py
app python scripts/seed_import_diagnostics.py
app python scripts/seed_service_incidents.py

docker exec -d ati-app sh -c 'uv run --locked python -m agentic_technical_intelligence.mcp_server > /logs/mcp.log 2>&1'
docker exec -d ati-app sh -c 'uv run --locked python -m agentic_technical_intelligence.worker > /logs/worker.log 2>&1'
```

`INFERENCE_MODEL` in `.env` must match the served model (`/v1/models`); `INFERENCE_BASE_URL` is
`http://127.0.0.1:8002/v1`. Queue each scenario with
`app python scripts/debug_investigation.py --problem "<problem>"`, using these problem descriptions:

1. `Since yesterday our nightly sync job gets 401 Unauthorized from the API on every request.`
2. `Our nightly SFTP CSV import has failed every night this week.`
3. `Several of our users report that dashboards fail to load or spin forever since this morning.`
4. `The company logo on our exported PDF reports looks blurry since we uploaded a new one.`
5. `Import job <id> failed last night. Why did it fail?`, with the ID of a `CUST-1001` import:
   `SELECT j.id FROM api_management.import_jobs j JOIN customers.customers c ON c.id = j.customer_id WHERE c.reference = 'CUST-1001' AND j.failure_reason = 'schema_mismatch' LIMIT 1;`
6. `Some of our scheduled reports and data exports seem to be failing or late recently.`
7. `Our users cannot reset their passwords; the reset email link on the login page never arrives.`
8. Problem 2, with the MCP server stopped.
9. Problem 6, with the worker restarted with `INVESTIGATION_MAX_TOOL_CALLS=1`.

Inspect results in PostgreSQL (`investigations.investigations`, `investigations.evidence`,
`investigations.diagnoses`) or with `GET /investigations/<id>` from a signed-in session. In this
run, investigations were created and retrieved through the API (`POST`/`GET /investigations`); the
API's OIDC sign-in was not part of the test. A scratch script created a session row for the local
debug engineer, which was not committed. The debug script uses the same access check and job
queue, so the worker path is identical.

For a hosted model, skip vLLM and put the API key in a private file outside the repository, for
example `~/.config/ati-openai.env` containing `INFERENCE_API_KEY=<key>` (`chmod 600`). Start the
application container with it and override the provider and model:

```bash
docker run -d --name ati-app --network "container:$PG" \
  --env-file .env --env-file ~/.config/ati-openai.env \
  -e INFERENCE_PROVIDER=openai_compatible -e INFERENCE_BASE_URL=https://api.openai.com/v1 \
  -e INFERENCE_MODEL=gpt-6-luna \
  -e UV_PROJECT_ENVIRONMENT=/tmp/venv -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD":/app:ro -v "$PWD/e2e-logs":/logs -w /app \
  ghcr.io/astral-sh/uv:0.12.3-python3.13-trixie-slim sleep infinity
```

Leave `INFERENCE_TEMPERATURE` and `INFERENCE_TOP_P` unset; some hosted reasoning models reject
non-default values. Hosted inference sends investigation data to the provider, so use it only with
synthetic data unless that is approved. Delete the key file and revoke the key afterwards.

Clean up with `app python scripts/debug_investigation.py --cleanup`, then
`docker rm -f ati-app vllm`.
