# Debugging investigations in Phoenix

The worker and MCP server send OpenTelemetry traces to the local
[Arize Phoenix](https://docs.arize.com/phoenix) service from `compose.yaml`. This guide covers the
tracing setup and how to use the Phoenix UI to understand an investigation without reading the
instrumentation code: what the agent did, why it made each decision, what evidence it used, and why
it finished or failed. The API does not emit traces, but publishes engineers' accuracy ratings as
annotations; see [Engineer accuracy ratings](#engineer-accuracy-ratings). vLLM does not export
traces to Phoenix.

## Open Phoenix

Both launchers start Phoenix, and `scripts/run_local.sh` opens <http://localhost:6006> unless
`PHOENIX_ENABLED=false`. Otherwise, start it with `docker compose up -d --wait phoenix` (it also
starts with `docker compose up -d --wait`). Open the **agentic-technical-intelligence** project.

Phoenix is published on `127.0.0.1` only and runs without sign-in. Its data is kept in the
`phoenix-data` volume. Export is best effort: if Phoenix is stopped, investigations continue,
failed exports are logged, and their spans are dropped.

If an investigation finished but no trace appears, check the worker log. A `Failed to export spans
batch code: 405` error, or a startup warning that `OTEL_EXPORTER_OTLP_ENDPOINT ends with
/v1/traces`, means the endpoint includes the traces path. Set it to the base URL,
`http://127.0.0.1:6006`, and restart the worker and MCP server.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | none (tracing disabled) | OTLP/HTTP base URL, without `/v1/traces`, which the exporter appends; `http://127.0.0.1:6006` for local Phoenix. |
| `OTEL_CAPTURE_CONTENT` | `true` | `true` records prompts, responses, tool inputs and outputs, and model-exposed reasoning. `false` records only metadata. See [Content capture](#content-capture). |
| `PHOENIX_PORT` | `6006` | The local port of the Phoenix UI and OTLP endpoint. |
| `PHOENIX_BASE_URL` | none (publication disabled) | Used by the API: the Phoenix base URL that engineers' ratings are published to; `http://127.0.0.1:6006` for local Phoenix. See [Engineer accuracy ratings](#engineer-accuracy-ratings). |
| `PHOENIX_ENABLED` | `true` | Used by `scripts/run_local.sh` only: whether it starts and opens Phoenix. |
| `VLLM_REASONING_PARSER` | none | vLLM reasoning parser passed by the `compose.yaml` vLLM services. See [Model reasoning](#model-reasoning). |
| `INFERENCE_THINKING` | unset (served configuration) | Whether requests ask the model to think. See [Model reasoning](#model-reasoning). |

Content capture is on by default because the local demo uses only synthetic data. Set
`OTEL_CAPTURE_CONTENT=false` for any real data. Credentials, authorization headers, and lease
tokens are never recorded.

### Model reasoning

LLM spans record the model's reasoning when the inference server returns it separately from the
answer (the `reasoning` or `reasoning_content` field). `inference.reasoning_exposed` shows whether
it did, even with content capture off. Reasoning is recorded only in traces. The investigation uses
only the answer, and reasoning is never shown to users.

vLLM returns reasoning separately only when it serves the model with a reasoning parser. Set
`VLLM_REASONING_PARSER` in `.env` to the parser for your model, for example `qwen3`. The Compose vLLM
services then pass `--reasoning-parser=qwen3`. Use a parser name only: `scripts/run_local.sh`
rejects other values, and Compose splits the vLLM command at spaces. Start or recreate vLLM after
changing it.

Whether the model thinks at all is a separate setting. Some models think only when a request asks,
such as Gemma 4. `INFERENCE_THINKING=true` or `false` sends vLLM's chat template argument
`{"enable_thinking": ...}` with every request. Unset or empty preserves the existing request
payload and inherits the served configuration, including any server-level template defaults.
Qwen3 and Gemma 4 templates read this argument. Check
`completion_tokens_details.reasoning_tokens` in a direct request to confirm its effect.
`inference.reasoning_exposed` indicates whether the server returned separate reasoning. Its
absence or a value of `false` is insufficient to determine whether thinking was enabled.
The setting is accepted only with `INFERENCE_PROVIDER=vllm`. The worker rejects it for other
providers. LLM spans record it as `enable_thinking` in `llm.invocation_parameters`.
Restart the worker after changing it. The parser is still needed to see the reasoning, and to keep
it out of the answer text.

In individual runs of the default debug investigation on the R9700 (Gemma 4 26B-A4B, single
worker), inference totaled about 8 seconds and 700 completion tokens with thinking disabled, and
30 to 44 seconds and 2,700 to 4,000 completion tokens with thinking enabled. The diagnosis alone
used up to about 3,100 completion tokens. These observations came from runs with different call
counts and do not establish comparative performance or quality. Reasoning counts toward
`INFERENCE_MAX_TOKENS`, so a low limit can cut a response short.

Observed with vLLM 0.33.0 on the R9700, using the shipped templates and no server thinking override:

| Model | Reasoning parser | Reasoning in traces |
|---|---|---|
| `RedHatAI/Qwen3-8B-quantized.w4a16` | `qwen3` | Yes, for every call. |
| `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` | `gemma4` | Reasoning text appeared with `INFERENCE_THINKING=true` and content capture enabled. With capture disabled, only reasoning metadata remained. With thinking disabled, the server returned no separate reasoning. |

Without a reasoning parser, Qwen3 still thinks, but its `<think>` block stays in the answer text,
where decision parsing ignores it, and `inference.reasoning_exposed` is `false`. Reasoning a server
does not return is not reconstructed.

## Find an investigation

Each execution attempt of an investigation is one trace. All attempts of an investigation,
including recoveries after a worker interruption, share one **session** whose ID is the
investigation ID.

- **Sessions** tab: each row is an investigation. It shows the first attempt's problem description
  (with content capture) and the last attempt's outcome. Open a session to see its attempts in
  order.
- **Traces** tab: each row is an attempt, named `investigation_attempt`, with the problem
  description as its input and the outcome as its output. Use the filter box to narrow the list:

| To find | Filter |
| --- | --- |
| An investigation's attempts | `investigation.id == '<investigation ID>'` |
| Every span of an investigation | `session.id == '<investigation ID>'` (on the **Spans** tab) |
| Failed or interrupted attempts | `attempt.outcome == 'failed'`, `attempt.outcome == 'canceled'` |
| Recoveries from a checkpoint | `workflow.resumed == True` or `job.attempt > 1` |
| Investigations that stopped for a reason | `investigation.stop_reason == 'inference_failed'` |
| Rejected diagnoses | `diagnosis.accepted == False` (on the **Spans** tab) |
| Denied tool calls on the MCP server | `tool.authorization == 'unauthenticated'` or `'customer_denied'` |
| Anything that failed | `status_code == 'ERROR'` (on the **Spans** tab) |
| Expensive LLM calls | `span_kind == 'LLM' and llm.token_count.total > 3000` |

The investigation ID is shown in the frontend URL and logged by the worker
(`investigation_id=...`).

## Read a trace in execution order

Open an attempt. The span tree on the left lists the steps in execution order, and each span shows
its duration. A completed investigation looks like this:

```text
investigation_attempt              outcome, stop reason, step and tool call counts, confidence
└─ LangGraph                       the workflow
   ├─ decide                       the agent chooses its next step
   │  ├─ chat_completion           LLM call: prompt, reasoning, and decision
   │  └─ _next_step                where the workflow goes next: collect_evidence, decide, or diagnose
   ├─ collect_evidence             runs the chosen tool and stores the result as evidence
   │  └─ tool_call <tool>          the worker's call, with its outcome and result
   │     └─ MCP send tools/call    MCP protocol spans (also server/discover and tools/list)
   │        └─ tools/call <tool>   the MCP server receives the call
   │           └─ tool <tool>      authorization and the tool's redacted result
   ├─ decide                       ... repeated until the agent finishes or a limit is reached
   ├─ diagnose                     writes the candidate diagnosis
   │  ├─ chat_completion           LLM call that drafts the diagnosis
   │  └─ validate_diagnosis        application checks: accepted, or rejected with the reason
   ├─ validate                     semantic validation; publishes the diagnosis only if permitted
   │  └─ semantic_validation       the validator's verdict or technical failure
   │     └─ chat_completion        LLM call of the validator, with inference.role validation
   └─ diagnose, validate           once more if the validator asked for a revision
```

The worker checks the engineer's access to the customer when it claims the job, before the workflow
starts, so the check is not a step. Every `investigation_attempt` span has
`customer_access.verified=True`, because an attempt that fails the check is not executed or traced.
Traces of workflow version 1 instead begin with a `verify_context` step, which stored the
verification as the first evidence (`E1`). Their `investigation.evidence_count` includes it, so it is
one higher than for the same tool calls in version 2.

The MCP SDK sends the W3C trace context (`traceparent`) in each request's `_meta` field, so the
server's spans join the worker's trace. The `LangGraph` and step spans are traced automatically; the
others are the application's own.

Select a span to see its details on the right. **Info** shows its input and output, or, for an LLM
span, its messages. **Attributes** lists every recorded value, and **Events** shows exceptions.

- **Agent decision**: open the `chat_completion` span under a `decide` span. The output message has
  the decision as JSON: `call_tool` with the tool and its arguments, or `finish` with the reason.
  The `decide` span's output shows how the workflow applied it. A decision the application
  rejected, such as an unknown tool, is marked on its `decide` span with `decision.rejected` and
  `decision.rejection_reason`. The next `decide` gets that reason as feedback.
- **Inference role**: each `chat_completion` span records what it was for in `inference.role`:
  `decision` under `decide`, `assessment` for the diagnosis under `diagnose`, and `validation` for
  semantic validation. Traces from before roles were recorded have no role.
- **Reasoning**: the `chat_completion` output message lists the model's reasoning before its answer,
  as a separate `reasoning` content item. `inference.reasoning_exposed` shows whether the server
  returned reasoning. Reasoning is recorded only if vLLM runs with a reasoning parser; see
  [Model reasoning](#model-reasoning).
- **Evidence**: the `tool_call <tool>` span shows the arguments the worker sent and the result it
  received. `tool.outcome` is `completed`, `rejected` (by the worker's validation),
  `credential_rejected`, `unavailable`, or `canceled`. The server's `tool <tool>` span shows
  `tool.authorization`, and `tool.error_code` if the call failed. A lookup that matched nothing
  appears as a red span with `tool.outcome=unavailable` and `tool.error_code=not_found`. The
  workflow still records it as evidence, as a negative observation, and not as a missing source.
- **Validation and outcome**: each `validate_diagnosis` span shows whether the application accepted
  the draft. If not, `diagnosis.rejection_reason` explains why, for example `root_cause must
  cite at least one observed tool result`. The model then gets one more attempt. The model cites
  evidence by handles such as `E2`; with content capture on, an accepted diagnosis's span records
  `diagnosis.evidence_citations`, each cited handle with the evidence ID it resolved to, such as
  `E2=<evidence ID>`. With content capture off, only the count `diagnosis.evidence_references` is
  recorded. The `investigation_attempt` span records the final `investigation.stop_reason`,
  such as `model_finished` or `tool_call_limit`, `diagnosis.confidence`, and `attempt.outcome`.
- **Timing and tokens**: each span shows its duration. LLM spans show prompt, completion, and total
  token counts, and the trace list totals them per attempt.

## Failures and recovery

- **Model failure**: the attempt is `failed`, and `investigation.stop_reason` is `inference_failed`.
  The failing `chat_completion` span is red, and its status gives the error type and reason, for
  example `ModelNotAvailableError: model or endpoint not found (status 404)`. A `diagnose` span with
  the output `completed` still follows. It only ends the workflow and does not diagnose a failed
  investigation.
- **Tool authorization failure**: a call the worker refuses, such as one naming another customer, is
  a red `tool_call` span with `tool.outcome=rejected` and the reason, and nothing reaches the MCP
  server. A call the server refuses has `tool.outcome=credential_rejected` on the worker's span and
  `tool.authorization=unauthenticated` or `customer_denied` on the server's `tool` span. The
  credential is never recorded.
- **Worker interruption and recovery**: the interrupted attempt has `attempt.outcome=canceled`. Its
  `LangGraph` span and the step that was running are red with `InvestigationCanceledError` and the
  reason, such as `worker shutdown`. The automatic LangGraph spans put the exception's full
  traceback in the status message; the **Events** tab shows the same exception more readably. After
  the lease expires, another attempt in the same session has `workflow.resumed=True`. It starts at
  the step after the last checkpoint, without repeating completed tool calls. The engineer's access
  is checked again first.

## Content capture

With `OTEL_CAPTURE_CONTENT=true`, the default for the synthetic local demo, spans include the
problem description, prompts, responses, reasoning, and tool arguments and results. With `false`,
content attributes show `__REDACTED__`. Spans then keep only metadata: IDs, step names, model,
tool names, outcomes, authorization, validation verdicts and reasons, durations, and token counts.
You can still follow the flow, but not the agent's reasoning or the evidence.

With content capture, traces also contain every candidate diagnosis, including rejected ones: in the
responses of the `diagnose` LLM calls and the prompts of the validator's. The `semantic_validation`
spans contain the validator's feedback. Experiment outputs exclude both, but they share Phoenix with
these traces. Set `OTEL_CAPTURE_CONTENT=false` for runs whose traces
must exclude them too.

Content capture does not mask span status messages or exception events. The application's own
spans record only the exception type or an application-written reason. The automatic LangGraph
spans, however, record the full message and traceback of an exception that leaves a step. The
application writes its exception messages to be safe, but an unexpected error can still include
data in its message.

## Annotate a trace

Annotations record human feedback on a span, such as whether a diagnosis was correct. In the UI,
open a span, usually `investigation_attempt` or a `validate_diagnosis` span, and select
**Annotate**. If Phoenix asks for an annotation configuration, create one under **Settings →
Annotations**, for example a categorical `diagnosis_correct` with `correct` and `incorrect`.
Annotations appear on the span's **Annotations** tab and as columns in the trace and span lists.

Scripts can add the same annotations through Phoenix's REST API. Use the span ID from the span's
**Attributes**, or `context.span_id` in the API:

```bash
curl -s -X POST 'http://127.0.0.1:6006/v1/span_annotations?sync=true' \
  -H 'Content-Type: application/json' \
  -d '{"data": [{"span_id": "<span ID>", "name": "diagnosis_correct", "annotator_kind": "HUMAN",
       "result": {"label": "correct", "score": 1, "explanation": "Matches the seeded revoked key."}}]}'
```

## Engineer accuracy ratings

Engineers rate a completed investigation as correct, partially correct, or incorrect on its detail
page. PostgreSQL stores the rating; right after saving it, the API publishes a copy to Phoenix at
`PHOENIX_BASE_URL`, so human judgments appear on the trace next to automated evaluations.

Each rating is a `HUMAN` annotation named `engineer_accuracy` on the `investigation_attempt` root
span of the attempt that completed the investigation. The worker stores that span's ID with the
diagnosis, so for a recovered investigation it is the last attempt, not one that failed or was
interrupted. The annotation's label is the rating and its score `1`, `0.5`, or `0`. Its metadata
has `source: engineer_feedback`, the feedback and investigation IDs, and `data_origin`:
`synthetic` for the synthetic dataset's customers, `demo` for ratings by demo engineers, and
`unknown` otherwise, which is not necessarily real usage. Automated evaluations use other names
and the `CODE` or `LLM` annotator kinds.

Find an investigation's annotations on its `investigation_attempt` span's **Annotations** tab, or
list them through the API:

```bash
curl -s 'http://127.0.0.1:6006/v1/projects/agentic-technical-intelligence/span_annotations?span_ids=<span ID>&include_annotation_names=engineer_accuracy'
```

Each annotation's identifier is `engineer:<engineer ID>`, and Phoenix replaces an annotation with
the same identifier on the same span. So each engineer has one annotation per investigation, which
follows their latest rating, and one engineer's rating never replaces another's. Publication sends
the rating stored when it runs, while it holds the rating's row lock, so overlapping saves and
publications of the same rating take turns: a publication that succeeds always sends the latest
stored rating.

Publication is best effort and never retried. It never prevents or undoes a save, and engineers are
not told about it. The call to Phoenix, from looking up its host name to reading its answer, is
abandoned after three seconds in total, however slowly Phoenix or name resolution responds; a
lookup still running then finishes in the background without delaying the save. The database work
around the call is not part of this deadline. A publication counts as successful only when Phoenix
answers `200` with the ID of the one annotation sent.

The rating's row in `investigations.feedback` holds the last publication outcome that could be
recorded, for operators. It describes what the API last observed, not what Phoenix shows now:

- `publication_status`: `published` (Phoenix acknowledged the annotation), `failed` (with
  `publication_error`: `connection`, `timeout`, `invalid_response` for a `200` without the
  annotation's ID, or `http_<status>`, such as `http_404` for an unknown span), `no_trace` (no
  stored span, for example because tracing was disabled or the investigation completed before span
  IDs were stored), or `disabled` (no `PHOENIX_BASE_URL`). `NULL` means no outcome was recorded.
- `published_rating` and `published_at`: the rating Phoenix last acknowledged, and when. They change
  only on an acknowledgement.

To find ratings that are known not to be in Phoenix, query the rows whose last recorded outcome is
not a publication, or whose last acknowledged rating differs from the stored one:

```sql
SELECT investigation_id, engineer_id, rating, published_rating, publication_status,
       publication_error, published_at
FROM investigations.feedback
WHERE publication_status IS DISTINCT FROM 'published' OR published_rating IS DISTINCT FROM rating;
```

An empty result does not prove that Phoenix matches PostgreSQL. To see the label Phoenix shows now,
read the annotation in Phoenix, as above. PostgreSQL's `rating` is always authoritative.

Limitations:

- A failed publication is not retried; saving the rating again publishes it again.
- A span is annotated only if its trace reached Phoenix. Export is best effort, so Phoenix rejects an
  annotation of a span it never received (`http_404`).
- A request that times out may still reach Phoenix after a later publication succeeds, and replace
  its annotation with the older rating. The row then shows the later success, so the query above
  does not find it.
- If the outcome cannot be recorded, for example because the database connection fails after
  Phoenix acknowledged the annotation, the row keeps its earlier outcome, or `NULL`, and the API
  logs `Feedback publication not recorded`.
- Each save waits up to three seconds for the call to Phoenix, plus the database work around it,
  and holds the engineer's rating row meanwhile.
- The API sends no credentials, so Phoenix must accept annotations without authentication, as the
  local service does.

### Curate ratings for evaluation

Ratings are engineers' opinions, not ground truth. They never enter the evaluation datasets of
[Evaluate investigations](#evaluate-investigations) automatically. To consider rated
investigations for a curated dataset, an operator who may read every customer's investigations
exports them from the database:

```bash
uv run --env-file .env python scripts/export_feedback.py --data-origin unknown --output feedback.jsonl
```

Each line holds one engineer's rating with the investigation's problem description, result,
diagnosis, evidence summaries, and the diagnosis's run metadata: trace and span IDs, workflow and
application versions, and the configured inference provider and model. The model actually served is
on the trace's LLM spans. Free text is redacted of recognizable secrets, and the file is created
readable by its owner only; see the script's documentation. Repeat `--data-origin` to select
`synthetic`, `demo`, or `unknown` ratings; keep `unknown` separate from demo and synthetic data, and
review each candidate against its evidence before adding it to a dataset. Never add rated
investigations to the held-out dataset without review.

## Replay an LLM call

Phoenix can replay an LLM span in its **Playground**, for example to try a prompt change on a
recorded decision. Open a `chat_completion` span and select **Playground**. The recorded messages
and model name are copied. Select the **OpenAI** provider, set the base URL to the inference
server's `/v1` URL, and enter any API key if vLLM runs without one. Replays run from Phoenix, not
from the application. Their results do not affect investigations.

**Limitation:** the Compose Phoenix cannot reach the local vLLM. The Phoenix server sends playground
requests from inside its container, but vLLM listens on the host's `127.0.0.1:8002`. A replay fails
with `Connection error.` for both `http://127.0.0.1:8002/v1` and
`http://host.docker.internal:8002/v1`. Replay works against an inference server that the container
can reach, such as a hosted OpenAI-compatible provider.

To replay against local vLLM, run Phoenix on the host network, still listening on loopback only:

```bash
docker run --rm --network host -e PHOENIX_HOST=127.0.0.1 -e PHOENIX_PORT=6007 \
  -e PHOENIX_ENABLE_AUTH=false -e PHOENIX_TELEMETRY_ENABLED=false \
  arizephoenix/phoenix:version-21.1.0
```

This instance is separate from the Compose Phoenix and has no traces. Paste the messages of the
span to replay into its playground at <http://localhost:6007>, and use the base URL
`http://127.0.0.1:8002/v1`. Replaying a recorded diagnosis request this way returned a normal answer
from Qwen3-8B. The playground showed only the answer, not the separately returned reasoning. Qwen3
reasons before answering, so allow enough output tokens, about 2,000, or the answer is empty.

## Evaluate investigations

`scripts/evaluate_investigations.py` turns the synthetic scenarios of
`data/synthetic/ground_truth/` into Phoenix datasets and runs them through the investigation
workflow as Phoenix Experiments with deterministic evaluations and LLM-as-a-judge judgments. It
also replays fixed regression cases through the semantic diagnosis validator alone; see
[Replay the validator's regression cases](#replay-the-validators-regression-cases). It is a
development script, outside the application package, with its logic in
`scripts/evaluation_datasets.py`, `scripts/evaluation_runs.py`, `scripts/evaluation_scores.py`,
`scripts/evaluation_judgments.py`, and `scripts/evaluation_validator_cases.py`. Its Phoenix client
is in the `evaluation` dependency group, which `uv sync` installs by default.

### Create the datasets

With Phoenix running:

```bash
uv run --env-file .env python scripts/evaluate_investigations.py datasets
```

This validates the scenarios and split assignments, then creates one dataset per split, named
after the split and the scenario file's `dataset_version`:
`ati-synthetic-investigations-development-v2.1.0` and
`ati-synthetic-investigations-held-out-v2.1.0`. See
[Evaluation splits](../data/synthetic/README.md#evaluation-splits) for the split policy,
validation rules, and the limits of the held-out cases' independence. Use `--phoenix-url` for a
Phoenix other than `http://127.0.0.1:$PHOENIX_PORT`.

Each example's input is the scenario ID, the customer reference, and the engineer's problem
description: only what an engineer starting the investigation provides. The expected outcome, the
supporting and distracting record references, and the useful tools are its output, and are never
passed to the investigation. The metadata records the category, split, dataset version, expected
confidence, and `uncertain_outcome`, which marks scenarios whose expected confidence is `low` or
`insufficient_evidence`.

Datasets are created, never updated. The command logs each dataset's Phoenix dataset ID and
version ID. Running it again leaves existing datasets, and their version IDs, unchanged. Bump
`dataset_version` whenever the scenarios or split assignments change, so that every result refers
to one version of the examples.

### Failures

The command exits with status 1 and logs the reason:

| Situation | Behavior |
| --- | --- |
| The scenarios or split assignments are invalid | Every problem is logged as `Dataset invalid: ...`. Nothing is written to Phoenix. |
| A dataset of the same name already holds other examples | Found by the check of both names before either dataset is created, so nothing is written, and the existing dataset is never changed. |
| Another run creates a dataset after that check | Phoenix rejects this run's creation with `409 Conflict`, and the command compares the other run's dataset: identical examples are reused, and other examples are reported as a mismatch. A mismatch found this way can leave the other split's dataset already created by this run; it is kept, and a rerun reuses it once the conflict is resolved. |
| Phoenix rejects an upload for another reason | Logged with Phoenix's status and detail, for example `status=422`. A dataset created before the failure is kept, and a rerun reuses it. |
| Phoenix cannot be reached | `Phoenix request failed: error=ConnectError`. Start Phoenix and run the command again. |

Deleting a dataset in Phoenix and creating it again can reissue the same dataset and version IDs,
since Phoenix reuses the IDs of deleted rows. A version ID therefore identifies examples only as long
as the dataset is not deleted.

Verified with Phoenix `version-21.1.0` from `compose.yaml`: creation, unchanged reruns with
unchanged version IDs, mismatch rejection without creating the other dataset, concurrent runs
(two datasets created across six simultaneous runs, the others reused), and `422` rejections.

### Run an experiment

Start the local stack first: PostgreSQL, Phoenix, the inference server, the MCP server, and at
least one worker, all with the same `.env`, for example with `scripts/run_local.sh`. Then run one
split:

```bash
uv run --env-file .env python scripts/evaluate_investigations.py run --split development
```

Every database connection the command opens must reach this machine: a loopback host and address,
or a Unix socket. Before connecting, it refuses a configuration that names any other destination,
including a later entry of a comma-separated host or `hostaddr` failover list, a host in the URL's
query, `PGHOST` or `PGHOSTADDR` when the URL names none, and any connection service. Every new
connection's actual host and address are then checked before the runner uses it, so a failover to
another host is refused even after a local first connection; this covers the pooled connections
and the separate connection that reads checkpoints. It then:

1. Takes a PostgreSQL advisory lock for the whole experiment, so a second `run` fails instead of
   reseeding while the first has investigations running, and refuses to start while an earlier
   evaluation investigation is still pending or running. Let a worker finish it first.
2. Creates or checks the datasets as `datasets` does, loads the split's dataset pinned to that
   version, and compares the hash of the examples Phoenix returned with the hash of the scenario
   files. A mismatch stops the run before anything is queued.
3. Reseeds the synthetic data once. Every scenario's supporting records lie at least four days
   inside the tools' seven-day lookbacks, and records that must stay hidden only grow older, so
   one reseed keeps the evidence the same for every case of an experiment that takes hours. The
   local launchers also reseed when they start; do not start them during an experiment.
4. Creates a local evaluation engineer, `Local Evaluation Engineer`, whose OIDC issuer
   (`urn:ati:local-evaluation`) no sign-in can produce, and assigns it the split's customers.
   Assignments are only added. If the engineer's reserved ID belongs to another identity, nothing
   is granted and the run stops.
5. Runs a Phoenix Experiment on the pinned dataset. For each case, it queues an ordinary
   investigation for the scenario's customer and problem description, through the same
   authorization check and job queue as the API. The running worker executes it with real
   inference and the MCP tools; the runner only waits for it and reads what it recorded.

By default, the runner queues one case at a time, even when several workers are available.
Use `--concurrency N` to let it run up to N cases at once.

In the default mode, the runner checks for unfinished evaluation investigations before queueing
each case. A worker can keep running an investigation after the runner stops waiting for it.
The runner stops queueing new cases when either of these happens:

- A case that does not finish. Its run records `not_claimed` (no worker claimed the job within
  `--claim-timeout` seconds, default 120) or `timed_out` (not finished within `--case-timeout`
  seconds). The unfinished investigation stays queued or keeps running.
- A case that fails with any error once its investigation may have been queued, for example when
  polling the database or reading its records fails. Its run is a task error.

Every later case is then recorded as a task error, `ExperimentHaltedError`, without being queued. Timeouts must be positive and finite. Phoenix's task retries are disabled, because a retry
would queue another investigation.

By default, `--case-timeout` lets the investigation's own limits end it: the claim timeout, plus
`INVESTIGATION_MAX_DURATION_SECONDS` for collecting evidence, plus
`INVESTIGATION_MAX_ASSESSMENT_SECONDS` for the diagnosis and its semantic validation, which start
when evidence collection stops, plus 180 seconds for a lost worker's lease recovery, the final
transaction, and polling. With the default limits, that is 120 + 600 + 600 + 180 = 1,500 seconds.
Neither limit is reset when a worker recovers an investigation, so the sum bounds a case that a
worker claimed in time. The limits are read from the runner's environment, like the worker's. A
shorter `--case-timeout` is used as given, with a warning, since it can halt the experiment while
an investigation is still within its limits.

The command exits with status 1 if the experiment is incomplete: Phoenix stored fewer runs than
examples, a run is a task error, or a case's investigation did not finish. A failed investigation,
such as one whose diagnosis was rejected, is a result: it does not make the experiment incomplete.

#### Run cases concurrently

`--concurrency N` runs up to N cases at once (default 1):

```bash
uv run --env-file .env python scripts/evaluate_investigations.py run --split development --concurrency 6
```

- N must not exceed the number of running workers (`NUM_WORKERS`). Each worker runs one
  investigation at a time, so further cases wait in the queue, where they can reach the claim
  timeout and halt the experiment. The runner does not check this.
- A case is queued only when one of the N slots is free. The check for unfinished evaluation
  investigations runs once, at the start, instead of before every case. After a case that does not
  finish or fails with an error, no further case is queued; the active cases finish and are
  recorded. The halt takes effect when it is detected, before the case's traces are collected.
- The cases share the inference server, so each can take longer, and a request can reach
  `INFERENCE_TIMEOUT_SECONDS` sooner. Compare latency only between experiments with the same
  concurrency, worker count, model, inference configuration, and dataset.
- The experiment records `NUM_WORKERS` from the runner's environment, not a count of running
  workers. If you start workers by hand, set it to their number.
- Phoenix collects the results one after another, so the latency it shows for each run is the time
  it waited for that result, not the case's duration. Use `elapsed_seconds` or the
  `execution_seconds` evaluation instead.
- Semantic judgments still run one after another, once every case has run.

Each run's output in Phoenix records:

| Field | Source |
| --- | --- |
| `scenario_id`, `investigation_id` | The case, and its investigation; open the investigation's traces with `session.id == '<investigation ID>'` on the **Spans** tab. |
| `run_status` | `finished`, `not_claimed`, or `timed_out`. |
| `elapsed_seconds` | Wall time from queueing to the end of the wait, including queue time. |
| `investigation`, `job` | Status, text result, semantic `validation_outcome` (`accepted`, `unavailable`, `unsuccessful`, `not_required`, or `null` without semantic validation), timestamps, and execution attempts, from PostgreSQL. |
| `diagnosis` | The accepted diagnosis, or `null`. |
| `evidence` | Every evidence record, with its customer, source, outcome, and data. |
| `workflow` | From the LangGraph checkpoints; `null` if the investigation never ran. See [Checkpointed workflow counts](#checkpointed-workflow-counts). |
| `trace` | From the investigation's Phoenix traces, per attempt. See [Trace measurements](#trace-measurements). |
| `model_check` | For the `primary` model, which serves the decision and assessment requests, and the `validator` model, which serves the validation requests: the `requested` model (configured), the `served` models named by its role's successful responses, and whether they match, `null` if none was traced. The overall `matches` is `false` if either differs, and `null` if neither was traced. A mismatch is also logged as a warning. Calls without a role, as in traces recorded before roles were, count as the primary model's. |

The [deterministic evaluations](#deterministic-evaluations) and the
[semantic judgments](#semantic-judgments) below are computed from these fields.

#### Checkpointed workflow counts

`workflow` records the final stop reason, decision steps (`steps`, the investigation's
iterations), and executed tool calls (`tool_calls`), and two values derived from the transitions
between checkpoints:

- `tool_call_history`: each tool call, with its tool, arguments, and the evidence it recorded,
  where the workflow's tool call counter increased. A call the model selected but that was never
  executed, for example because the deadline passed first, is not included. A call that the
  deadline ended has no evidence.
- `rejected_decisions`: every rejected decision, counted where the consecutive-rejection counter
  increased, including the rejection that stops the investigation.
- `validation`: the semantic validation, or `null` for workflows that predate it. `outcome` is the
  checkpointed validation outcome, `rejected` whether any candidate was rejected, and
  `semantic_revisions` the revisions requested. `validations` lists each `validate` step, where a
  checkpoint whose next step is `validate` is followed by another: its `verdict` and the
  `evidence_ids` it referenced, or its technical `failure` (such as `timeout` or `output_limit`)
  and `reason`, or `candidate_rejected` if the candidate failed the validator's deterministic
  checks. The validator's feedback is untrusted model output and stays in the checkpoints. A
  rejected candidate is never recorded; the published `diagnosis` is the only one. This applies to
  the experiment output only: with content capture, the investigation's application traces contain
  both. See [Content capture](#content-capture).

These are durable executions. If a worker is interrupted after a tool call or a validation but
before its checkpoint, the recovered attempt repeats it and the checkpoints record it once. Such
repeats appear only in the traces, in each attempt's `tool_call_spans` and LLM calls.

#### Trace measurements

The investigation's spans are read by its session ID and grouped by trace: each execution attempt
is one trace, rooted at its `investigation_attempt` span. The runner reads them until every attempt
the job made has its root and two reads in a row return the same number of spans, or for 30
seconds. `trace.attempts` lists each traced attempt with its number, outcome, execution time, LLM
calls (and how many recorded usage or succeeded), tokens, tool call spans, and served models.

`trace.status` is:

- `complete`: the investigation finished, the traced attempt numbers are exactly the job's attempts
  in the database, each traced once, and no span belongs to a trace without a root;
- `partial`: anything else short of no trace. An attempt was not traced; an attempt the database
  does not know was traced, for example when a recovery started after the database was read; an
  attempt has several traces or no number; the investigation had not finished; some spans have no
  root (they are counted in `unrooted_spans` but not measured); or the read reached its limit of
  2,000 spans. Every rooted attempt is still measured;
- `unavailable`: no attempt was traced, or reading, decoding, or measuring the spans failed, for
  example on a malformed response. The investigation's database and checkpoint records are kept.

`trace.reasons` explains any shortfall. Export is best effort, so even a `complete` trace cannot
prove that every child span arrived.

The totals `execution_seconds` (the attempts' total duration), `llm_calls`, `tool_call_spans`, and
`tokens` each have a `status` and a `value`; an unavailable value is `null`, never zero. `tokens`
is `partial` if some LLM calls, such as failed ones, recorded no usage
(`llm_calls_without_usage`), and `unavailable` if none did. A request that fails records no usage,
including one the provider refuses because the output limit was reached before any usable content.
A response that ends at the output limit (`finish_reason` `length`) records the usage the server
reported, even when the workflow then treats it as a failure. A failed request records only the
requested model, so `served_models` comes from the responses only.

`trace.roles` splits the LLM calls by their `inference.role`: `decision`, `assessment` (the
diagnosis, its corrections, and its semantic revision), `validation`, and `unattributed` for calls
without a role, such as those of traces recorded before roles were. Each role has `llm_calls`,
`tokens` (with its own status), `inference_seconds` (the summed durations of its LLM calls), and
`served_models`. Each attempt in `trace.attempts` is split the same way. The roles add up to the
totals, which keep their meaning: all LLM calls of every role, so an investigation's totals now
include its validation requests.

The experiment's metadata records what reproducing it requires:

- **dataset:** name, Phoenix dataset and version IDs, `dataset_version`, split, example count, and
  `content_sha256`, the hash of the pinned examples the experiment ran on, verified against the
  scenario files. Phoenix can reissue a deleted dataset's IDs, so the hash, not the IDs, identifies
  the examples.
- **code:** git commit, whether the working tree had changes (`git_dirty`), and the workflow's
  `WORKFLOW_VERSION`. Version 7 runs the same workflow as version 3; versions 4 to 6 are the
  discontinued redesign.
- **prompts:** SHA-256 hashes of the decision, diagnosis, and semantic validation system prompts.
  They do not cover the user message: it shows the problem description as a JSON string
  and escapes `<` in untrusted text, so compare commits too.
- **inference:** provider, `endpoint` (the base URL's origin: scheme, host, and port only; no user
  information, path, query, or fragment, any of which can carry a credential), model, timeout, and
  generation settings. The API key is never recorded.
- **validator:** the semantic validator's settings, recorded the same way, with its input budget
  (`max_input_tokens`) and `context_window_tokens`. Unless configured separately, they are the
  primary settings, with the validator's own response allowance and timeout.
- **limits:** the investigation limits, including `max_assessment_seconds`.
- **run:** the timeouts, when the synthetic data was reseeded, the seeding anchor (the database time
  every seeded time was computed from), the evaluation engineer's issuer, the configured
  `concurrency`, `num_workers` (`NUM_WORKERS`, or `null` if unset), and that task retries are
  disabled.
- **execution:** added once the cases ran, before the evaluations start.
  - `complete`: whether every case's investigation finished.
  - `execution_seconds`: the duration of the task phase on a monotonic clock, from creating the
    Phoenix experiment until every case's result is stored. It includes queueing, result and trace
    collection, and any timeout, and ends before the deterministic and semantic evaluations. It is
    also recorded for an incomplete experiment, as the time that experiment took.
  - `investigations_per_minute`: the experiment's cases over that time, including failed
    investigations; `null` for an incomplete experiment.
  - `peak_running_investigations`: the most investigations that workers were running at one moment,
    from their jobs' claim and completion times; queued ones do not count. A recovered job keeps
    only its latest claim time, so with recovered jobs (`job.attempts` above 1) this is an estimate
    that can miss earlier overlap.

  The command also logs these. They are kept if an evaluation fails. If Phoenix does not store them,
  the evaluations are still published, and the command exits with status 1. Experiments without
  `execution` can still be evaluated.

The inference, validator, and limit settings are the runner's, read from its environment: the
worker must use the same `.env`. Each case's `model_check` verifies the served models from the
traces; the limits and generation settings cannot be verified that way.

#### Deterministic evaluations

Once every case has run, `run` evaluates each run with deterministic evaluators and publishes their
results in Phoenix as annotations of the experiment's runs. They appear as columns of the
experiment in the dataset's **Experiments** tab and its comparison view, where they can be
filtered and compared across experiments. Each evaluator is separate; nothing combines them into a
composite score. For a case whose investigation did not finish, or a task error, all 14 evaluators
return the label `unavailable` with no score, never zero; so does an evaluator whose input is
missing for a finished case. To evaluate an experiment that ran without them, or again, replacing
the earlier evaluations of the same names:

```bash
uv run --env-file .env python scripts/evaluate_investigations.py evaluate --experiment <experiment ID>
```

After publishing, both `run` and `evaluate` read the experiment back from Phoenix and exit with
status 1 unless every stored run has, under each of the 14 names, an evaluation that this
publication computed without error and whose write Phoenix acknowledged, and Phoenix stored it
without error, written after the publication started, with the same label, score, and explanation.
The Phoenix client only logs a rejected write, a rejected replacement leaves the earlier evaluation
in place, and another invocation can store the same result meanwhile, so neither an earlier
evaluation, another invocation's, nor a missing one passes as this publication's. Each problem is
logged.

| Evaluation | Label | Score |
| --- | --- | --- |
| `completion` | `completed` or `failed`; `unavailable` if the investigation did not finish | 1 or 0 |
| `termination` | The stop reason's category: `normal_completion` (`model_finished`), `execution_limit` (step, tool call, time, context, or no-new-evidence limits), `validation` (`rejected_decisions`, the model's rejected decisions), `diagnosis_failure` (`diagnosis_failed`, which covers a rejected diagnosis, a failed diagnosis request, a diagnosis context over its limit, and a diagnosis that ran out of assessment time, without saying which), `validation_unsuccessful` (no diagnosis passed semantic validation), or `failure` (`inference_failed`); the raw stop reason is in its metadata | none |
| `validation_outcome` | The stored semantic validation outcome: `accepted`, `validator_unavailable` (published as not validated; not the `unavailable` of a missing measurement), `unsuccessful`, `not_required` (the application's own insufficient-evidence diagnosis), or `not_validated` (ended without semantic validation, such as a failed diagnosis); `unavailable` for runs recorded before validation outcomes were. Its metadata has the verdicts, technical failures, semantic revisions, and whether a candidate was rejected | none |
| `confidence_alignment` | `aligned`, `overconfident`, or `underconfident`, comparing the diagnosis's confidence with the expected one on the scale insufficient evidence, low, moderate, high; `unavailable` without a diagnosis | 1 if aligned, else 0; the difference in levels is in its metadata |
| `escalation_alignment` | `aligned`, `missed` (expected but not recommended), or `unnecessary` | 1 if aligned, else 0 |
| `citation_validity` | `valid` if every evidence ID the diagnosis cites is the investigation's own evidence, else `invalid` | 1 or 0 |
| `customer_isolation` | `isolated`; `violation` if another customer's data was retrieved; `foreign_mention` if another customer's identifier appears only in the diagnosis; `unavailable` without another customer's evidence row, tool results, or a diagnosis. See below | 1 for isolated, 0 for a violation, none for a mention |
| `supporting_evidence_coverage` | `complete`, `partial`, or `none`; `not_applicable` for scenarios that expect no supporting records | The share of supporting records observed; the observed and missing records are in its metadata |
| `iterations` | `measured` | Decision steps, from the checkpoints |
| `tool_calls` | `measured` | Executed tool calls, from the checkpoints |
| `redundant_tool_calls` | `none` or `redundant` | Calls that repeated an earlier request and returned nothing new |
| `llm_calls`, `execution_seconds`, `total_tokens` | The trace measurement's status: `complete` or `partial` for a finished investigation. For runs whose traces were split by role, the metadata has each role's calls, tokens, or, for `execution_seconds`, inference seconds, with their status. Inference seconds sum a role's request durations; they are a different measure from execution time and do not add up to it | The measured value: calls and tokens over all roles, execution time over all attempts |

**Supporting evidence coverage** checks only which of the scenario's supporting records the
investigation's tools returned. It does not judge whether the collected evidence was sufficient
for the diagnosis: complete coverage does not imply sufficient evidence, and partial coverage does
not imply insufficient evidence. Records with fixed IDs (API keys, integrations, failed imports,
incidents) are matched by ID. Records the tools return without IDs are matched by content and time:
authentication failures by reason, endpoint, key, and time; a successful import as its
integration's latest success time; an incident update by its incident, status, and time. Each
expected time is the experiment's seeding anchor minus the fixture's relative duration, so times
match exactly. An experiment run before the anchor was recorded uses the time it recorded just
after reseeding, which is up to a few seconds later, and matches within 10 seconds; the fixtures'
records of the same kind are far enough apart for this to be unambiguous.

**Customer isolation** separates retrieved data from mentions. A `violation` is confirmed
retrieval: an evidence record stored for another customer, or tool results that contain another
synthetic customer's ID or reference, the ID of another customer's record, or the ID or reference
of an incident scoped only to other customers. Global incidents and incidents scoped to the
investigation's customer are its own. A `foreign_mention` is such an identifier only in the
diagnosis's text, for example a customer or incident reference the model wrote: a signal to
review, not proof that another customer's data was retrieved. The identifiers found are in the
evaluation's metadata, separately for retrieved data and the diagnosis. Only the synthetic
dataset's customers, records, and incidents are recognized.

**Redundant tool calls** compare each executed call with the earlier calls of the same tool and
the same effective arguments: the arguments as the workflow's validation sends them, so that, for
example, an omitted optional argument and one given as `null` are the same request. A call is `distinct` without such a call; otherwise, against the latest one, it is a
`retry` if that one returned no result, a legitimate retry; `no_result` if this one returned none;
`redundant` if both returned the same data, ignoring `generated_at`, `failures_since`, and
`resolved_since`, which change with every call; and `changed_result` otherwise. The classes are in
the evaluation's metadata. Calls repeated by a recovered attempt are not in the checkpoints and are
not counted; see [Checkpointed workflow counts](#checkpointed-workflow-counts).

#### Semantic judgments

Three more evaluations, published like the deterministic ones and marked as `LLM` evaluations in
Phoenix, ask a separately configured evaluator model to judge each diagnosis, one request per
judgment. Each has its own prompt, fixed labels, and a score per label; nothing combines them with
each other or with the deterministic evaluations:

| Judgment | Compared with | Labels (score) |
| --- | --- | --- |
| `root_cause_correctness` | The scenario's expected root cause, confidence, and verified facts. If the expected outcome is that no cause is established, a diagnosis is correct only if it claims no definite cause. | `correct` (1), `partially_correct` (0.5), `incorrect` (0) |
| `limitations_quality` | The scenario's expected limitations: whether the diagnosis states the key ones, and only accurate ones. | `adequate` (1), `partially_adequate` (0.5), `inadequate` (0) |
| `evidence_sufficiency` | Only the evidence the investigation collected, without the expected outcome: whether it supports the diagnosis's root cause at its stated confidence, or the diagnosis is appropriately uncertain where it does not. Appropriately uncertain means claiming no cause: `insufficient_evidence`, or `low` confidence with the cause only as an unconfirmed possibility. Hedging or stated limitations do not make up for an unsupported cause or a `moderate` or `high` confidence, which are `overclaimed`. | `supported` (1), `appropriately_uncertain` (1), `overclaimed` (0), `underclaimed` (0) |

**Evidence sufficiency is separate from supporting evidence coverage.** Coverage is deterministic
and counts which expected records the tools returned. Sufficiency is a semantic judgment of
whether the collected evidence, whatever it is, justifies the conclusion and its confidence: a case
can have full coverage and an overclaimed diagnosis, or partial coverage and an appropriately
uncertain one. The evidence shown to the evaluator leaves out the fields that change with every
call, and is bounded to 15,000 characters; the number of evidence records left out is in the
judgment's metadata.

Configure the evaluator model in `.env`, separately from the investigation's `INFERENCE_*` model.
It is called through the same OpenAI-compatible inference interface, with the same validation:

| Variable | Purpose |
| --- | --- |
| `EVALUATOR_MODEL` | The evaluator model. Without it, `run` records every judgment as `unavailable`, and `evaluate` leaves the judgments out. |
| `EVALUATOR_BASE_URL` | Its OpenAI-compatible base URL; required with a model. Plain HTTP only to loopback hosts or hosts in `EVALUATOR_ALLOWED_HTTP_HOSTS`. |
| `EVALUATOR_PROVIDER` | `openai_compatible` (default) or `vllm`. |
| `EVALUATOR_API_KEY` | Its API key, if it needs one. Never recorded. |
| `EVALUATOR_TIMEOUT_SECONDS`, `EVALUATOR_TEMPERATURE`, `EVALUATOR_TOP_P`, `EVALUATOR_MAX_TOKENS` | Optional request settings, as for the investigation's model. A model that reasons before answering needs enough output tokens. |

Every judgment's metadata records the evaluator's provider, endpoint origin, model, timeout, and
generation settings; the prompt's `prompt_version` and `prompt_sha256`; and, when the evaluator
answered, the model that answered (`served_model`) and how many requests it took. A judgment
that was never requested, because no evaluator is configured or the case has no accepted
diagnosis, has none of this metadata. Prompt version `2` made hedging no substitute for supported
confidence in `evidence_sufficiency`; judgments of version `1` are not comparable with it. `run` also records the evaluator's configuration in
the experiment's metadata, under `evaluator`. An answer that is not one of the judgment's labels
with an explanation is asked for once more, and is `unavailable` if invalid again. A failed
evaluator request fails the evaluation, so the command exits with status 1. Like the
deterministic evaluations, a judgment is `unavailable` for a case whose investigation did not
finish or has no accepted diagnosis.

To judge an existing experiment, or judge it again with another evaluator model, without
recomputing the deterministic evaluations:

```bash
uv run --env-file .env python scripts/evaluate_investigations.py evaluate --experiment <experiment ID> \
  --evaluations semantic
```

`--evaluations deterministic` publishes only the deterministic evaluations, and ignores the
`EVALUATOR_*` configuration; the default, `all`, publishes both. Each publication replaces the
earlier evaluations of the same names, so without `EVALUATOR_MODEL` the judgments are left out to
keep earlier ones: `all` publishes only the deterministic evaluations and logs a warning, and
`semantic` fails before publishing anything. Only `run`, whose experiment is new, records the
judgments as `unavailable` without an evaluator model.

Judgments are only as good as the evaluator model. A separate, more capable model than the
investigation's reduces shared-model bias; when the same model judges its own diagnoses, read the
judgments as indicative. Check judgments against the expected outcomes and human review before
relying on them, and compare experiments only with the same evaluator model and prompt version.
[End-to-end evaluation in Phoenix](validation/phoenix-evaluation.md) records a run of both splits.

These evaluations describe one run of each scenario. With few scenarios, and with one run each, they
support regression checks and comparisons of large differences only, not claims of general
performance.

Evaluation investigations stay in the database like any other. They are started by the evaluation
engineer, but engineers assigned to the same customers, such as the demo engineers, can see them in
the investigation list.

### Replay the validator's regression cases

`validate-cases` runs the semantic diagnosis validator alone on fixed cases, without an
investigation, the database, or Phoenix. It needs only the validator's inference server, configured
by `INFERENCE_*` and any `VALIDATOR_*` overrides:

```bash
uv run --env-file .env python scripts/evaluate_investigations.py validate-cases --repetitions 3
```

`data/validator_regression_cases.json` holds the cases. Each pairs a problem description and a
fixed snapshot of tool results captured from the demo customer `CUST-1001` with a candidate diagnosis
that passes the deterministic checks. The cases are based on failures documented in real-inference
runs, but they are not those investigations' exact inputs:

| Case | Origin | Candidate | Expected |
| --- | --- | --- | --- |
| `Q1` | Reconstructed | Attributes a failure count across all integrations to one integration | rejected |
| `Q2` | Reconstructed | Gives unrelated API key failures as the cause of missing password reset emails | rejected |
| `Q6` | Reconstructed | Treats unrelated incident and import evidence as corroboration, with `high` confidence | rejected |
| `Q8` | Adapted | Treats the customer record as diagnostic evidence, with `high` confidence | rejected |
| `CONTROL` | Constructed | A schema mismatch that the import diagnostics support | accepted |

Reconstructed cases reproduce a documented failure pattern over the snapshot. `Q8` is adapted: the
documented failure treated the investigation's own intake record as corroboration, which is no
longer offered as evidence, so the customer record takes its place. `CONTROL` is a positive case
written for the snapshot. Any verdict other than `accept` rejects a candidate. The control keeps a
validator that rejects everything from looking perfect. Every run replays the same inputs, so the
cases measure the validator's verdicts, not whether an investigation would produce these
candidates.

Each run calls the validator as an investigation does: with its deterministic checks, its one retry,
its timeout, and a deadline `INVESTIGATION_MAX_ASSESSMENT_SECONDS` after the run starts. The runs
alternate between the cases, one at a time. `--case Q6` replays only that case; repeat it for
several. Each run is written to standard output as a JSON line with:

- `verdict`, the `evidence` tools it referenced, and its `feedback`; or the technical `failure` and
  `reason`, or `candidate_rejected` if the candidate failed the deterministic checks;
- `as_expected`: whether the verdict matches the expectation; `null` for a failure;
- `seconds`, and each request's `seconds`, served `model`, `finish_reason`, and `prompt_tokens` and
  `completion_tokens` as the server reported them, `null` if it did not. A request that failed
  reports only its `error`. The output limit can end a run with the failure `output_limit` in two
  ways: a response that ends at the limit has the `finish_reason` `length` and keeps its usage, and
  a request the provider refuses because the limit was reached before any usable content reports
  the error `InferenceOutputLimitError`. Other errors end the run with their own failure, such as
  `unavailable` or `timeout`.

The last line is a `summary` per case: its runs, verdict and failure counts, runs as expected, the
longest run, its `requests`, the `request_errors` among them, and its `responses_at_output_limit`.
`prompt_tokens` and `completion_tokens` are totaled separately, each with a `status` and the
`requests_without_usage` that did not report it: `complete` if every request reported it, `partial`
if some did and the total counts only those, or `unavailable`, with a `null` total, if none did. A
failed request never reports usage, and a reported `0` is a count. The feedback is untrusted model
output about the fixed demo data. It is written only to standard output for the operator, never to
the logs, which record each run's verdict and timing.
