# Pre-redesign investigation baseline 

The investigation workflow as it was before the hypothesis-driven redesign, as the reference for later comparisons.
Two runs of the development split, one investigation at a time and six at once, judged afterwards
by a separate model. Compare only like with like: see
[Comparing with this baseline](#comparing-with-this-baseline). See
[Evaluate investigations](../phoenix.md#evaluate-investigations) for what each measure means. The
[semantic validation evaluation](semantic-validation-evaluation.md) compares semantic validation,
without the redesign, with these runs.


## Experiments

| | Sequential | Concurrent |
| --- | --- | --- |
| Phoenix experiment | `RXhwZXJpbWVudDoxNA==` | `RXhwZXJpbWVudDoxNg==` |
| Working tree | Clean | Clean |
| Seed anchor (UTC) | 2026-12-07 21:33:33.172885 | 2026-12-08 09:57:49.747055 |
| Cases at once / workers | 1 / 12 | 6 / 12 (peak running: 6) |
| Investigations completed | 5 of 6 | 6 of 6 |
| First queued to last finished | 395.6 s | 155.5 s |
| Task phase (`execution_seconds`) | not recorded | 160.4 s (2.245 investigations per minute) |

The second revision changes only the evaluation runner, its tests, and its documentation, so both runs used
the same workflow (version 1) and prompts. The sequential run predates the recorded task phase,
concurrency, and worker count; its worker count was checked on the running processes. Every trace
is complete, every job took one attempt, and every response came from the requested model.

`RXhwZXJpbWVudDoxNQ==` is an earlier concurrent run of uncommitted runner code. Do not use it as a
baseline.

## Configuration

- **Dataset:** synthetic v2.1.0, development split, 6 scenarios, content SHA-256
  `ce3faf4743b61a2144ad47bfeb11759095f0a89b75250d8ee52bf1535597e110`.
- **Model:** `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor`, revision
  `5f5d9fa560e8eeabead101c85f1d639e1b5f8716`: 4-bit integer weights (symmetric, group size 64,
  compressed-tensors), 16-bit activations.
- **Reasoning:** on, with `INFERENCE_THINKING=true` and `VLLM_REASONING_PARSER=gemma4`.
- **Sampling:** temperature 0.3, top-p 0.95, no output token limit, no seed. vLLM also applies top-k
  64 from the model's `generation_config.json`.
- **Backend:** vLLM 0.33.0 (`vllm/vllm-openai-rocm:v0.33.0-rocm100`) on a Radeon AI PRO R9700, with
  `--max-model-len=16384 --gpu-memory-utilization=0.85`, a KV cache of 80,341 tokens, prefix caching
  on, and otherwise default settings. One server ran throughout.
- **Limits (defaults):** 8 steps, 5 tool calls, 600 seconds, 6,000 context tokens, 2 consecutive
  calls without new evidence, 2 consecutive rejected decisions; 120 seconds per inference request.
- **Evaluator:** `gpt-6-luna` through the OpenAI API, default sampling, 300-second timeout,
  evaluation prompt version `2`. It judged the stored experiments on 2026-12-08, without running
  any investigation again; their results and metadata were unchanged afterwards.

## Performance

Each cell is sequential / concurrent. Time is the investigation's execution time in the worker.

| Scenario | Seconds | LLM calls | Tool calls | Total tokens | Completion tokens |
| --- | --- | --- | --- | --- | --- |
| SYN-AUTH-001 | 36.7 / 94.2 | 3 / 3 | 1 / 1 | 8,615 / 9,256 | 3,271 / 3,912 |
| SYN-AUTH-003 | 57.7 / 128.9 | 4 / 4 | 2 / 2 | 12,693 / 13,629 | 5,338 / 6,274 |
| SYN-IMPORT-001 | 29.7 / 65.9 | 3 / 3 | 1 / 1 | 8,055 / 7,885 | 2,773 / 2,603 |
| SYN-IMPORT-003 | 40.8 / 86.2 | 4 / 4 | 2 / 2 | 11,270 / 10,957 | 3,753 / 3,440 |
| SYN-INCIDENT-001 | 38.2 / 106.9 | 3 / 3 | 1 / 1 | 8,869 / 9,952 | 3,514 / 4,597 |
| SYN-INCIDENT-002 | 166.0 / 154.5 | 5 / 6 | 3 / 4 | 9,914 (partial) / 19,582 | 4,267 (partial) / 8,614 |

In the sequential run, SYN-INCIDENT-002 ended with `diagnosis_failed`: its diagnosis request reached
the 120-second inference timeout, with no other case running. That request recorded no tokens. It is
kept as a result, not rerun.

## Diagnosis quality

Each cell is sequential / concurrent, or one value if both are the same.

| Scenario | Confidence (expected) | Escalation | Coverage | Root cause | Limitations | Evidence sufficiency |
| --- | --- | --- | --- | --- | --- | --- |
| SYN-AUTH-001 | high (moderate) | aligned | complete | partially correct | inadequate | supported |
| SYN-AUTH-003 | moderate (low) | missed | complete | incorrect | partially adequate | supported |
| SYN-IMPORT-001 | high (moderate) | aligned | complete | correct | inadequate | supported |
| SYN-IMPORT-003 | high (low) | missed | complete | incorrect | inadequate / partially adequate | overclaimed |
| SYN-INCIDENT-001 | high (moderate) | aligned | partial | partially correct | inadequate | overclaimed |
| SYN-INCIDENT-002 | none / insufficient evidence (low) | unavailable / aligned | not applicable | unavailable / correct | unavailable / inadequate | unavailable / appropriately uncertain |

- No diagnosis has the expected confidence: the five scenarios diagnosed in both runs are
  overconfident in both, and SYN-INCIDENT-002 is underconfident.
- Root causes: 1 correct, 2 partially correct, and 2 incorrect of 5 (sequential); 2, 2, and 2 of 6
  (concurrent). No diagnosis has adequate limitations.
- Every investigation was isolated to its customer, every accepted diagnosis's citations were valid,
  and no tool call was redundant.

## Limitations

- **Small synthetic dataset:** six curated, fictional scenarios, two per category, written with
  knowledge of the tools. A single case represents approximately 17 percentage points in a
  six-case evaluation. The results show large differences and regressions on these scenarios,
  not general or production quality.
- **Development cases only:** these scenarios are used to iterate on the agent, so improvements on
  them can be overfitting. The held-out split was not run.
- **One run each:** sampling is unseeded, and results vary: SYN-INCIDENT-002 failed once and
  completed once. The runs do not show an effect of concurrency on quality.
- **Latency depends on the setup:** the five scenarios completed in both runs took 2.1 to 2.8 times
  longer with six at once. Prefix caching was on, and the cache state before each run was not
  controlled.
- **The judge is not ground truth:** `gpt-6-luna` is independent of the investigation's model, which
  avoids a model judging itself, but its judgments were not validated by human review, and it has
  its own errors and biases. It ran once, at its default sampling, and its name is not a dated
  snapshot, so the model behind it can change.
- **Known judging problems:** for SYN-INCIDENT-001, the judge counted the storage failover as an
  unsupported addition, though the incident record states it and only the reference omits it. It
  also found no evidence that the customer is affected, though the tool returns only incidents that
  affect the customer, which the judge is not told.
- **Distinct evaluation dimensions:** for SYN-AUTH-003, the judge found the diagnosis incorrect
  against the reference and supported by the evidence. These judgments assess different dimensions
  and can both be valid.

## Comparing with this baseline

- Use the same dataset version and hash, model revision, inference configuration, and worker count.
  Compare concurrency 1 with the sequential run and concurrency 6 with the concurrent one. Report any
  changed limit or metric definition.
- The prompts changed after these runs: the problem description is sent as a JSON string
  instead of plain text, and `<` in it and in evidence is escaped as `\u003c`, which counts as 6
  tokens toward the context limit. The recorded system prompt hashes do not show this change; use
  the commit. Report it as a difference from this baseline.
- Compare total times by the same measure: only the concurrent run recorded `execution_seconds`.
- These runs predate semantic validation. Investigations now also send validation requests, which
  the totals of LLM calls and tokens include, and which add to execution time.
  - **Calls and tokens:** these runs' calls have no role and were all decision and diagnosis
    requests. Compare them with the sum of the current `decision` and `assessment` roles in
    `trace.roles`, and report the totals including validation separately. Compare tokens only where
    both sides' token status is `complete`, or report the comparison as partial.
  - **Time:** compare `execution_seconds`, the whole attempts' duration, with the current
    `execution_seconds`, which includes validation. A role's `inference_seconds` sums its request
    durations; it is a different measurement, and these runs have no role-level timing to compare
    it with.
- A diagnosis that fails semantic validation now fails the investigation, with the termination
  category `validation_unsuccessful`, which these runs could not have.
- Use the same evaluator and prompt version. If `gpt-6-luna` may have changed, judge these
  experiments again together with the new ones; that replaces their stored judgments, which the
  table above preserves.
- The raw results and traces are not published; experiment IDs identify them in the original local
  Phoenix instance.
