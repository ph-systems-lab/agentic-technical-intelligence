# Hypothesis-driven workflow smoke test with real inference

**Dates:** 2026-12-15 and 2026-12-16 · **Workflow version:** 6 · **Model:**
`amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` on vLLM 0.33.0 (ROCm, Radeon AI PRO R9700),
`--max-model-len 16384`, `--reasoning-parser=gemma4`, thinking enabled, temperature 0.3, top-p
0.95, no generation limit · **Stack:** `scripts/run_local.sh` with 12 workers, default
investigation limits (context budget 6,000 estimated tokens), Phoenix with content capture.

This records an operational check of the hypothesis-driven workflow with real
inference. It is not a quality evaluation: each development scenario ran once, prompts and models
were not tuned, and differences between runs are descriptive, not controlled comparisons.

## Runs

| Run | Settings | Investigations | Outcome |
| --- | --- | --- | --- |
| A, 2026-12-15 | timeout 120 s, concurrency 4 | 6 development | 6 failed: 5 formulation timeouts (`inference_failed`), 1 `rejected_decisions` |
| B, 2026-12-15 | timeout 300 s, concurrency 4 | 6 development | stopped early: 2 `rejected_decisions`, 4 interrupted by stopping the stack |
| Recovery, 2026-12-16 | timeout 300 s | the 4 interrupted in B | 4 completed, diagnoses accepted |
| C, 2026-12-16 | timeout 300 s, concurrency 6, revised formulation prompt and reference feedback | 6 development | 2 completed (accepted), 3 `inference_failed`, 1 `rejected_decisions` |

Phoenix experiments: run A `RXhwZXJpbWVudDoyMg==`, run C `RXhwZXJpbWVudDoyNA==`; run B's is
incomplete.

## Workflow results

No production defect was found.

- **Phase routing:** every investigation that reached formulation ran `discover` before it, and
  every one that reached the investigator ran `formulate` before that; a phase repeated only
  after a rejected answer, and no trace returned to an earlier phase.
- **Concurrent batches:** every multi-call batch had overlapping `execute_call` spans and one
  `join`.
- **Correction and rejection:** formulation answers rejected for malformed references were asked
  again with the reason, and one corrected answer was recorded. Two consecutive rejected answers
  failed investigations with `rejected_decisions`, in each case within a single phase. That the
  rejection count spans phases, and that the investigator's batches recover like discovery's, is
  shown by the automated workflow and PostgreSQL tests, not by these runs.
- **Cancellation:** stopping the stack sent SIGTERM to four workers during formulation. The worker
  logs record each in-flight inference request as canceled and each workflow as `Workflow
  canceled` with `reason=worker shutdown`, all within the same second, and the jobs were left to
  recovery. The time between the signal and each cancellation was not recorded. Timed-out
  requests were freed on the server: in the vLLM log, running requests fell from 4 to 1 and KV
  cache use from 19.8% to 3.2% at the timeouts.
- **Recovery:** after a restart the next morning, all four jobs were reclaimed after lease expiry
  as attempt 2 and resumed from their checkpoints at `formulate`. Because the duration limit counts
  from the first start, each stopped at once with `time_limit` and was diagnosed from the evidence
  already collected; all four diagnoses were accepted. Their tool call and evidence counts were
  unchanged from the checkpoints written before the interruption, and no tool call was logged for
  them after the restart; the evidence was compared by count, not record by record.
- **Completed investigations:** in run C, two scenarios completed with accepted diagnoses whose
  root causes match the scenarios' expected outcomes and cite observed evidence. Both claimed high
  confidence where moderate is expected.
- **Context:** the largest decision context was 4,485 of 6,000 estimated tokens; no evidence was
  omitted and no investigation stopped with `context_limit`. Budgets of 8,000 and 12,000 tokens
  were considered but not run, because no context pressure was observed at 6,000; their
  trade-offs were not measured.

## Measurements

From Phoenix LLM spans, worker logs, the vLLM log, and 5-second GPU samples. Each row covers the
requests of one run's six investigations, counted once; token counts and latencies are of the
requests that completed, and failed requests are counted separately. Completion tokens include
reasoning, which was about 90 to 95% of them.

| Step | Run | Requests | Completed | Completion tokens, median / max | Seconds, median / max | Not completed |
| --- | --- | --- | --- | --- | --- | --- |
| `discover` | A | 6 | 6 | 1,128 / 1,582 | 19 / 28 | |
| `discover` | B | 6 | 6 | 1,326 / 1,504 | 22 / 27 | |
| `discover` | C | 6 | 6 | 793 / 1,439 | 19 / 36 | |
| `formulate` | A | 6 | 1 | 8,793 | 118 | 5 timed out at 120 s |
| `formulate` | B | 10 | 6 | 7,477 / 11,102 | 138 / 204 | 4 canceled by the shutdown |
| `formulate` | C | 6 | 4 | 5,543 / 7,110 | 144 / 186 | 2 timed out at 300 s |
| `investigate` | A, B | 2, 2 | 2, 2 | 1,616 / 1,983; 1,203 / 1,551 | 20 / 25; 23 / 29 | |
| `investigate` | C | 5 | 4 | 848 / 1,359 | 23 / 37 | 1 filled the window after 190 s |
| `diagnose` | C | 2 | 2 | 2,797 / 3,155 | 71 / 79 | |
| `validate` | C | 2 | 2 | 885 / 1,093 | 19 / 21 | |

- **Serving:** vLLM ran up to 4 (A, B) or 6 (C) requests at once, none waiting; KV cache use stayed
  at or below 27% of 80,238 tokens. Aggregate generation was about 220 tokens per second at either
  concurrency, so each request ran at about 55 tokens per second at 4 and 37 at 6. The GPU was
  fully busy whenever requests ran; VRAM peaked at 26.9 GB.
- **Earlier workflow:** in the 2026-12-10 development run of workflow version 4 (same model and
  settings, concurrency 6), decisions generated a median of 587 and at most 2,982 tokens, and each
  investigation took 78 to 232 seconds. One formulation now often takes as long as an earlier
  investigation.
- **Generation limit:** no request sets a generation limit. One investigator request in run C
  reasoned until it filled the 16,384-token context window (`InferenceOutputLimitError`); no other
  request reached it.

## Model limitations

- **Formulation reasoning:** the model identifies plausible hypotheses early, then repeatedly
  rechecks and rewrites its findings, relations, and output. Run C's revised prompt, which frames
  formulation as a provisional start and asks for meaningful rather than exhaustive records, was
  followed by shorter completed formulations: across the four completed in run C and the five
  completed in runs A and B that had captured output, median reasoning was 17,200 instead of
  23,400 characters, with fewer self-corrections per character. Two of run C's formulations still
  ran past 300 seconds, by which time each had likely generated about 11,000 tokens at the
  measured rate, and timed out. Runs differ in concurrency and scenarios ran once, so this is not a
  controlled improvement.
- **References:** before the revised prompt and feedback, 5 of 7 completed formulations named a new
  hypothesis `H1` instead of a temporary `N` reference; in run C, none did.
- **Unexpected keys:** in run C, one investigation's calls carried an extra `tool_name` key beside
  `tool` twice in a row; strict validation rejected both, as for the extra keys in the
  [concurrent diagnostics smoke test](concurrent-diagnostics-smoke-test.md).
- **Interpretation:** in run A, the investigator gave an interpretation when no results awaited
  one, which validation rejects. Run C's contexts state explicitly when no interpretation is
  expected; it did not recur.
- **Confidence:** completed diagnoses tended to overstate confidence and causal links.

## Not changed, for later optimization

Per-step thinking or model selection, reasoning or generation token limits, context-budget tuning,
retry-policy changes, and inference configuration abstractions were left unchanged; formal
quality evaluation follows the state-aware final assessment, in the [architecture evaluation](architecture-evaluation.md).
