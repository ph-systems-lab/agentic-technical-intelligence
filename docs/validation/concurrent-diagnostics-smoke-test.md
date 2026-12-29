# Concurrent diagnostics smoke test with real inference

**Date:** 2026-12-14 · **Workflow version:** 5 · **Model:**
`amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` on vLLM 0.33.0 (ROCm, Radeon AI PRO R9700),
`--max-model-len 16384`, `--reasoning-parser=gemma4`, temperature 0.3, top-p 0.95 · **Stack:**
`scripts/run_local.sh` with 12 workers, default investigation limits, Phoenix 21.1.0, Prometheus
and Grafana.

This records an operational check of concurrent diagnostic execution with real inference, the local
stack, and the Demo Mode demonstrations. It is not a quality evaluation: investigation quality and
performance were not assessed, and prompts and models were not tuned.

## Runs

Thinking was disabled (`INFERENCE_THINKING=false`, exported over `.env`) for the first 18
investigations, then enabled (`INFERENCE_THINKING=true`) for a bounded retry of the demonstrations.

| Run | Thinking | Investigations | Completed | Failed (`rejected_decisions`) |
| --- | --- | --- | --- | --- |
| Synthetic scenarios, both splits, concurrency 4 | off | 11 | 8 | 3 (SYN-INCIDENT-003, SYN-IMPORT-004, SYN-AUTH-004) |
| AI investigation demo, through the API | off | 4 | 0 | 4 |
| SSE reconnection demo, through the API | off | 1 | 1 | 0 |
| Worker recovery demo, through the API | off | 1 | 1 | 0 |
| Worker hung during a batch | off | 1 | 0 | 1, after recovery succeeded |
| AI investigation tour, in Chrome | on | 1 | 1 | 0 |
| Worker recovery tour, in Chrome | on | 1 | 1 | 0 |
| AI investigation demo, through the API, three at once | on | 3 | 3 | 0 |

Demonstrations were started as the demo engineer `alice`, signed in through the real Keycloak flow.
The Chrome runs used a headless browser and followed each tour to its final step.

## Infrastructure results

No production defect was found. No unexpected infrastructure failure was observed: every
investigation failure was a model decision rejected by validation, and the injected interruptions
produced the expected recovery and fencing behavior.

- **Concurrent execution:** each investigation that selected tools ran batches of 2–3 different
  calls, whose `execute_call` spans overlap in time in Phoenix, and consolidated each batch once.
- **Recovery during a batch:** the MCP server was paused (`SIGSTOP`) so that a 3-call batch was
  checkpointed with no results, then the owning worker was paused and the MCP server resumed. The
  lease expired after about 29 seconds, another worker reclaimed the job as attempt 2, and the
  resumed batch kept the checkpointed call IDs and attempt numbers. Exactly 3 evidence rows were
  stored. When the stale worker resumed, its calls failed and the lease fence refused its writes.
  Phoenix showed 2 attempt traces with 6 physical `tool_call` spans for the 3 checkpointed attempts,
  matching by call ID and attempt, and 1 `join`. The investigation then failed on a later rejected
  decision.
- **Worker recovery demo and tour:** phases `requested`, `interrupted`, `reclaimed`, and
  `recovered`; attempt 2 completed the investigation. Real tool calls finish within milliseconds, so
  the demo's interruption lands after the batch has joined; the hung-worker run above covers a batch
  in flight.
- **SSE reconnection:** after disconnecting at the first evidence, the probe reported 2 missed
  evidence records. The reconnect with the last evidence ID delivered exactly those 2, then
  activity, `status: completed`, and `end`, without duplicates; the streamed evidence matched the
  checkpoint.
- **Customer isolation:** `alice` received `404` for an investigation of `ben`'s customer
  `CUST-1003`, which `ben` could read, and `404` for an unknown ID. Demo Mode access was `200` for
  `alice` and `403` for `ben`.
- **Browser tours:** each AI investigation tour step waited for live data and ended on the completed
  diagnosis. The only console errors were expected `404` answers from
  `GET /demo/worker-recovery/<id>` before an interruption was requested.
- **Metrics:** for the 18 investigations with thinking disabled, worker claims (18 new, 2 recovered)
  and attempt outcomes (10 completed, 8 failed, 1 canceled, 1 lease lost) matched the runs; there
  were no credential retries or processing errors. Every panel of both Grafana dashboards had data,
  except the NVIDIA GPU queries, which are expected to be empty under ROCm.

## Model limitation: decision format with thinking disabled

With thinking disabled, Gemma 4 often adds a top-level `"reason"`, or sometimes `"purpose"`, key to
an otherwise valid `call_tools` decision. Decisions must have exactly the documented fields, so
validation rejects it. The rejection reason restates the expected format without naming the
unexpected key, the model repeats it, and two consecutive rejections fail the investigation. This
caused all 8 failures, mostly at the second decision. Replaying recorded responses through the
decision parser reproduced the rejections. The decision prompt does not ask for these keys.

With thinking enabled, 5 of 5 demo investigations completed. One decision was rejected, and the
model's next decision was accepted. The sample is small, but keep thinking enabled for Gemma 4 (see
[Model reasoning](../phoenix.md#model-reasoning)).
