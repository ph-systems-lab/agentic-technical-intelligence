# End-to-end evaluation in Phoenix

This records runs of `scripts/evaluate_investigations.py run` per split, to verify the evaluation
process end to end: datasets, experiments through the worker with real inference, deterministic
evaluations, and LLM judgments, all published and verified in Phoenix. See
[Evaluate investigations](../phoenix.md#evaluate-investigations) for what each field and evaluation
means. They are not model assessments: one run per scenario, with the investigation's own model as
the evaluator, is indicative only. The baseline comes first; earlier runs are kept below as history.
For the Gemma 4 baseline that the workflow redesign is compared with, see
[Pre-redesign investigation baseline](pre-redesign-baseline.md).

## Baseline

**Date:** 2026-11-26 · **Dataset:** synthetic v2.1.0, both splits · **Code:** clean working tree (`git_dirty: false`) · **Evaluation prompt version:** `2` · **Investigation and evaluator
model:** `RedHatAI/Qwen3-8B-quantized.w4a16` on vLLM 0.33.0 (ROCm, Radeon AI PRO R9700),
`VLLM_REASONING_PARSER=qwen3`; investigation `INFERENCE_TEMPERATURE=0.3`, `INFERENCE_TOP_P=0.95`;
evaluator `EVALUATOR_PROVIDER=vllm`, `EVALUATOR_TEMPERATURE=0`, `EVALUATOR_TIMEOUT_SECONDS=300` ·
**Limits:** defaults.

### Process

| Split | Experiment | Runs | Evaluations stored | Problems | Exit |
| --- | --- | --- | --- | --- | --- |
| development | `RXhwZXJpbWVudDo3` | 6 of 6 finished | 96 (6 × 16: 78 `CODE`, 18 `LLM`) | 0 | 0 |
| held-out | `RXhwZXJpbWVudDo4` | 5 of 5 finished | 80 (5 × 16: 65 `CODE`, 15 `LLM`) | 0 | 0 |

- No task errors, no stored annotation errors, and no errors in the runner, worker, or MCP server
  logs. Every trace was complete, and the served model matched the requested one in every case.
- Every judgment the evaluator answered took one request; none was invalid or `unavailable`
  because of the evaluator.
- Three investigations failed, recorded as results, with their judgments and the deterministic
  evaluations that need a diagnosis `unavailable`: SYN-IMPORT-001 and SYN-AUTH-002 with
  `diagnosis_failed` (both diagnosis attempts claimed `high` confidence from one source), and
  SYN-INCIDENT-003 with `diagnosis_failed` (both attempts omitted the root cause at a confidence
  other than `insufficient_evidence`). SYN-INCIDENT-002's first diagnosis was rejected for the same
  reason as SYN-IMPORT-001's, and its second accepted.

### Results

| Scenario | Split | Outcome | Confidence | Root cause | Limitations | Evidence sufficiency | Supporting coverage | Confidence alignment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYN-AUTH-001 | development | completed | moderate | correct | inadequate | supported | complete | aligned |
| SYN-IMPORT-001 | development | diagnosis failed | — | unavailable | unavailable | unavailable | complete | unavailable |
| SYN-INCIDENT-001 | development | completed | moderate | partially correct | partially adequate | overclaimed | none | aligned |
| SYN-AUTH-003 | development | completed | moderate | partially correct | inadequate | overclaimed | complete | overconfident |
| SYN-IMPORT-003 | development | completed | high | incorrect | partially adequate | overclaimed | complete | overconfident |
| SYN-INCIDENT-002 | development | completed | moderate | partially correct | partially adequate | supported | not applicable | overconfident |
| SYN-AUTH-002 | held-out | diagnosis failed | — | unavailable | unavailable | unavailable | complete | unavailable |
| SYN-AUTH-004 | held-out | completed | moderate | incorrect | partially adequate | overclaimed | complete | overconfident |
| SYN-IMPORT-002 | held-out | completed | moderate | correct | partially adequate | supported | complete | aligned |
| SYN-IMPORT-004 | held-out | completed | moderate | incorrect | inadequate | overclaimed | none | aligned |
| SYN-INCIDENT-003 | held-out | diagnosis failed | — | unavailable | unavailable | unavailable | not applicable | unavailable |

Every finished investigation was isolated to its customer, and every citation was valid. No
investigation made a redundant tool call. Investigations took two iterations, except SYN-IMPORT-003
(four), and one tool call, except SYN-IMPORT-003 (three); three to five LLM calls, 18 to 46 seconds,
and about 5,300 to 11,800 tokens each.

Of eight accepted diagnoses, two root causes are correct, three partially correct, and three
incorrect; five are judged overclaimed. The deterministic and semantic measures disagree in places,
as separate measures can: SYN-INCIDENT-002 is `overconfident` by the expected confidence but
`supported` by the evaluator, and SYN-INCIDENT-001 and SYN-IMPORT-004 are `aligned` in confidence
but `overclaimed`. These results describe the workflow (version 1) and model evaluated then; they were not used to
change the workflow, its prompts, the model, or the dataset.

### Limitations

- **Shared model:** the evaluator is the investigation's model, the only one served locally, so its
  judgments may share its blind spots; a separate, more capable evaluator model is preferred.
- **Not validated:** the judgments have not been checked against human review. Compare experiments
  only with the same evaluator model and prompt version; these version `2` judgments are not
  comparable with the version `1` ones below.
- **One run per scenario:** results vary between runs; SYN-AUTH-002 completed and SYN-AUTH-001
  failed in the earlier run, and the reverse here. Five held-out cases support regression checks
  only.

## Earlier run: prompt version 1, uncommitted code

**Date:** 2026-11-26 · **Dataset:** synthetic v2.1.0, both splits · **Investigation and evaluator
model:** `RedHatAI/Qwen3-8B-quantized.w4a16` on vLLM 0.33.0 (ROCm, Radeon AI PRO R9700),
`VLLM_REASONING_PARSER=qwen3`; investigation `INFERENCE_TEMPERATURE=0.3`, `INFERENCE_TOP_P=0.95`;
evaluator `EVALUATOR_PROVIDER=vllm`, `EVALUATOR_TEMPERATURE=0`, `EVALUATOR_TIMEOUT_SECONDS=300` ·
**Limits:** defaults · **Code:** uncommitted changes during development, so the
experiments record `git_dirty: true`.

### Process

| Split | Experiment | Runs | Evaluations stored | Problems | Exit |
| --- | --- | --- | --- | --- | --- |
| development | `RXhwZXJpbWVudDo1` | 6 of 6 finished | 96 (6 × 16: 78 `CODE`, 18 `LLM`) | 0 | 0 |
| held-out | `RXhwZXJpbWVudDo2` | 5 of 5 finished | 80 (5 × 16: 65 `CODE`, 15 `LLM`) | 0 | 0 |

- Each experiment's metadata records the dataset's content hash, the seeding anchor, the code,
  prompt, inference, and limit settings, and the evaluator's configuration; every judgment's
  metadata records the evaluator model, the model that answered, and the prompt's version and hash.
- Every trace was complete, and the served model matched the requested one in every case.
- Two development investigations failed, and were recorded as results: SYN-AUTH-001 with
  `diagnosis_failed` (both diagnosis attempts claimed `high` confidence from one source and were
  rejected) and SYN-IMPORT-001 with `inference_failed` (a decision request reached the 120-second
  inference timeout). Their judgments, and the deterministic evaluations that need a diagnosis, are
  `unavailable`.
- Without `EVALUATOR_MODEL`, `evaluate --evaluations semantic` on the earlier experiment
  `RXhwZXJpbWVudDoz` published 18 `unavailable` judgments without a score, and left its 78
  deterministic evaluations unchanged.

### Results

| Scenario | Split | Root cause | Limitations | Evidence sufficiency | Supporting coverage | Confidence |
| --- | --- | --- | --- | --- | --- | --- |
| SYN-AUTH-001 | development | unavailable | unavailable | unavailable | complete | unavailable |
| SYN-IMPORT-001 | development | unavailable | unavailable | unavailable | none | unavailable |
| SYN-INCIDENT-001 | development | partially correct | inadequate | supported | partial (0.8) | aligned |
| SYN-AUTH-003 | development | incorrect | inadequate | supported | complete | overconfident |
| SYN-IMPORT-003 | development | incorrect | partially adequate | overclaimed | complete | overconfident |
| SYN-INCIDENT-002 | development | partially correct | partially adequate | appropriately uncertain | not applicable | overconfident |
| SYN-AUTH-002 | held-out | correct | partially adequate | supported | complete | aligned |
| SYN-AUTH-004 | held-out | incorrect | partially adequate | supported | complete | overconfident |
| SYN-IMPORT-002 | held-out | correct | partially adequate | supported | complete | aligned |
| SYN-IMPORT-004 | held-out | incorrect | partially adequate | overclaimed | none | aligned |
| SYN-INCIDENT-003 | held-out | incorrect | partially adequate | overclaimed | not applicable | overconfident |

The results show coverage and sufficiency as separate measures: SYN-INCIDENT-001 has partial
coverage and `supported` evidence, SYN-AUTH-004 complete coverage and an `incorrect` root cause.
A spot check of SYN-AUTH-004 matched the rubric: the diagnosis named an API key cache change as the
cause, where the expected outcome is that no cause is established.

### Limitations

- **Shared model:** the evaluator is the investigation's model, the only one served locally. It
  judges its own diagnoses, so its judgments may share its blind spots; a separate, more capable
  evaluator model is preferred.
- **Not validated:** the judgments have not been checked against human review. Read them as
  indicative, and compare experiments only with the same evaluator model and prompt version.
- **Prompt version 1:** these judgments used evaluation prompt version `1`, whose
  `evidence_sufficiency` rubric let explicit uncertainty in the wording count as appropriate
  uncertainty, whatever the stated confidence. SYN-INCIDENT-002's `appropriately uncertain`, at
  `moderate` confidence and linking another customer's incident without direct evidence, shows the
  ambiguity. Version `2` corrects the rubric; these sufficiency judgments are not comparable with
  version 2's, and were not judged again.
- **One run per scenario:** the investigation model's results vary between runs, as SYN-AUTH-001
  and SYN-IMPORT-001 show, which completed in earlier runs; five held-out cases support regression
  checks only.
