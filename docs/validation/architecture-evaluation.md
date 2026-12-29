# Hypothesis-driven architecture evaluation 

Compares three investigation architectures under the same model, data, and limits, to decide
whether investigative state improves diagnosis quality and whether a dedicated formulation step
adds enough value before further stages, a skeptical challenger and validator-driven reopening,
are built on it.


**Status:** complete. Stages 1–3 were corrected after an independent review, from the retained
artifacts only (no further investigations or judging); the raw artifacts are not published (see
[Artifacts](#artifacts)). Smoke results are excluded from the comparison. The
[analysis and recommendation](#stage-3-analysis) follow the Stage 2 record.

## Configurations

| | A: evidence-driven | B: hypothesis-driven | C: B without formulation |
| --- | --- | --- | --- |
| Revision | Pre-redesign | Redesign | Unmerged experimental change to B |
| Workflow version | 3 | 6 | 1006 |
| Phases | decide (one call per decision) → diagnose → validate | discover → formulate → investigate → diagnose → validate | discover → investigate → diagnose → validate |
| Database | dedicated | dedicated | dedicated |

**A is not the historical baseline.** The [pre-redesign baseline](pre-redesign-baseline.md) ran
two revisions (workflow version 1, thinking on, no semantic validation). A runs
the same pre-redesign decision workflow with runtime semantic validation and its
recovery fix (workflow version 3), as in the
[semantic validation evaluation](semantic-validation-evaluation.md), whose experiments ran
an earlier revision lacking only that recovery fix. All three configurations run with thinking off,
so A is the thinking-disabled baseline; the historical thinking-enabled results are context only.

### Configuration C

C bypasses formulation and nothing else. The investigator answers once discovery is over and
starts from empty findings and hypotheses, which it may add itself. Source diff against
B's revision:

- `workflow.py`: `_next_decision` no longer routes to `formulate`; `investigation_open` holds
  once discovery is over, instead of once a hypothesis exists; `_recursion_limit` counts no
  formulation, so every step may run a batch (8 batches: 25 LangGraph decision steps, not 23);
  `WORKFLOW_VERSION = 1006`.
- `decisions.py`, investigator system prompt, the only prompt change:

  ```diff
  -When no call is marked "latest_batch", as in the first answer after the initial findings and
  -hypotheses, "interpretation" must be "".
  +When no call is marked "latest_batch", "interpretation" must be "".
  ```

Discovery, the investigator contract and state operations, evidence interpretation, budgets,
assessment, and validation are unchanged. `max_steps` stays 8, so C has one investigator step
more than B: that is a consequence of removing formulation, not a different budget.

### Prompt hashes (SHA-256, first 16 hex digits)

| Prompt | A | B | C |
| --- | --- | --- | --- |
| Decision (A) | `910de6039eb36695` | | |
| Discovery | | `5aa63df3118a307c` | `5aa63df3118a307c` |
| Formulation | | `48dec056fbf1bcc9` | not used |
| Investigator | | `a9050eec06d09191` | `a2cc4b0f03659188` |
| Diagnosis | `a52b6b3836c0ac04` | `b380d273f0c92db3` | `b380d273f0c92db3` |
| Validation | `31937388c6d98bea` | `31937388c6d98bea` | `31937388c6d98bea` |

Each experiment's metadata records the full hashes, the commit, and whether the tree was dirty.

## Shared settings

- **Dataset:** synthetic v2.1.0, content SHA-256
  `ce3faf4743b61a2144ad47bfeb11759095f0a89b75250d8ee52bf1535597e110` (development); 6 development
  and 5 test (`held_out`) scenarios. Both splits are used for architecture selection, so the test
  split is no longer strictly held out.
- **Model:** `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor`, revision
  `5f5d9fa560e8eeabead101c85f1d639e1b5f8716`, thinking off (`INFERENCE_THINKING=false`, inherited
  by the validator), temperature 0.3, top-p 0.95, no output limit, no seed.
- **Backend:** one vLLM 0.33.0 server (`vllm/vllm-openai-rocm:v0.33.0-rocm100`, Radeon AI PRO
  R9700) for all configurations, `--max-model-len=16384 --gpu-memory-utilization=0.85
  --reasoning-parser=gemma4`, KV cache 80,341 tokens, prefix caching on. It runs as its own
  Compose project, so stopping a configuration's stack does not stop it.
- **Limits:** defaults: 8 steps, 5 tool calls, 600 s duration, 6,000 context tokens, 600 s
  assessment, 2 consecutive rejected decisions; inference timeout 120 s. Validator defaults:
  300 s timeout, 8,192 output and 8,000 input tokens.
- **Execution:** `evaluate_investigations.py run --concurrency 6` with 12 workers, each
  configuration with its own revision's runner and stack (`scripts/run_local.sh`,
  `GPU_BACKEND=none`, monitoring off). Only one configuration's processes run at a time; each
  run checks that every application process belongs to its revision.
- **Judging:** after Stage 2, every experiment is scored and judged once from B's revision
  (`evaluate --experiment ID`), so all three use one scorer and one judging window:
  `gpt-6-luna`, evaluation prompt version 2.

## Differences that cannot be controlled

Between A and B/C, inherent to the redesign:

- **Budgets mean different things.** A selects one call per decision and stops after 2
  consecutive calls without new evidence. B and C select batches of up to 3 calls, count logical
  calls with retries, decline repeated calls, and limit findings and hypotheses; they have no stop
  for calls without new evidence. The configured limits are the same.
- **Context and assessment inputs.** The 6,000-token limit holds different content. A's
  diagnosis sees the evidence; B's and C's also see the findings and hypotheses. Their
  decision and diagnosis prompts differ.
- **Validator inputs.** The validator's code and prompt are identical in all three; the
  diagnoses it reviews are formed differently.
- **Stop categories.** Only A can stop for calls without new evidence; only B and C stop when
  the investigator concludes.
- **Tool call scoring.** A records no tool call history: its `logical_tool_calls` evaluation is
  `unavailable`, and its redundancy is scored from the recorded calls instead.
- **Runner and launcher.** Each configuration runs its own revision's runner and launcher;
  scoring and judging are centralized.

Between B and C: C has one more investigator step available, and its investigator prompt
differs by the sentence above.

For all three: vLLM's prefix cache state, unseeded sampling, and each experiment's seeding time
are not controlled; the test split runs at most 5 cases at once; `gpt-6-luna` is not a dated
snapshot. Runs rotate the configuration order in each round to spread drift across
configurations.

## Stage 1 verification

**C's tests.** With PostgreSQL, B's revision passes all 4,143 tests. C passes 4,050 and fails 111
(62 unit, 49 integration). Each failure was reviewed: every one fails on an expectation that
formulation runs, such as a step sequence containing `formulate`, a step or rejection count
that includes formulation's step, the `hypotheses_formulated` status, records written by a
scripted formulation answer, a crash injected at a call that C reaches at another point, the
workflow version 6, or a state that only formulation could answer. No failure points to
another regression, and no existing test was changed. Where a failing test's other assertions
were not reached, C-specific tests cover them:

- 15 unit tests: routing never reaches formulation after any discovery outcome; the
  investigator interprets the discovery batch from an empty state, or starts without records
  after a skip; every step may run a batch within the recursion bound (the existing exactness
  test still passes on C); the reworded prompt; the version; recognized secrets reach no
  inference request of any phase.
- 3 PostgreSQL tests: recovery after a crash between steps repeats no completed step, and
  recovery during validation validates the checkpointed candidate without diagnosing again.

The authorization-denial, credential-rejection, and lease-loss tests that fail on C assert the
phase sequence last; their settlement and isolation assertions ran and passed.

**Smoke runs.** One development run per configuration, on 2026-12-16, excluded from the
comparison:

| | A | B | C |
| --- | --- | --- | --- |
| Phoenix experiment | `RXhwZXJpbWVudDoyNw==` | `RXhwZXJpbWVudDoyOA==` | `RXhwZXJpbWVudDoyOQ==` |
| Working tree | Clean | Clean | B with C's changes, dirty |
| Completed, accepted | 6 of 6 | 2 of 6 | 3 of 6 |
| Failed (`rejected_decisions`) | 0 | 4 | 3 |
| Task phase (`execution_seconds`) | 34.4 s | 36.4 s | 42.4 s |
| LLM calls / prompt / completion tokens | 33 / 61,474 / 4,068 | 25 / 64,599 / 4,773 | 23 / 62,465 / 6,540 |

Every trace is complete, every job took one attempt, and every response came from the requested
model. Thinking was off: A's decisions averaged about 43 completion tokens. In C's traces, no
`formulate` step ran, and each first investigator request showed no findings or hypotheses and
asked for the discovery batch's interpretation. B's `evaluate --evaluations deterministic`
scored all three experiments without problems.

The rejections are model errors under the stricter contracts, not setup faults: invalid JSON
(the model ended a `purpose` string with `", "}]}}`), new records named with `F`/`H` handles
instead of `N`, a finding in two relation lists of one hypothesis, unexpected fields, and a
repeated call. A smoke run is one sample and indicates nothing about rates.

**Judge usage.** The judge's requests are not traced with token counts, so the smoke
experiments were judged a second time through a wrapper outside the repository that logs each
request's reported usage; the second judging replaced the first.
33 requests: 38,115 prompt and 6,990 completion tokens, median 3.3 s, every one finished with
`stop`.

## Stage 2 execution

Three rounds on 2026-12-16 from 16:23 to 16:39 UTC, the configuration order rotating per round
(A B C, B C A, C A B); each configuration ran the development and then the test split in its own
stack. All 18 experiments are complete: 99 investigations, every one finished and kept, every job
in one attempt, every trace and token measurement complete, every primary response from the
requested model. No run was repeated or replaced. Afterwards, every experiment was scored and
judged once from B's revision (198 judge requests, 221,498 prompt and 45,959 completion tokens; about
US$0.05 at US$0.10 and US$0.50 per million input and output tokens).

| Round | A development / test | B development / test | C development / test |
| --- | --- | --- | --- |
| 1 | `RXhwZXJpbWVudDozMA==` / `RXhwZXJpbWVudDozMQ==` | `RXhwZXJpbWVudDozMg==` / `RXhwZXJpbWVudDozMw==` | `RXhwZXJpbWVudDozNA==` / `RXhwZXJpbWVudDozNQ==` |
| 2 | `RXhwZXJpbWVudDo0MA==` / `RXhwZXJpbWVudDo0MQ==` | `RXhwZXJpbWVudDozNg==` / `RXhwZXJpbWVudDozNw==` | `RXhwZXJpbWVudDozOA==` / `RXhwZXJpbWVudDozOQ==` |
| 3 | `RXhwZXJpbWVudDo0NA==` / `RXhwZXJpbWVudDo0NQ==` | `RXhwZXJpbWVudDo0Ng==` / `RXhwZXJpbWVudDo0Nw==` | `RXhwZXJpbWVudDo0Mg==` / `RXhwZXJpbWVudDo0Mw==` |

### Outcomes across all attempted investigations

| | A | B | C |
| --- | --- | --- | --- |
| Attempted | 33 | 33 | 33 |
| Completed, diagnosis accepted | 26 (development 17/18, test 9/15) | 20 (14/18, 6/15) | 20 (15/18, 5/15) |
| Failed with `rejected_decisions` | 7 | 13 | 13 |
| Correct root cause | 6 | 10 | 5 |
| Correct or partially correct | 20 | 15 | 14 |
| Correct and evidence `supported` | 6 | 6 | 4 |

No investigation failed for any other reason: none timed out, failed inference, or failed
validation, and the validator accepted every diagnosis it reviewed.

### Diagnosis quality among completed investigations

| | A (26) | B (20) | C (20) |
| --- | --- | --- | --- |
| Root cause correct / partial / incorrect | 6 / 14 / 6 | 10 / 5 / 5 | 5 / 9 / 6 |
| Evidence supported / overclaimed | 19 / 7 | 13 / 7 | 12 / 8 |
| Limitations adequate / partial / inadequate | 1 / 15 / 10 | 0 / 14 / 6 | 0 / 11 / 9 |
| Stated confidence high / moderate | 22 / 4 | 19 / 1 | 18 / 2 |
| Confidence alignment | 26 overconfident | 20 overconfident | 20 overconfident |
| Escalation aligned / missed | 16 / 10 | 14 / 6 | 15 / 5 |

Every completed diagnosis's citations are valid, it is isolated to its customer, and it made no
redundant tool call. Customer isolation is `unavailable` for 3 B and 1 C failed investigations
that collected no evidence.

### Rejected decisions by architecture and phase

| | Rejected decisions | In investigations | Failed | Completed after a rejection |
| --- | --- | --- | --- | --- |
| A | 14, all `decide` | 7 | 7 | 0 |
| B | 37: 7 `discover`, 1 `formulate`, 29 `investigate` | 22 | 13 | 9 |
| C | 46: 4 `discover`, 42 `investigate` | 32 | 13 | 19 |

The counts match the runners' own counts. By reason:

- **A `decide`:** 14 answers not in the required form; the model named the tool as the
  `action` instead of `call_tool`.
- **`discover` (B 7, C 4):** an unexpected field in the answer.
- **B `formulate`:** 1 hypothesis relation naming a finding by an invalid reference.
- **B `investigate`:** 14 invalid JSON, 8 a finding in more than one relation list of one
  hypothesis, 3 unexpected fields, 2 new hypotheses given the reference `H2` instead of an `N`
  reference, 2 repeated calls.
- **C `investigate`:** 25 new hypotheses given the reference `H1` instead of an `N` reference
  (every one; the findings in those answers had correct `N` references), 14 invalid JSON,
  3 unexpected fields.

The final rejection of each failed investigation was: A, 7 wrong answer form; B, 6 invalid JSON,
3 discovery form, 2 repeated calls, 1 relation conflict, 1 unexpected field; C, 8 invalid JSON,
3 unexpected field, 1 discovery form, 1 invalid reference. Most of the invalid JSON (23 of 28
answers, section 3) is the stray `", "}]}}` after the last `purpose` seen in the smoke runs.

### Per scenario

Completed of 3, and root cause per repetition in round order (C correct, P partially correct, I
incorrect, - failed):

| Scenario | Split | A | B | C |
| --- | --- | --- | --- | --- |
| SYN-AUTH-001 | development | 3 PPP | 2 P-P | 3 PPP |
| SYN-AUTH-003 | development | 3 III | 3 III | 1 -I- |
| SYN-IMPORT-001 | development | 3 CCC | 3 CCC | 3 CCC |
| SYN-IMPORT-003 | development | 2 I-I | 2 -II | 3 III |
| SYN-INCIDENT-001 | development | 3 PPP | 3 CCP | 3 PPP |
| SYN-INCIDENT-002 | development | 3 IPP | 1 --C | 2 I-I |
| SYN-AUTH-002 | test | 3 PPP | 3 CPP | 3 PPP |
| SYN-AUTH-004 | test | 0 | 0 | 0 |
| SYN-IMPORT-002 | test | 3 CCC | 3 CCC | 2 CC- |
| SYN-IMPORT-004 | test | 0 | 0 | 0 |
| SYN-INCIDENT-003 | test | 3 PPP | 0 | 0 |

### Operational measurements

Medians per investigation over all attempts (completed only in parentheses); totals over all 33.

| | A | B | C |
| --- | --- | --- | --- |
| Execution seconds | 17.4 (20.1) | 27.1 (34.4) | 33.2 (37.3) |
| LLM calls, total | 174 | 157 | 138 |
| Decision / assessment / validation calls | 122 / 26 / 26 | 117 / 20 / 20 | 98 / 20 / 20 |
| Prompt / completion tokens, total | 318,569 / 18,877 | 412,707 / 32,516 | 364,633 / 40,397 |
| Tool calls, median | 2 | 3 | 3 |
| Task phase per experiment, development / test | 26.4 / 24.5 s | 42.5–46.5 / 32.4–38.4 s | 46.5–50.5 / 38.3–38.4 s |

The termination evaluation labels a `rejected_decisions` failure `validation`; it means rejected
model decisions, not semantic validation.

### Deviations

- The smoke experiments were judged twice, the second time to measure judge usage.
- The Stage 2 driver truncated the trailing `==` of experiment IDs in its run list; the list was
  corrected from the runner logs.
- Stopping each stack also stopped PostgreSQL and Phoenix, which the next stack started again.

## Stage 3 analysis

Based on all 99 Stage 2 investigations, exported with their records, judgments, and traces,
including every model request and answer. Observations are stated as measured; explanations
marked **hypothesis** were not tested. With 33 investigations per architecture, one
investigation is 3 percentage points; differences of a few cases are within run-to-run
variation, and nothing here is statistically conclusive.

### Results in percentages

Across all 33 attempted investigations per architecture:

| | A | B | C |
| --- | --- | --- | --- |
| Completed with an accepted diagnosis | 78.8% | 60.6% | 60.6% |
| Correct root cause, as judged | 18.2% | 30.3% | 15.2% |
| Correct root cause, corrected (see below) | 27.3% | 33.3% | 24.2% |
| Correct or partially correct | 60.6% | 45.5% | 42.4% |
| Evidence `supported` | 57.6% | 39.4% | 36.4% |
| Correct and evidence `supported`, as judged | 18.2% | 18.2% | 12.1% |
| Correct and `supported`, incident sensitivity (see below) | 27.3% | 27.3% | 21.2% |
| Rejected decisions per investigation | 0.42 | 1.12 | 1.39 |

Among completed investigations only (A 26, B 20, C 20):

| | A | B | C |
| --- | --- | --- | --- |
| Correct root cause, as judged / corrected | 23.1% / 34.6% | 50.0% / 55.0% | 25.0% / 40.0% |
| Correct or partially correct | 76.9% | 75.0% | 70.0% |
| Evidence `supported` / `overclaimed` | 73.1% / 26.9% | 65.0% / 35.0% | 60.0% / 40.0% |
| Stated confidence `high` | 84.6% | 95.0% | 90.0% |
| Confidence above the reference label (`overconfident`) | 100% | 100% | 100% |
| Limitations `adequate` | 3.8% | 0% | 0% |
| Escalation aligned | 61.5% | 70.0% | 75.0% |

The completed sets differ: A completed SYN-INCIDENT-003 three times (partially correct each
time), and B and C never did. On the 16 scenario-round cells that all three completed:

| Same 16 cells | A | B | C |
| --- | --- | --- | --- |
| Correct root cause, as judged / corrected | 5 / 8 | 9 / 10 | 5 / 8 |
| Evidence `overclaimed` | 4 | 7 | 5 |
| Correct and `supported`, as judged | 5 | 5 | 4 |

Even on the common cells, B's higher correct count gives no more correct and supported
diagnoses than A. The common cells are a subset selected by completion, which the
architecture itself affects, so they are a descriptive control, not a matched sample.

### Reconciliation and manual corrections

- All 18 experiments' metadata match the run list: revision,
  clean tree, workflow version, split, thinking off, 120-second timeout, concurrency 6, 12
  workers, and 6 or 5 runs each. Every exported trace has exactly the runner's LLM call count.
- The 97 rejected decisions extracted from the step spans equal the runners' counts (14, 37,
  46). Their classification was checked against the rejected answers themselves.
- The 198 judge requests are exactly 3 for each of the 66 accepted diagnoses.
- An independent review reconciled the records, evaluations, and model answers against Phoenix
  and recomputed the deterministic scores, without discrepancies.

Only one manual correction is applied, and only as a sensitivity figure; every table also gives
the judged result.

- **Correction, SYN-INCIDENT-001 root cause.** All nine diagnoses name INC-9201, the active
  analytics-cluster incident, as the cause; most add that the customer's inclusion is
  unconfirmed. The judge rated B rounds 1 and 2 correct and the other seven partially correct,
  for reasons that also apply to the two it rated correct, or for the storage failover, which
  the incident record states. This is the known judging problem: the judge is not told that
  `get_service_incidents` returns only incidents affecting the customer. The corrected figures
  rate all nine correct.
- **SYN-INCIDENT-001 evidence sufficiency: labels kept, sensitivity reported.** All nine
  `overclaimed` judgments rest mainly on the same premise, that the customer's inclusion in the
  incident is not established, which the tool's customer scoping undermines. There is a
  separate, defensible concern that the judge did not state as its reason: each diagnosis claims
  high confidence for every reported symptom, where the reference expects moderate confidence
  because the incident does not prove that each request failed because of it. The judged labels
  are kept. Treating all nine as also `supported` raises correct and supported outcomes from 6,
  6, 4 to 9, 9, 7 (A, B, C); the comparison is unchanged.
- **Inconsistent, not corrected, SYN-IMPORT-001.** The line between describing the column
  mismatch and asserting an unobserved change history is applied unevenly. "The required column
  `order_date` is missing and has been replaced by `orderDate`" is judged `supported` in A's three
  diagnoses and in B round 2 and C round 2; B rounds 1 and 3 ("was renamed", "has been renamed")
  and C round 1 ("has undergone a schema change") are judged `overclaimed`. The stronger wording
  is a real difference, but the boundary is not sharp.
- **Inconsistent, not corrected, SYN-AUTH-002.** B round 1 (correct) and C round 2 (partially
  correct) give essentially the same root cause, the export requests using the dashboard-reader
  key without `exports:write`. B states that the automation's configuration was not inspected;
  C states no limitation. That justifies a difference in uncertainty disclosure; whether it
  justifies a different root-cause label is unclear.
- **Not corrected, SYN-AUTH-003.** All seven completed diagnoses were rated incorrect against a
  reference of "no single cause established"; six of them were judged evidence `supported`
  (B round 2 `overclaimed`), because the failure categories show missing or unknown
  credentials. These judge different things and both are defensible.
- Manual review covered every diagnosis of SYN-IMPORT-001, SYN-INCIDENT-001, SYN-AUTH-002, and
  SYN-INCIDENT-002, and samples of SYN-AUTH-003, SYN-IMPORT-002, and SYN-IMPORT-003. Apart from
  the cases above, no judgment was found clearly wrong; differences of a single label between
  similar diagnoses should be read as judging noise. Correcting the inconsistencies selectively
  would add a bias of its own, so they are documented instead.

### 1. B's correct root causes without more grounded outcomes

B has four more correct root causes than A (10 against 6) but the same six correct and
supported. Of the four:

- **Two are judging variance:** SYN-INCIDENT-001 rounds 1 and 2 (see the correction above).
- **Two are single runs judged at a fine line:** SYN-AUTH-002 round 1 acknowledges that the
  automation's configuration was not inspected, and an almost identical C diagnosis without
  that limitation was judged partially correct (see the reconciliation above); SYN-INCIDENT-002
  round 3 says that no incident is evidenced, where A's runs said that none exists. Each
  happened once in three runs.

B's four correct but overclaimed diagnoses are the two SYN-INCIDENT-001 ones and SYN-IMPORT-001
rounds 1 and 3. Those SYN-IMPORT-001 diagnoses say that the column "was renamed" or "has been
renamed"; the evidence shows the mismatch, not which side changed. A's three diagnoses say it
"has been replaced", wording that was also judged supported in B round 2, so the scoring
boundary is uneven (see above) and the difference is smaller than the labels suggest. In B,
the change was the formulated hypothesis from the start, with no competing explanation such as
a changed import mapping, and the investigator marked it `supported` once the mismatch was
observed; C's investigator created the same hypothesis, and C round 1 was also judged
overclaimed. **Hypothesis, not established:** state-grounded assessment carries a hypothesis's
unverified causal history into the diagnosis. These results cannot show that it caused the
scoring difference.

### 2. B and C on matched scenarios

Of the 33 scenario-round pairs, 17 completed in both, 3 only in B, 3 only in C, and 10 in
neither. Where both completed, root causes were the same in 13 and better in B in 4, two of
them the SYN-INCIDENT-001 variance. C twice concluded that SYN-INCIDENT-002 is "likely isolated
to the customer's environment", an unsupported causal claim; B and A did not.

- **Structured output:** formulation measurably helps. The first investigator answer, among
  investigations that reached the investigator (B 30, C 32, the rest failed in discovery):

  | First investigator answer | B (30) | C (32) |
  | --- | --- | --- |
  | Selected another batch (all rejected) | 12 | 11 |
  | Concluded | 18 | 21 |
  | Accepted | 11 (36.7%) | 2 (6.3%) |
  | Accepted among those concluding | 11 of 18 (61.1%) | 2 of 21 (9.5%) |

  The attempt to select more diagnostics was about as frequent in both; producing a valid
  conclusion was not. Of C's 30 rejected first answers, 24 were one specific error: the answer
  created findings with correct temporary `N` references, then created its hypothesis with the
  reference `H1`, which names an existing record. All 25 of C's reference rejections were this
  error. The next answer was accepted in 18 of those 24, so completion was equal (20 each), at
  the cost of more rejected decisions (46 against 37) and more completion tokens (40,397 against
  32,516). This is a narrow contract error, which may be cheaper to address than a change of
  architecture or settings.
- **Investigative state:** C created it without formulation. Its investigator added 46
  findings and 19 hypotheses (18 `open`, 1 `supported`); 19 of C's 20 completed investigations
  had a hypothesis, and 13 of the 14 C investigations without one failed before any accepted
  investigator answer. B's formulation added 89 findings and 38 hypotheses (3 already
  `rejected`); all 20 completed B investigations had hypotheses, and B's investigator added no
  records but updated hypothesis status 10 times (7 `supported`, 1 `rejected`, 2 `open`). So a
  dedicated formulation step is not needed for basic hypothesis creation under these conditions:
  B establishes the state more reliably before the investigator, and C establishes it itself,
  usually after a correction.
- **Reasoning:** no clear difference. C never kept two hypotheses or updated one; B kept two or
  more in 3 of its 20 completed investigations. Contradicting findings were related to a
  hypothesis in 2 B and 2 C investigations. Neither demonstrated hypothesis testing over more
  than one batch.
- **What this comparison measures:** C's investigator must interpret the discovery results,
  create findings and hypotheses, and decide, in one answer; B's can conclude without creating
  records. The comparison therefore measures the practical benefit of splitting these
  responsibilities, including the smaller answer each step must produce. It cannot separate the
  reasoning value of formulation from that mechanical benefit.

### 3. Invalid JSON and the output contract

All 28 invalid answers (14 in B, 14 in C) are investigator answers selecting a batch. In 23,
the answer ends `…", "}]}}`: after the last call's `purpose` string, the model starts another
key and then closes the structure; in the other 5, the model wrote `next` (or `next_step`) as
a string. Discovery answers, which have
the same call objects one level higher, were rejected 11 times, each for an unexpected
top-level `purpose` beside `action` and `calls`; investigator answers twice copied tool history
fields (`attempts`, `retry_allowed`) into a call. A's flat answer format produced no invalid
JSON; its 14 rejections named the tool as the `action`.

**No investigator answer selecting a batch was accepted in B or C**: 21 in B and 22 in C, all
rejected (28 invalid JSON, 6 unexpected fields, 7 invalid references, 2 repeated calls). Every
completed B and C investigation therefore diagnosed only the evidence of its single discovery
batch, after an investigator answer that concluded; the iterative investigation was never
exercised. After an invalid answer, the feedback says only "the response is not a valid JSON
object. Answer again." The next answer was accepted in 3 of 8 B cases and none of 6 C cases (5
were invalid again); in the other 14, the investigation had already ended.

The failures are concentrated where the answer is most nested (operations plus a next step
holding a list of call objects), the model's added keys follow one pattern, and the same model
produced A's flat format without invalid JSON. **Hypothesis:** the contract's complexity
contributes. It is plausible but not established: the experiments did not vary nesting,
operation complexity, thinking, or decoding constraints independently.

Syntactic and semantic contract errors should be kept apart. Of the 43 rejected batch
selections, 34 were syntactic or schema errors (28 invalid JSON, 6 unexpected fields), which
schema-constrained decoding could prevent; 9 were semantic (7 invalid references, 2 repeated
calls), which it would not, any more than B's 8 relation conflicts or unsupported diagnostic
choices. **Hypothesis:** with thinking enabled or constrained decoding, the
investigator's batch selections would be accepted more often; this evaluation tested neither,
and valid JSON alone would not make an investigation succeed.

### 4. Shared failures and SYN-INCIDENT-003

- **SYN-AUTH-004 and SYN-IMPORT-004** failed in all 18 attempts. Both ask whether the customer's
  explanation holds; the expected answers are "not established" and "intermittent failures with
  a recovery, not an ongoing outage". Each failure ended on two rejected answers:

  | Rejected answers | A (12) | B (12) | C (12) |
  | --- | --- | --- | --- |
  | Requested another diagnostic | 12, the tool named as the `action` | 12 | 11 |
  | Attempted to conclude | 0 | 0 | 1 |
  | Rejected for invalid JSON | | 9 | 11 |
  | Rejected for a hypothesis reference | | 2 | 1 |
  | Rejected for an unexpected field | | 1 | |

  The traces show a strong association between these scenarios, requests for further
  diagnostics once the relevant evidence had returned (often an unrelated tool), and contract
  failures, but no single mechanism. At least three are distinguishable: the model seeks more
  diagnostics despite having the relevant evidence (35 of 36 answers); it attempts to conclude
  but violates the state-operation contract (C round 3, SYN-IMPORT-004: the second answer
  concluded and was rejected for creating its hypothesis as `H1`); and the proposed conclusion
  is itself insufficiently grounded (that same answer attributed the failures to the customer's
  remote export server and did not address the recovery the diagnostics show). B rounds 1 and 2
  of SYN-IMPORT-004 were first rejected for a hypothesis reference, and B round 3 of
  SYN-AUTH-004 secondly for an unexpected field, not for invalid JSON. Not concluding on
  negative or contradicting evidence is a likely shared weakness, but it does not explain every
  outcome by itself.
- **SYN-INCIDENT-003:** A completed all three. B failed all three, and C one, in discovery
  itself: two consecutive answers with an unexpected top-level `purpose`. C's other two
  completed discovery and failed in the investigator. B and C share discovery, so this difference
  is the answer format, not formulation.

### 5. Confidence, grounding, and the runtime validator

All 66 completed diagnoses state a confidence above the reference's expected label; 59 claim
`high` where `moderate` or `low` is expected. This is an ordinal comparison with curated
labels: it shows a systematic upward bias relative to the references, not a statistical
calibration measurement, and the evidence judge sometimes considered high confidence justified
where the reference expects moderate. Manual review agrees with the judged overclaims of
SYN-AUTH-003 and SYN-IMPORT-003, where observed error categories become definite causes; for
SYN-IMPORT-001 and SYN-INCIDENT-001, see the reconciliation above.

Uncertainty disclosure is weak in all three, but not identical: limitations were judged
adequate once (A), and inadequate in 38% of A's, 30% of B's, and 45% of C's completed
diagnoses. The sample is too small to rank them.

The validator accepted all 66 candidates, including the 22 judged overclaimed; no rejection,
revision, or further-investigation path was exercised. Every verdict was `accept` with empty
feedback and no evidence references, 19 completion tokens as plain JSON (29) or 24 in a
Markdown fence (37). Empty feedback is what the validator contract expects with `accept`, so it
does not by itself show that no reasoning took place. With the agreed settings the validator
inherits thinking off from the primary model. In the [semantic validation
evaluation](semantic-validation-evaluation.md), the same validator with thinking on rejected
every planted error; that motivates testing it with thinking on, but it used different inputs,
so it does not isolate thinking as the cause of the difference.

### 6. Hypothesis-driven reasoning

No benefit is observed in diagnostic selection, hypothesis refinement, or handling of
contradictory evidence.

**Mechanism coverage.** Discovery selected an initial batch in 30 B and 32 C investigations,
formulation ran in B and was bypassed in C, and every investigator in C started from empty
state. Every B and C investigation that passed discovery executed exactly one batch: all 43
investigator attempts to select another were rejected, so no investigator interpreted evidence
from a batch it had selected itself. State-aware assessment ran 20 times in each; the validator
only ever accepted, and no semantic revision occurred.

**Reassessment versus refinement.** B's 10 hypothesis updates re-evaluated evidence that was
already available to formulation: the investigator added no findings, and no new evidence
arrived between formulation and the updates. So reassessment of existing evidence was
exercised, in B only; refinement in response to newly acquired diagnostic evidence was not
exercised in any configuration. Competing hypotheses were rarely kept, contrary to the
investigator's instructions.

**Diagnostic selection and relevance.** Executed tool calls over all 33 attempts, compared with
each scenario's `useful_tools` reference (guidance, not an exhaustive prescription):

| | A | B | C |
| --- | --- | --- | --- |
| Executed calls | 82 | 90 | 96 |
| Customer / incidents / authentication / import diagnostics | 33 / 23 / 12 / 14 | 30 / 36 / 12 / 12 | 32 / 40 / 12 / 12 |
| Investigations that executed at least one tool | 33 | 30 | 32 |
| Of those, querying incidents where they are not a useful tool | 0 | 9 | 9 |
| Of those, not querying incidents where they are a useful tool | 9 | 0 | 0 |

B's and C's discovery selected broadly up front (account, the scenario's diagnostic tool, and
incidents); A selected one call at a time and more narrowly. Two concrete cases matter more than
the counts:

- **Missed opportunity, SYN-INCIDENT-001:** all nine investigations observed 4 of the 5
  supporting records and missed the same one, the most recent successful shipment import. The
  reference uses it to separate historical import success from success during the incident.
  Every configuration could have called the import diagnostics and none did; B and C spent
  their three discovery calls on the account and two differently filtered incident searches.
  This is the kind of selection a hypothesis-driven design should improve, and it did not.
- **Overlapping calls, SYN-INCIDENT-002:** all six B and C runs requested both the dashboard
  incidents with status `investigating` and the dashboard incidents without a status filter;
  all three A runs requested the dashboard incidents and then all incidents. In each case the
  second search subsumed the first for the observed results. None counts as redundant under
  the deterministic definition, because the arguments differ, but it is diagnostic inefficiency.

**Contradictory evidence:** related to a hypothesis in 2 B and 2 C investigations. The
scenarios that turn on it (SYN-AUTH-004, SYN-IMPORT-004) failed in every architecture.

**Resource use per completed investigation**, counting what the failed investigations spent:

| Per completed investigation | A (26) | B (20) | C (20) |
| --- | --- | --- | --- |
| Total tokens | 12,979 | 22,261 | 20,252 |
| Completion tokens | 726 | 1,626 | 2,020 |
| LLM requests | 6.7 | 7.85 | 6.9 |
| Executed tool calls | 3.2 | 4.5 | 4.8 |

A uses materially fewer tokens per delivered diagnosis. C's lower request count is offset by
longer answers, corrections, and fewer completions.

### State-aware assessment and rejected hypotheses

The assessment sometimes copied a rejected investigative hypothesis into the published
diagnosis's hypothesis list, without its status, evidence, or any explanation of why it was
dismissed:

- **B round 1, SYN-AUTH-003:** "The intermittent 401 errors are caused by an expired API key"
  was created `rejected` in formulation, because the keys have no expiry and the failures are
  `unknown_key` and `missing_credentials`. The diagnosis lists it verbatim as a hypothesis, with
  no evidence references.
- **B round 3, SYN-AUTH-002:** the investigator rejected "The credentials have been revoked"
  because the export key is active. The diagnosis lists it verbatim as a hypothesis, while its
  own verified facts say the export key is active and not revoked.

The validator accepted both. Among completed B assessments, 4 rejected hypotheses in 3
investigations were shown to the assessment; 2 were copied this way. C's assessments saw no
rejected hypothesis. Copying is common and not wrong in itself: 12 of the 24 investigative
hypotheses shown to B's assessments and 15 of 19 in C appear verbatim in the diagnosis. This
does not show that the model treated the rejected explanations as causes, but a reader sees
them as live alternatives, which may prompt unnecessary troubleshooting. The scoring dimensions
do not capture it: root-cause correctness and evidence sufficiency judge mainly the root cause,
and these statements are in the hypothesis list. Together with the causal history in section 1,
this is a second way in which state-aware assessment can degrade a diagnosis. The diagnosis
contract has no status for a hypothesis, so assessment and validator work would need to handle
rejected explanations explicitly.

### 7. Output reliability, reasoning, and architecture

- **Model output reliability** decides completion, as observed. Every failure in every
  architecture ended on a pair of rejected answers; none was a timeout, inference failure, or
  validation failure. The hypothesis-driven contracts were rejected more often (1.12 and 1.39 per
  investigation against 0.42), and those rejections account for B's and C's lower completion.
  Formulation reduces, but does not remove, the investigator's contract errors. Why the answers
  were rejected is partly a hypothesis: contract complexity is a plausible contributor (section
  3), and some rejected answers also reflect reasoning, such as requesting diagnostics instead
  of concluding (section 4).
- **Investigative reasoning** weaknesses are shared: confidence above the reference in every
  diagnosis, definite causes where the reference leaves the cause undetermined, requests for
  more diagnostics instead of concluding on negative evidence, missed diagnostics
  (SYN-INCIDENT-001), and unverified causal history. None is clearly reduced by investigative
  state.
- **Architecture:** as run, B and C reduce to discovery, formulation in B or state creation by
  the investigator in C, and an immediate conclusion. State was created and consumed in both,
  and its consumption sometimes degraded the diagnosis (rejected hypotheses, causal history).
  The potential benefit, iterative hypothesis testing on new evidence, is untested, because the
  model never produced an accepted follow-up batch.
- **Package comparison:** A differs from B and C in sequential versus batched calls, selection
  prompts, answer schemas, state, duplicate-call handling, context construction, and assessment
  instructions. A's advantage cannot be attributed to the absence of investigative state
  specifically.
- **Shared confounds:** the thinking-disabled validator accepted everything, and the judge has a
  documented blind spot for customer-scoped incident results and some inconsistent boundaries.

### Recommendation

Under the agreed priorities:

1. **Root-cause correctness and grounding:** correct and supported outcomes are equal for A and
   B (6 of 33; 9 each in the incident sensitivity) and lower for C (4; 7). B's higher correct
   count is largely judging variance and single runs judged at a fine line, and on the common
   cells B has the same correct and supported count as A (5 against 5 of 16) and more overclaims
   (7 against 4).
2. **Confidence and uncertainty:** all three state confidence above the reference in every
   diagnosis and disclose uncertainty weakly; the small differences in limitations quality
   cannot rank them.
3. **Completion reliability:** A completes 78.8% of investigations, B and C 60.6%, a difference
   of 6 investigations each, all ending on rejected answers.
4. **Diagnostic efficiency:** no hypothesis-driven benefit observed; B and C query more tools
   up front, miss the same diagnostic as A, and never iterate.
5. **Cost and latency:** A is lowest (median 17 s against 27 s and 33 s per investigation;
   about 13,000 tokens per completed investigation against 22,000 and 20,000).

**Recommendation: with Gemma 4 26B-A4B and thinking disabled, do not adopt the hypothesis-driven
workflow on the strength of this evaluation; the evaluated evidence-driven workflow (A) is
preferable under these model and inference settings.** This is a comparison of complete
workflow packages, not a general result for evidence-driven investigation, and it does not show
that investigative state cannot help: state was created and consumed, did not measurably improve
grounded outcomes, and sometimes degraded the diagnosis, but its distinguishing mechanism,
refinement on newly acquired evidence, was never exercised.

Between B and C: without formulation, all 20 completed C investigations created investigative
state (findings), and 19 of the 20 created a hypothesis, so formulation is not required for basic
hypothesis creation. But C's first
investigator answers were valid far less often (2 of 32 against 11 of 30), it produced more
rejected decisions and completion tokens, and it did not improve outcomes. Removing formulation
is therefore not established; keep the B/C decision open until the investigator can be
exercised.

**Implications for the planned stages:** a skeptical challenger would add objections and
diagnostic batches that return to the investigator, which depends on the investigator
reliably selecting batches; it never did here. Validator-driven reopening would route the validator's `revise_assessment`
and `investigate_further` verdicts; with thinking off, the validator returned only `accept`, so
the reopening would not have triggered. Building them on the current configuration would add
contracts of the kind that failed here, without exercising the mechanisms they depend on. A
sensible order, as future decisions rather than requirements of this evaluation: make the
investigator contract reliable, especially temporary hypothesis references and batch
serialization; verify that accepted follow-up batches and evidence-driven hypothesis revisions
occur; evaluate validator discrimination separately on the existing fixed regression cases;
then reconsider formulation and the downstream architecture.

### Possible next experiments and improvements

These are proposals, not results; each needs its own decision.

- **Per-role thinking:** rerun B, and A as the control, with thinking enabled for the
  investigator and the validator only (hypothesis: accepted batches and a discriminating
  validator, at higher latency). The validator part can be checked cheaply first by replaying
  the validator regression cases with thinking off and on.
- **Schema-constrained decoding** of decision answers, since tested in the
  [constrained generation experiment](constrained-investigator-evaluation.md), which could remove invalid JSON
  and unexpected keys without changing the contract, but not invalid references, repeated calls,
  relation conflicts, or poor diagnostic choices; its success should be measured by accepted
  follow-up batches and outcomes, not valid JSON alone.
- **Temporary hypothesis references:** C's dominant error was naming a new hypothesis `H1`;
  clearer contract wording or located feedback for this one case may be a cheap fix.
- **Hypothesis status in the diagnosis:** keep rejected explanations out of the published
  hypothesis list, or label them as rejected, and have the validator check for it.
- **A flatter investigator contract:** selecting the next batch in a separate answer from state
  updates, or with call objects in the shape the model already produces reliably.
- **Located correction feedback:** stating where an answer is malformed, rather than only that
  it is.
- **Competing hypotheses:** require at least one alternative explanation at formulation, and
  keep causal history out of a hypothesis unless evidence shows it.
- **Judge:** tell the judge that incident results are customer-scoped, and judge each experiment
  more than once to measure judging variance.
- **Scenarios** that require more than one diagnostic batch, so that iteration matters.

### Limitations

- **Small sample:** 11 synthetic scenarios, 3 runs each, one model, thinking off. Both splits
  informed this selection, so neither is held out. The results describe these scenarios and
  settings.
- **One judge run:** `gpt-6-luna` judged each diagnosis once, is not a dated snapshot, and is
  not ground truth; its variance was not measured. One root-cause correction and one
  evidence-sufficiency sensitivity are reported beside the judged results; the SYN-IMPORT-001 and
  SYN-AUTH-002 inconsistencies are documented, not corrected.
- **Manual review** covered the cases named above, not every judgment.
- **Scoring coverage:** the scoring dimensions judge mainly the root cause; problems in the
  hypothesis list, such as the rejected hypotheses above, are not scored.
- **Confidence** is compared ordinally with curated labels, not statistically calibrated.
- **Validator confound:** with thinking off, the validator accepted every candidate, so these
  results do not show how the architectures behave with discriminating runtime validation.
- **Untested mechanism:** refinement of hypotheses on newly acquired evidence and the iterative
  investigator were not exercised, so no conclusion about them follows.
- **Package and split comparisons:** A against B and C compares complete workflows; B against C
  cannot separate the reasoning value of formulation from splitting the answer contract. The
  common-cell comparison is selected by completion.
- **Uncontrolled:** vLLM's prefix cache state and unseeded sampling.

## Artifacts

The raw artifacts are not published. Alongside this report, the evaluation recorded:

- **Configuration C:** the experimental change, with its tests and test failures.
- **Run metadata:** for all 18 Stage 2 and 3 smoke experiments, the commit, dirty flag, workflow
  version, full prompt and dataset hashes, inference and validator settings, limits, and run
  settings.
- **Scoring results:** every investigation with its judged labels, every rejected decision with its
  full reason, and the manual correction and sensitivity figures.
- **Case exports:** for all 99 investigations, the record, expected outcome, judgments, and every
  model request and answer. Requests keep only the first 80 characters of the system prompt, so the
  commits and full prompt hashes identify the prompts.
- **Judge usage, analysis scripts, and logs** for each run.
