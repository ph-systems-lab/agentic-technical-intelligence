# Semantic diagnosis validation evaluation 

Real-model results for semantic validation: a second model call that reviews each diagnosis before
it is published and can ask for one revision. The implementation is verified; its effectiveness is
not demonstrated. On the development split, the validator accepted all six diagnoses on their first
validation, and no revision ran. Compared with the
[pre-redesign baseline](pre-redesign-baseline.md), the judged ratings differ for two scenarios, and
confidence and escalation alignment are the same.
With one run of each configuration, these results do not show whether validation changes diagnosis
quality.


## What ran

| Workflow version | Change |
| --- | --- |
| 1 | The baseline. Begins with a `verify_context` step. |
| 2 | Customer access is verified when a worker claims the job, not as a workflow step. |
| 3 | Semantic validation before publication, one revision on request, and the assessment deadline. |

These experiments ran version 3. The hypothesis-driven redesign is not implemented: the decision
and diagnosis system prompts have the baseline's hashes. Their user messages differ from the
baseline's: the problem description is a JSON string, and `<` is escaped in untrusted text.

- **Model and backend:** as the baseline. `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` (revision
  `5f5d9fa`) with thinking, temperature 0.3 and top-p 0.95, on vLLM 0.33.0 with a KV cache of
  80,341 tokens. The validator uses the same model and server, with up to 8,192 output tokens, a
  300-second request timeout, and an input budget of 8,000 tokens.
- **Limits:** the baseline's, plus a 600-second assessment limit for the diagnosis and its
  validation. The case timeout is 1,500 seconds.
- **Judge:** `gpt-6-luna`, evaluation prompt version `2`, default sampling, 300-second timeout.
  Its prompts have the baseline judgments' hashes.
- **Recovery:** the experiments ran before a fix to recovery during validation. Every job ran in
  one attempt, so no recovery occurred and the fix does not affect these results.

## Implementation verification

Automated tests cover the workflow: the unit and PostgreSQL integration tests cover the validation
outcomes, the revision, deadlines, recovery, and publication, with scripted validator verdicts, and
the frontend tests cover their display. Separately, a replay of the five fixed validator regression
cases (`evaluate_investigations.py validate-cases`) exercises the validator's verdicts with the real
model, without the workflow or a revision. Three runs of each matched every expectation:

| Case | Expected | Verdicts | Completion tokens | Seconds |
| --- | --- | --- | --- | --- |
| `Q1` | rejected | 3 × `revise_assessment` | 2,159–2,712 | 24–31 |
| `Q2` | rejected | 3 × `revise_assessment` | 2,325–2,764 | 27–31 |
| `Q6` | rejected | 3 × `revise_assessment` | 3,350–5,194 | 38–60 |
| `Q8` | rejected | 3 × `revise_assessment` | 2,233–4,094 | 25–46 |
| `CONTROL` | accepted | 3 × `accept` | 554–607 | 6–7 |

Each run sent one request, which ended normally with complete token usage; none reached a limit.
Every rejection named the planted error correctly. The cases measure the validator alone, on fixed
inputs.

## Development split

| | Baseline, concurrent | Semantic validation |
| --- | --- | --- |
| Phoenix experiment | `RXhwZXJpbWVudDoxNg==` | `RXhwZXJpbWVudDoxOA==` |
| Workflow version | 1 | 3 |
| Cases at once / workers | 6 / 12 | 6 / 12 |
| Investigations completed | 6 of 6 | 6 of 6, each validated once and accepted |
| Task phase (`execution_seconds`) | 160.4 s | 222.4 s |
| Tokens, decision and diagnosis | 71,261 | 74,045 |
| Tokens, validation | none | 22,389 |

All traces are complete, and every job took one attempt.

| Scenario | Seconds | Root cause | Evidence sufficiency | Limitations |
| --- | --- | --- | --- | --- |
| SYN-AUTH-001 | 94.2 / 116.4 | partially correct | supported | inadequate |
| SYN-AUTH-003 | 128.9 / 176.0 | incorrect | supported / **overclaimed** | partially adequate |
| SYN-IMPORT-001 | 65.9 / 70.5 | correct | supported | inadequate |
| SYN-IMPORT-003 | 86.2 / 108.2 | incorrect / **partially correct** | overclaimed / **supported** | partially adequate / **inadequate** |
| SYN-INCIDENT-001 | 106.9 / 102.4 | partially correct | overclaimed | inadequate |
| SYN-INCIDENT-002 | 154.5 / 218.8 | correct | appropriately uncertain | inadequate |

Each cell is baseline / semantic validation, or one value if both are the same. Confidence,
escalation, and supporting-record coverage are unchanged for every scenario.

## Findings

- **No semantic revisions:** each of the six diagnoses was accepted on its first validation. The
  revision is covered only by the automated workflow tests; no real-model run has exercised it.
- **Observed ratings:** 2 correct, 3 partially correct, and 1 incorrect root cause, against 2, 2,
  and 2 in the baseline. SYN-IMPORT-003 moved from incorrect to partially correct, and SYN-AUTH-003
  from supported to overclaimed evidence. The validator accepted both diagnoses as they were, so
  these differences are not caused by a revision. One run of each configuration cannot show
  whether they would recur.
- **Confidence and escalation:** no diagnosis has the expected confidence. Five are overconfident
  and SYN-INCIDENT-002 is underconfident, as in the baseline. SYN-AUTH-003 and SYN-IMPORT-003 still
  miss the expected escalation. The validator accepted all four `high`-confidence diagnoses whose
  expected confidence is `low` or `moderate`.
- **A missed overclaim:** SYN-AUTH-003 attributes intermittent 401s to the client at `high`
  confidence. The evidence shows `missing_credentials` and `unknown_key` failures without a key,
  but no single cause, and the diagnosis's own limitation says the client-side cause is not
  visible. The validator's confidence and open-question checks should cover this.
- **Known judging problem:** for SYN-INCIDENT-001, the judge found the incident's effect on the
  customer unestablished, but `get_service_incidents` returns only incidents that affect the
  customer, which the judge is not told. Its evidence sufficiency judgment is therefore unreliable,
  as in the baseline.
- **Cost:** validation took one request per investigation, 13 to 28 seconds and 3,152 to 4,727
  tokens. The task phase took 39% longer, including more tool calls in three scenarios.

A sequential run, `RXhwZXJpbWVudDoxNw==`, was stopped on request and is not a result. Two of its
investigations failed when a primary request reached the 120-second timeout, before validation, as
in the sequential baseline.

## Limitations

- **Six development cases, one run each:** a single case is about 17 percentage points, and no
  configuration was repeated, so the observed differences may not recur. Validator effectiveness is
  not demonstrated. The held-out split was not run.
- **Same model for both roles:** the validator shares the investigation model's blind spots.
- **Regression cases are fixed:** they are reconstructed or adapted from documented failures, over a
  snapshot of demo data, not the original investigations' inputs.
- **The judge is not ground truth:** as for the baseline.

The raw experiments and judgments are not published; experiment IDs identify them in the original
local Phoenix instance.
