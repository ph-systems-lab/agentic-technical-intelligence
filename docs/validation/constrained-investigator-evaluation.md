# Schema-constrained investigator generation 

Tests whether constraining the investigator's answers to a JSON Schema during generation removes
the bottleneck found in the [architecture evaluation](architecture-evaluation.md): no
investigator request for additional diagnostics was accepted there, mostly because of invalid
JSON, so iterative hypothesis-driven investigation was never exercised.

**Status:** Stages 1–3 complete and corrected after an independent review, from the retained
artifacts only (no further investigations or judging). The raw artifacts are not published. A small screening experiment, not proof: 6
development scenarios, 3 rounds per arm, one model with thinking off, no LLM judging. The
experimental code was never merged.

## Summary

- **Format reliability: achieved in the tested configuration and sample.** With Gemma 4 26B-A4B
  W4A16, thinking off, and vLLM 0.33 with xgrammar and compact JSON, all 32 constrained
  investigator answers were valid JSON and matched the schema. Of 29 unconstrained answers, 26
  were valid JSON and 22 matched the schema. Syntax and form rejections at the investigator fell
  from 6 to 0. Accepted follow-up diagnostic batches rose from 1 to 11 (in 11 of 18
  investigations), and all 11 ran. Latency and token costs changed little.
- **Evidence-driven iteration: limited.** New evidence reached the investigative state in 4 of the
  11 accepted answers after a batch: one new finding citing it and three hypothesis assessments
  discussing it. No hypothesis status changed after new evidence in the constrained arm: the two
  attempts to reject a hypothesis were refused for relation conflicts. No investigation selected a
  second follow-up batch.
- **The `interpretation` field was filler.** All 13 constrained answers after a batch (11 accepted,
  2 rejected) wrote `", "`. Of the 11 accepted, 4 interpreted the new evidence substantively in
  another field, 4 cited a negative result in one clause, and 3 did not refer to it.
- **Follow-up selection was mostly not diagnostic.** 7 of the 11 batches were low-relevance
  cross-checks; only 3 used a tool the scenario's ground truth lists as useful.
- **Recommendation:** do not adopt constrained decoding as is. Evaluate the revised investigator
  prompt with and without constrained decoding before deciding whether to simplify the
  response contract (see [Recommendation](#recommendation)).

## Configuration

| | Value |
| --- | --- |
| Revision | Unmerged experimental change; clean tree in every experiment |
| Workflow | Configuration B of the [architecture evaluation](architecture-evaluation.md): discover → formulate → investigate → diagnose → validate (workflow version 6); investigator prompt SHA-256 `a9050eec…`, identical to that B's |
| Investigation model | `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor`, revision `5f5d9fa5…`, thinking off, temperature 0.3, top-p 0.95, no output limit, timeout 120 s |
| Semantic validator | the same model and server, thinking off, temperature 0.3, top-p 0.95, its own limits: 8,192 output tokens, 8,000 input tokens, 16,384-token context window, 300 s timeout |
| Server | one vLLM 0.33.0 (`vllm/vllm-openai-rocm:v0.33.0-rocm100`, digest `sha256:4fcd39b7…3fba`), Radeon AI PRO R9700, `--max-model-len=16384 --gpu-memory-utilization=0.85 --reasoning-parser=gemma4`, KV cache 80,341 tokens, as in the architecture evaluation, plus `--structured-outputs-config.backend=xgrammar --structured-outputs-config.disable_any_whitespace=true` for both arms; xgrammar 0.2.8 |
| Limits | defaults: 8 steps, 5 tool calls, 3 per batch, 10 operations, 6,000 context tokens, 600 s, 2 consecutive rejections |
| Execution | `evaluate_investigations.py run --split development --concurrency 6`, 12 workers, dedicated database, development split of synthetic v2.1.0 (content SHA-256 `ce3faf47…`) |
| Arms | `INVESTIGATOR_RESPONSE_SCHEMA=false` (unconstrained) or `true` (constrained), exported to the launcher, so to every worker, and to the runner; checked in every worker's environment and recorded in each experiment's metadata |
| Judging | none (no evaluator configured); deterministic measures from traces and manual trace review |

### The experimental integration

Only the investigator's inference request carries a schema, as an OpenAI `json_schema` response
format that vLLM enforces by constrained decoding. Discovery, formulation, diagnosis, and the
semantic validator are unconstrained; traces confirm it (see [Results](#results)). Prompts, parsing,
and every application check are unchanged: the schema only guides decoding.

The schema follows the investigator contract field for field and is built per request: the
interpretation must be empty when no batch awaits interpretation and nonempty otherwise, and list
bounds follow the limits. SHA-256 of the canonical JSON with default limits: `4979c921…256a`
(interpretation required) and `b0942cb9…079` (none required). Compile time with xgrammar and the
Gemma tokenizer: about 33 ms per schema, offline.

What the schema and the application accept differs, by design and tested in both directions:

- **Only the application checks** handle existence, temporary reference declaration and reuse,
  relation-list conflicts, status and assessment rules, revisions or updates that change nothing,
  blank text, every length limit (a length limit enforced during decoding would cut text off
  instead of rejecting it), repeated calls, and the tool-call budget.
- **Only the schema rejects** answers without `interpretation` or `operations`, a whitespace-only
  interpretation when none is required, text around the JSON object, and UUID arguments in a
  non-canonical form.
- **Both reject** extra keys, `next` as a string, the tool as the `action`, customer arguments,
  unknown tools, arguments, operations, or statuses, invalid enum values, existing handles as new
  references, missing or empty evidence, `null` for an omitted field, and too many calls or
  operations.

Neither checks whether a relation is justified: a structurally valid relation, accepted by both,
may still contradict the evidence or the hypothesis's own assessment (see
[Effect of new evidence](#effect-of-new-evidence)).

### Server findings that shaped the setup

- **Whitespace runaway.** With vLLM's default grammar, which allows any whitespace between tokens,
  8 of 10 feasibility requests generated whitespace until the token limit; one filled the 16,384
  token window in 188 s. It happened where the grammar forbade what the model would otherwise
  write. vLLM 0.33 ignores the per-request `disable_any_whitespace` option and reads only the
  server setting, so compact JSON must be configured on the server. It applies only to requests
  with a schema, so both arms shared one server.
- **Reasoning parser.** The schema is enforced with `--reasoning-parser=gemma4` and thinking
  off, as in the architecture evaluation.

## Smoke test

Excluded from the results. Experiment `RXhwZXJpbWVudDo0OA==` plus direct requests.

- vLLM accepted and enforced both final schemas: 32 of 32 direct requests returned valid JSON
  matching the schema with formats checked, including requests asking for extra keys, a customer
  argument, `next` as a string, or `H1` as a new reference; all finished with `stop`, at most 231
  tokens and 2.5 s. In the workflow run, 9 of 9 investigator answers matched.
- Worker traces carried the expected schema hash on every investigator request and none on the
  other phases.
- **UUID formats are enforced by fabrication.** Asked to use `"integration-42"` or `"1234"` as an
  ID, the model produced invented UUIDs in canonical form; asked for a customer argument, it once
  put the customer's ID in `integration_id`. The application would have rejected the original
  values with feedback; constrained, they become well-formed wrong IDs that pass validation and
  reach the tool, which scopes every call to the investigation's customer. No experimental call
  was affected: every UUID argument there was `null`.
- **Property order is enforced as declared.** xgrammar generates properties in the schema's
  declared order. Probes first run with schema files saved with sorted keys generated differently,
  for example choosing a different tool when `arguments` preceded `tool`; the files were saved
  again in the order the code sends them, and the probes rerun. The canonical SHA-256 ignores key
  order, so it does not identify the order.

## Results

Experiments, in run order (first arm of each round first):

| Round | Unconstrained | Constrained |
| --- | --- | --- |
| 1 | `RXhwZXJpbWVudDo0OQ==` (1st) | `RXhwZXJpbWVudDo1MA==` (2nd) |
| 2 | `RXhwZXJpbWVudDo1Mg==` (2nd) | `RXhwZXJpbWVudDo1MQ==` (1st) |
| 3 | `RXhwZXJpbWVudDo1Mw==` (1st) | `RXhwZXJpbWVudDo1NA==` (2nd) |

| 18 investigations per arm | Unconstrained | Constrained |
| --- | --- | --- |
| Completed | 14 | 15 |
| Failed, all `rejected_decisions` | 4, all at the investigator | 3: 1 investigator, 1 discovery, 1 formulation |
| Investigator answers that are valid JSON | 26 of 29 | 32 of 32 |
| Investigator answers that match the schema | 22 of 29 | 32 of 32 |
| Investigator syntax or form rejections | 6: 3 invalid JSON, 3 unexpected fields | 0 |
| Investigator semantic rejections | 8: 6 relation conflicts, 1 repeated call, 1 existing handle as a new reference | 6: 3 repeated calls, 3 relation conflicts |
| Investigator answers selecting calls (attempted follow-up batches) | 9, in 6 investigations; 5 first answers | 15, in 12 investigations; 12 first answers |
| Accepted follow-up batches | 1 | 11, in 11 investigations |
| Follow-up batches executed | 1 (2 calls) | 11 (14 calls, all completed) |
| Answers after a batch (accepted) | 2 (1) | 13 (11) |
| Substantive `interpretation` after a batch | 2 of 2 | 0 of 13: all `", "` |
| Accepted hypothesis status changes after new evidence | 1 (`open` to `supported`) | 0 (2 attempted rejections refused) |
| Second follow-up batch | 0 | 0 |
| Investigator latency, median / max | 5.7 s / 9.2 s | 5.9 s / 10.5 s |
| Investigator completion tokens, median / max | 166 / 250 | 163 / 320 |
| Investigator prompt tokens, median / max | 3,795 / 4,754 | 4,156 / 5,008 |
| Finishes at a token limit; inference errors (all requests) | 0; 0 | 0; 0 |
| Tokens, prompt / completion, all 18 investigations | 257,859 / 19,482 | 289,345 / 20,058 |
| Tokens per investigation: mean of all 18; median prompt / completion | 15,408; 13,386 / 1,081 | 17,189; 17,575 / 1,074 |
| Tokens per completed investigation (all tokens / completed investigations) | 19,810 | 20,627 |
| Investigation duration, median / max | 34.1 s / 42.6 s | 37.1 s / 45.7 s |

How the rows count:

- **Valid JSON** means the text between the first `{` and the last `}` parses, as the application
  extracts it; **matches the schema** checks that object against the schema variant its request
  needed, with formats. The 4 unconstrained answers that are valid JSON but do not match it were 3
  answers with an unexpected field (rejected for it) and 1 that used an existing handle as a new
  reference and had an invalid `next`.
- **Attempted follow-up batches** count investigator answers whose next step selects calls, once
  per answer, including rejected answers and repeated attempts within an investigation; for
  invalid JSON, the selection is recognized by pattern. **Executed calls** count the tool calls of
  accepted investigator batches; each was a first attempt.
- **Token counts** cover every inference request of the investigations, including the validator,
  which runs with the limits in [Configuration](#configuration). Tokens per completed
  investigation divide all tokens, failed investigations included, by the completed ones, so the
  arm with more failures (unconstrained) is charged more per completion.

Traces confirm the arms: all 32 constrained investigator requests carry a schema hash (19
`b0942cb9…`, 13 `4979c921…`); none of the 29 unconstrained investigator requests, and none of the
discovery, formulation, diagnosis, or validator requests in either arm, do. The vLLM log records
287 chat completions, all successful. The unconstrained arm reproduces the architecture evaluation's B on the
development split (14 of 18 completed; invalid JSON and relation conflicts at the investigator).

### Discovery and formulation rejections

These phases are unconstrained in both arms.

| Arm, round, scenario | Sequence | Outcome |
| --- | --- | --- |
| Constrained, 1, SYN-INCIDENT-001 | discovery rejected (unexpected field), discovery rejected (unexpected field) | failed at discovery |
| Constrained, 2, SYN-AUTH-003 | discovery accepted, formulation rejected (undeclared temporary reference), formulation rejected (relation conflict) | failed at formulation |
| Unconstrained, 2, SYN-INCIDENT-001 | discovery rejected (unexpected field), discovery accepted, formulation accepted | completed |
| Unconstrained, 2, SYN-AUTH-003 | discovery accepted, formulation rejected (undeclared temporary reference), formulation accepted | failed later, at the investigator (relation conflict, then invalid JSON) |

Discovery was rejected 2 times in the constrained arm and once in the unconstrained arm, and
formulation likewise; each other discovery and formulation answer was accepted.

## Stage 3 analysis

### The 11 constrained follow-up batches

Each executed batch and the investigator's next answer were reviewed from their traces. The table
covers the 11 accepted answers after a batch; the 2 rejected answers after a batch (both
SYN-INCIDENT-002) are described in the first rows.

| Scenario (round) | Selected calls | Relevance | Where the new evidence was interpreted | Effect on the investigation |
| --- | --- | --- | --- | --- |
| SYN-INCIDENT-002 (1, 3) | incidents: reporting, api | relevant: tests H2, an incident filed under another service | reason and H2's assessment, substantively | attempted rejection of H2, refused for a relation conflict; the accepted correction kept H2 `open` with F2 still supporting it |
| SYN-AUTH-003 (1) | incidents: api, dashboards | mixed: API incidents test a real competing cause; dashboards do not | reason and H2's assessment, substantively | explicit exclusion of an alternative: INC-9003 excluded on timing; no status or relation change |
| SYN-INCIDENT-001 (2) | import diagnostics | relevant: checks the customer's report that imports work | a new finding citing the new evidence, and the reason | corroboration of an observation, recorded as a finding; H1 left `open` although the reason calls it the cause |
| SYN-IMPORT-003 (1, 2, 3) | API authentication diagnostics | low: each purpose says the errors point to the source | one clause of the reason ("no API authentication failures") | incidental negative result cited; no state change |
| SYN-AUTH-001 (2) | import diagnostics | low: the revoked-key cause was already established | one clause of the reason | incidental negative result cited; no state change; H1 left `open` although the reason calls it the cause |
| SYN-AUTH-001 (1, 3), SYN-AUTH-003 (3) | import diagnostics | low: selected after the main hypothesis was already `supported` | nowhere | none |

#### Misplaced or absent interpretation

Of the 11 accepted answers, the interpretation was misplaced, not absent, in 4: the actual gain was
stated substantively in the reason, an assessment, or a finding. In 4 more, the only reference to
the new evidence was a clause citing a negative result. In 3, nothing in the answer referred to
it. The 2 rejected answers after a batch also wrote `", "` and interpreted the evidence in an
assessment and the reason. The unconstrained arm's 2 answers after its one batch stated their
interpretation in `interpretation`, the assessment, and the reason, with heavy overlap between
`interpretation` and `reason`.

#### Effect of new evidence

The new evidence is classified by what the answer did with it, not by whether the explanation
became more likely:

- **Explicit exclusion of an alternative:** once (SYN-AUTH-003, round 1), where the assessment
  excludes a resolved incident as the cause on timing.
- **Corroboration of an observation:** once (SYN-INCIDENT-001, round 2), where a new finding
  confirms the customer's report that imports work. It does not test the incident hypothesis.
- **Incidental negative result:** 4 times, where a call unlikely to matter returned nothing and
  the reason mentions it in passing.
- **Attempted change, refused:** twice (SYN-INCIDENT-002, rounds 1 and 3), where the model tried
  to reject H2 by listing F2 as contradicting without removing it from supporting.
- **None:** 3 times.

**Structurally valid is not semantically justified.** In SYN-INCIDENT-002, the accepted
correction kept F2 ("no recorded dashboard service incidents") as supporting H2 ("the failure is
part of a broader incident not tracked under dashboards"), while H2's new assessment says the
related services showed no matching incident. The refused answer, which listed F2 as
contradicting, was closer to the evidence but structurally invalid. In SYN-IMPORT-003, a duplicate
hypothesis listed F2 ("no data-import incidents") as contradicting the explanation "not a platform
outage", which it rather supports; formulation there created two hypotheses with identical
statements, and no answer merged or distinguished them. The unconstrained status change (round 2,
SYN-IMPORT-003) is structurally valid and plausible, but rests on findings that existed before the
batch; the new evidence appears only in the assessment and interpretation, as an exclusion.

#### Limited evidence-driven iteration was demonstrated

The loop did run in a limited form: the investigator selected a batch, the batch executed, and in 4
of 11 accepted answers the new evidence entered the investigative state (one finding, three
assessments), with two more attempts refused. What was not observed in the constrained arm is a
status change following new evidence, a relation change justified by it, or a second batch
selected because of it.

#### Diagnostic relevance

Only 3 batches used a tool the scenario's ground truth lists as useful (SYN-INCIDENT-002 twice,
SYN-INCIDENT-001 once); a fourth (SYN-AUTH-003, round 1) tested a plausible competing cause. The
other 7 were cross-domain checks selected with the main hypothesis already established or with
purposes admitting the result was unlikely to matter. Most scenarios repeated the same choice in
every round with a follow-up (SYN-AUTH-003 did not). They look like a confirmation step before
concluding rather than a test of a competing hypothesis. Diagnosis correctness was not judged.

### Possible explanations for the filler interpretation

None of these is established as a cause; the experiment did not vary any of them.

- **Duplicated reasoning.** After a batch, a concluding answer must state the batch's actual gain
  in `interpretation`, the grounds for record changes in findings or assessments, and in `reason`
  why further diagnostics are unlikely to add value. For a conclusion these largely overlap. The
  model may have treated `interpretation` as redundant and written its reasoning in `reason`, the
  field that justifies its decision. Duplication also invites inconsistency: twice the reason
  called a hypothesis the cause while its status stayed `open`.
- **Punctuation generation.** In the first answer, `interpretation` must be `""`. One possible
  mechanism for `", "` (and for `": "` in feasibility probes) is that the model's most likely
  continuation after the opening quote is the closing quote, which `minLength: 1` masks, so
  punctuation is generated before the string closes. No unconstrained data shows the model's
  preference at that position (the architecture evaluation had no accepted batch, and this run's unconstrained arm had
  one).
- **Field order.** `interpretation` is the first property, so the model writes it before its
  operations and before deciding whether to conclude; its reasoning appears later, in `reason`.
  Calls declare `tool`, `arguments`, then `purpose`, so the purpose follows the choice. The order
  matches the prompt. The smoke probes showed that order changes what the model generates, not
  that it caused the filler. If a schema is ever adopted, its identity should include property
  order, for example a hash of the exact serialized schema sent.

The application accepts `", "` because it rejects only blank text. Stricter validation of
`interpretation`, such as a minimum length or content, might yield longer filler or a copy of the
reason without making the model interpret evidence; if duplicated reasoning contributes, it would
treat a symptom.

### Remaining semantic rejections

| Pattern | Unconstrained | Constrained |
| --- | --- | --- |
| Investigator: relation conflict (a finding in more than one relation list of a hypothesis) | 6 | 3, including both attempted rejections of H2 after new evidence |
| Investigator: repeated call the history does not allow | 1 | 3, all SYN-INCIDENT-002 |
| Investigator: existing handle as a new record's reference | 1 | 0 (the schema prevents it) |
| Discovery: unexpected field | 1 | 2 |
| Formulation: undeclared temporary reference | 1 | 1 |
| Formulation: relation conflict | 0 | 1 |

Constrained decoding removes the investigator's syntax errors but not these. In the reviewed
cases, the relation conflict arises from the update semantics: a supplied list replaces the old
one and an omitted list is kept, so moving a finding from `supporting` to `contradicting` requires
both lists. It refused both attempted hypothesis rejections after new evidence in the constrained
arm (its third investigator relation conflict was in a first answer) and the unconstrained arm's
first attempt at its one refinement, which succeeded on correction.

### Operational cost

Constrained decoding cost little here: about 33 ms of offline compilation per schema, an
investigator latency median 0.2 s higher at concurrency 6 (run-to-run variation was not measured),
and similar completion tokens per request. Investigations took about 3 s longer at the median.
Measured over all 18 investigations, the constrained arm used 12% more tokens (17,189 against
15,408 per investigation, 32,062 in total): 18,753 at the investigator, with 3 more requests and
larger contexts, and 16,472 in diagnosis and validation, with one more of each and more evidence
to assess; formulation used 3,171 fewer. Per completed investigation the difference is 4%,
because the unconstrained arm had one more failure. No request
hit a token limit or failed at inference once the server generated compact JSON. Requirements
outside the request: a server with constrained decoding and the server-wide whitespace setting.

## Recommendation

1. **Do not adopt constrained decoding as is.** In this configuration and sample it fixed output
   format and enabled accepted follow-up batches, but iteration on new evidence stayed limited: no
   interpretation in the field meant for it, no accepted status change after new evidence, never a
   second follow-up, and mostly non-diagnostic batch choices. Adopting it would also need a
   decision on UUID formats (fabrication versus rejection), a server-level configuration that only
   some providers support, and an architecture decision, since inference must stay
   provider-independent.
2. **Next, evaluate the revised investigator prompt with and without constrained decoding**,
   reusing this experiment's arms as the original-prompt baselines if their settings
   and artifacts remain comparable. The prompt revision addresses selecting diagnostics only when
   a plausible result would materially change understanding, and updating both relation lists
   when moving a finding. Measure interpretation in the intended field and elsewhere, accepted
   versus attempted reassessments, second follow-ups, and diagnostic relevance, not only
   acceptance.
3. **Decide on simplifying the response contract only after that evaluation.** Options to consider then
   include a concluding answer without a separate interpretation, interpretation as structured
   effects of each new evidence handle on hypotheses, relation updates that cannot conflict, and
   the order of fields.
4. **Do not make interpretation validation stricter first.** It may produce longer filler without
   interpretation.

## Limitations

- Six development scenarios, three rounds each, at one temperature and without seeds: screening
  evidence with run-to-run variation; the held-out split was not run.
- One model, with thinking off; thinking, larger models, and other servers were out of scope.
  Format reliability is shown for this configuration only.
- No diagnosis-quality judging. Relevance, interpretation, and the effect of new evidence were
  classified manually from traces by one reviewer, with the scenarios' `useful_tools` as the only
  external reference.
- The automated count of substantive interpretation requires at least 10 non-punctuation
  characters in `interpretation`; the classification above is by inspection.
- The server setting for compact JSON is a deviation from the architecture evaluation, limited to requests with a schema.
- The explanations for the filler interpretation, including the influence of field order, are
  hypotheses.
- Tooling incidents that affected no result: a first Stage 2 start stopped before any
  investigation because its worker check counted the `uv` wrapper processes; the run script
  dropped the base64 padding of experiment IDs, which was restored; feasibility probes first used
  sorted-key schema files.

## Artifacts

The raw artifacts are not published. Alongside this report, the experiment recorded:

- **Configuration:** both schemas as sent, the vLLM settings, and the experimental change.
- **Feasibility and smoke tests:** the draft schema, the direct probes with their outputs, and the
  smoke experiment's metadata and analysis.
- **Results:** run metadata, every span of every investigation, and per-investigation, per-answer,
  and per-request tables, including follow-up calls and batches.
- **Analysis:** the follow-up cases with contexts and answers, the case review before and after the
  review corrections, costs, and the checks of schema compliance, rejections, and counts.
- **Scripts and logs** of every run, including the aborted start.
