# Validation index

Records of evaluations and smoke tests during development. Each describes the revision, model, and
settings it names, not the current implementation. All use synthetic data. The development revisions, raw traces and artifacts are unpublished. See the README for [what these results can and cannot
show](../../README.md#evaluation-limitations).

The current workflow is version 7. It runs the same steps as version 3; versions 4 to 6 were the
discontinued hypothesis-driven redesign.

## Main experiments

| Experiment | Configuration | Sample | Outcome |
| --- | --- | --- | --- |
| [Architecture evaluation](architecture-evaluation.md) | Workflow versions 3 and 6, and a variant of 6; Gemma 4 26B-A4B, thinking off; GPT-6 Luna judge | 11 scenarios × 3 runs per architecture (99) | **Negative for the redesign.** The evidence-driven workflow completed 26 of 33, both hypothesis-driven variants 20 of 33. All failures were rejected model decisions. |
| [Constrained investigator generation](constrained-investigator-evaluation.md) | Workflow version 6 with and without JSON Schema decoding; Gemma 4 26B-A4B, thinking off; no judge | 6 scenarios × 3 runs per arm (36) | **Mixed.** The investigator's syntax errors disappeared and follow-up diagnostics ran, but new evidence rarely changed the investigation. Not adopted. |
| [Semantic diagnosis validation](semantic-validation-evaluation.md) | Workflow version 3; Gemma 4 26B-A4B, thinking on, as investigator and validator; GPT-6 Luna judge | 6 scenarios × 1 run, plus 5 fixed cases × 3 | **Effectiveness not demonstrated.** The validator handled every fixed case as expected, but accepted all six live diagnoses. Confidence did not improve. |
| [Pre-redesign baseline](pre-redesign-baseline.md) | Workflow version 1; Gemma 4 26B-A4B, thinking on; GPT-6 Luna judge | 6 scenarios × 2 runs (sequential, concurrent) | Completed 5 and 6 of 6. Two root causes were correct in the concurrent run. No diagnosis had the expected confidence. |
| [End-to-end evaluation in Phoenix](phoenix-evaluation.md) | Workflow version 1; Qwen3-8B as investigator and judge | 11 scenarios × 1 run, twice | The evaluation process worked end to end. The model judged itself, so quality results are indicative only. |
| [Local inference validation](local-inference-e2e.md) | Pre-dataset demo data; Qwen3-8B, Gemma 4 26B-A4B, and hosted GPT-6 Luna | 9 manual scenarios per model | Isolation and evidence references held. Found unsupported and overconfident conclusions, which motivated semantic validation. |

## Smoke tests

These check operation, not diagnosis quality.

| Record | Scope |
| --- | --- |
| [Workflow version 7](workflow-v7-smoke-test.md) | Current workflow: 6 of 6 investigations completed through the API and event stream |
| [Hypothesis-driven workflow](hypothesis-workflow-smoke-test.md) | Discontinued version 6: recovery worked, but long formulation requests often timed out |
| [Concurrent diagnostics](concurrent-diagnostics-smoke-test.md) | Discontinued version 5: concurrent tool calls, recovery, and Demo Mode |
| [OIDC with a real provider](oidc-real-provider-smoke-test.md) | Browser sign-in through Keycloak behind an HTTPS proxy, including one defect found and fixed |
| [Phoenix trace walkthrough](phoenix-trace-walkthrough.md) | Trace content for success, failure, denial, and recovery |
