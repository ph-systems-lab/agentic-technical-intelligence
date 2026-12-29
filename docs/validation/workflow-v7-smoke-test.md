# Workflow version 7 real-inference smoke test

**Passed on 2026-12-17** with the Linux launcher and
`amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` on the restored implementation before publication.

All six synthetic investigations completed with a persisted diagnosis and an accepted semantic
review. Each event stream reported `diagnosis_started`, then `review_started`, then ended.
Phoenix recorded 15 decisions, 10 evidence collection steps, six diagnoses and six validation
steps. No revision ran.

The cases were SYN-AUTH-001, SYN-AUTH-003, SYN-IMPORT-001, SYN-IMPORT-003, SYN-INCIDENT-001
and SYN-INCIDENT-002. The test verified API and event stream behavior. It did not assess diagnosis
quality, browser rendering or macOS startup.

The recorded responses, traces, and logs are not published.
