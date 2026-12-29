# ADR-008: Evaluation and Observability

**Status:** Accepted  
**Date:** 2026-11-03

## Context

The application must produce evidence-backed investigations while operating reliably with locally hosted LLMs.

We need to measure investigation quality, understand agent decisions, identify failures, and evaluate inference performance under concurrent workloads.

## Decision

Use separate but complementary evaluation and observability capabilities.

**Evaluation:**
- Maintain versioned development and test datasets with expected outcomes and supporting evidence.
- Evaluate diagnosis accuracy, evidence grounding, tool-use efficiency, and operational performance.
- Run deterministic checks and LLM-as-a-judge assessments within the same evaluation pipeline, using an independently configurable evaluator model. Report their results separately.
- Run evaluations independently of live inference serving.
- Use Arize Phoenix to inspect traces and evaluation results.

**Observability:**
- Use OpenTelemetry instrumentation for agent and inference tracing.
- Use Prometheus to collect application, worker, inference, and infrastructure metrics.
- Use Grafana with preconfigured dashboards for investigation activity, worker performance, inference concurrency, latency, throughput, and GPU utilization.
- Use structured application logs for operational troubleshooting.
- Correlate investigation records with traces using investigation identifiers.

Track inference metrics including time to first token (TTFT), prefill throughput, generation throughput, and GPU memory usage where supported by the inference backend.

## Alternatives considered

- **Logs and basic metrics only:** Simpler, but insufficient for understanding multi-step agent investigations and evidence quality.
- **Evaluation only through manual review:** Useful for qualitative assessment, but difficult to reproduce and compare systematically.
- **Custom observability dashboards:** Adds development and maintenance work without clear benefits over existing tools.

## Consequences

**Benefits:**
- Reproducible comparisons across models and configurations.
- Better visibility into agent behavior and investigation failures.
- Measurable inference performance under concurrent workloads.
- Clear separation between evaluation, tracing, and operational monitoring.

**Trade-offs:**
- Additional infrastructure and instrumentation.
- Evaluation datasets and scoring criteria require maintenance.
- LLM-as-a-judge results require validation and cannot replace deterministic security checks.