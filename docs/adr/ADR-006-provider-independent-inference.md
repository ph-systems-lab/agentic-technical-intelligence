# ADR-006: Provider-Independent Inference Architecture

**Status:** Accepted  
**Date:** 2026-11-03

**Last updated:** 2026-12-09

## Context

The application must support local LLM inference as a first-class capability without depending on commercial AI APIs.

It should accommodate different hardware environments and allow models or inference backends to be changed without modifying the investigation workflow.

Concurrent investigations must also operate within available inference resources.

## Decision

Use a common inference interface that separates the investigation agent from the underlying model provider.

Support the following inference options:

- Local vLLM with ROCm for supported AMD GPUs.
- Local vLLM with CUDA for supported NVIDIA GPUs.
- CPU inference where practical.
- Optional hosted inference providers.

Use one configured inference provider and model per deployment for investigation decisions and diagnoses. Model selection and generation settings are managed through configuration rather than the application UI.

The semantic diagnosis validator is the only exception: it can be configured to use a different model, provider, or endpoint. With the primary provider and the primary base URL (compared without a trailing slash), it inherits the primary connection settings, including the API key and allowed HTTP hosts; a model-only override therefore reuses the primary credentials, unless the validator's own API key is set. Any other provider or base URL, including one that differs only in its path on the same server, is an isolated endpoint: the validator's base URL and model must be configured, and it uses only its own API key and allowed HTTP hosts. The primary API key is never sent there.

Do not automatically switch providers or silently fall back to hosted inference, including between the primary provider and the validator's.

The application controls the maximum number of active investigations, while the inference backend manages model-level scheduling and concurrency.

Enforce configurable execution limits, request timeouts, and cancellation where supported. Monitor inference performance and resource usage.

## Alternatives considered

- **Direct integration with one provider:** Simpler initially, but tightly couples the agent to a specific inference backend.
- **Automatic provider switching:** Offers potential flexibility but introduces unpredictable resource usage, costs, and operational behavior.

## Consequences

**Benefits:**

- Local inference remains a first-class capability.
- Models and providers can be changed through configuration.
- Investigation logic remains independent of the inference backend.
- Supports benchmarking and evaluation across different models.

**Trade-offs:**

- Requires a small provider abstraction and consistent error handling.
- Different backends may have different capabilities and performance characteristics.
- Hardware compatibility and concurrency limits require testing.
- Local inference performance depends on available hardware and model size.