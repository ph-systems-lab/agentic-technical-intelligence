"""Inference against a lightweight mock OpenAI-compatible HTTP server.

The server runs in-process on a loopback port, so requests go through real
HTTP connections without a GPU, model download, or hosted account.
"""

import asyncio
import time
from collections.abc import Iterator

import pytest

from agentic_technical_intelligence.inference.config import InferenceSettings
from agentic_technical_intelligence.inference.factory import create_inference_provider
from agentic_technical_intelligence.inference.provider import (
    ChatMessage,
    InferenceProvider,
    InferenceTimeoutError,
    InferenceUnavailableError,
    ModelNotAvailableError,
)
from integration.inference_helpers import (
    SERVED_MODEL,
    SLOW_MODEL_DELAY_SECONDS,
    MockServer,
    running_mock_inference_server,
)
from integration.mcp_helpers import HOST, free_port

MESSAGES = [ChatMessage("user", "Why are imports failing?")]


@pytest.fixture
def mock_server() -> Iterator[MockServer]:
    with running_mock_inference_server() as server:
        yield server


def _provider(base_url: str, model: str = SERVED_MODEL, timeout: float = 5.0) -> InferenceProvider:
    return create_inference_provider(
        InferenceSettings(provider="vllm", base_url=base_url, model=model, timeout_seconds=timeout)
    )


def test_generates_completion(mock_server: MockServer) -> None:
    result = asyncio.run(_provider(mock_server.base_url).generate(MESSAGES))

    assert result.content == "echo: Why are imports failing?"
    assert result.model == SERVED_MODEL
    assert (result.prompt_tokens, result.completion_tokens) == (7, 5)
    assert mock_server.state.requests[0]["model"] == SERVED_MODEL


def test_unknown_model_raises_model_not_available(mock_server: MockServer) -> None:
    with pytest.raises(ModelNotAvailableError):
        asyncio.run(_provider(mock_server.base_url, model="missing-model").generate(MESSAGES))


def test_unreachable_server_raises_unavailable() -> None:
    base_url = f"http://{HOST}:{free_port()}/v1"

    with pytest.raises(InferenceUnavailableError, match="connection failed"):
        asyncio.run(_provider(base_url).generate(MESSAGES))


def test_slow_server_raises_timeout(mock_server: MockServer) -> None:
    provider = _provider(mock_server.base_url, model="slow", timeout=0.1)

    with pytest.raises(InferenceTimeoutError):
        asyncio.run(provider.generate(MESSAGES))


def test_concurrent_requests_run_concurrently(mock_server: MockServer) -> None:
    provider = _provider(mock_server.base_url, model="slow")

    async def generate_all() -> None:
        await asyncio.gather(*(provider.generate(MESSAGES) for _ in range(4)))

    started = time.monotonic()
    asyncio.run(generate_all())

    assert len(mock_server.state.requests) == 4
    assert time.monotonic() - started < SLOW_MODEL_DELAY_SECONDS * 3


def test_cancellation_disconnects_from_server(mock_server: MockServer) -> None:
    provider = _provider(mock_server.base_url, model="hang", timeout=30)

    async def cancel_in_flight() -> None:
        task = asyncio.create_task(provider.generate(MESSAGES))
        while not mock_server.state.slow_request_started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_in_flight())

    assert mock_server.state.client_disconnected.wait(timeout=5)
