"""A lightweight mock OpenAI-compatible inference server for integration tests.

The server runs in-process on a loopback port, so requests go through real
HTTP connections without a GPU, model download, or hosted account.
"""

import asyncio
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from model_fakes import (
    ACCEPT_ANSWER,
    CALL_GET_CUSTOMER,
    FINISH,
    grounded_diagnosis,
    is_diagnosis_request,
    is_validation_request,
)

from agentic_technical_intelligence.inference.provider import ChatMessage
from integration.mcp_helpers import HOST, free_port

SERVED_MODEL = "test-org/test-model-AWQ"
# Answers like model_fakes.InvestigatingModel: calls get_customer once, then finishes, and
# answers diagnosis requests with model_fakes.grounded_diagnosis.
INVESTIGATOR_MODEL = "test-org/investigator"
SLOW_MODEL_DELAY_SECONDS = 0.5


def isolated_inference_environment(base_url: str, model: str) -> dict[str, str]:
    """Return this process's environment configured for vLLM at ``base_url`` serving ``model``.

    Other inference settings in the environment are dropped, so a subprocess's provider
    and model do not depend on the surrounding configuration.
    """
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("INFERENCE_")
    }
    environment.update(
        INFERENCE_PROVIDER="vllm", INFERENCE_BASE_URL=base_url, INFERENCE_MODEL=model
    )
    return environment


@dataclass
class MockServerState:
    """What the mock server observed, shared with the test thread."""

    requests: list[dict[str, Any]] = field(default_factory=list)
    slow_request_started: threading.Event = field(default_factory=threading.Event)
    client_disconnected: threading.Event = field(default_factory=threading.Event)


def _mock_app(state: MockServerState) -> FastAPI:
    """Return an app serving a minimal OpenAI-compatible chat completions API.

    ``SERVED_MODEL`` echoes the last message immediately, ``INVESTIGATOR_MODEL``
    decides an investigation's next step, diagnoses it, and accepts its
    diagnosis, ``slow`` answers after a delay, and ``hang`` waits until the
    client disconnects. Other models are not found, as vLLM reports them.
    """
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        body = await request.json()
        state.requests.append(body)
        model = body["model"]
        if model == "slow":
            await asyncio.sleep(SLOW_MODEL_DELAY_SECONDS)
        elif model == "hang":
            state.slow_request_started.set()
            while not await request.is_disconnected():
                await asyncio.sleep(0.02)
            state.client_disconnected.set()
        elif model not in (SERVED_MODEL, INVESTIGATOR_MODEL):
            error = {"message": f"The model `{model}` does not exist.", "code": 404}
            return JSONResponse({"error": error}, status_code=404)
        last_message = body["messages"][-1]["content"]
        messages = [ChatMessage(item["role"], item["content"]) for item in body["messages"]]
        if model == INVESTIGATOR_MODEL and is_diagnosis_request(messages):
            reply = grounded_diagnosis(messages)
        elif model == INVESTIGATOR_MODEL and is_validation_request(messages):
            reply = ACCEPT_ANSWER
        elif model == INVESTIGATOR_MODEL:
            collected = '"source": "mcp:get_customer"' in last_message
            reply = FINISH if collected else CALL_GET_CUSTOMER
        else:
            reply = f"echo: {last_message}"
        return JSONResponse(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
            }
        )

    return app


@dataclass
class MockServer:
    base_url: str
    state: MockServerState


@contextmanager
def running_mock_inference_server() -> Iterator[MockServer]:
    """Run the mock inference server on a free loopback port until the block exits."""
    state = MockServerState()
    port = free_port()
    config = uvicorn.Config(_mock_app(state), host=HOST, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            pytest.fail("Mock inference server did not start.")
        time.sleep(0.02)
    try:
        yield MockServer(f"http://{HOST}:{port}/v1", state)
    finally:
        server.should_exit = True
        thread.join(timeout=10)
