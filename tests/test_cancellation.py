import asyncio
import threading
import time

import pytest

from agentic_technical_intelligence.investigations.cancellation import (
    Cancellation,
    InvestigationCanceledError,
    run_until_canceled,
)


async def _answer() -> str:
    return "answer"


def test_cancellation_reports_the_first_requested_reason() -> None:
    cancellation = Cancellation({"lease lost": lambda: False, "worker shutdown": lambda: True})

    assert cancellation.reason() == "worker shutdown"
    with pytest.raises(InvestigationCanceledError) as raised:
        cancellation.raise_if_canceled()
    assert raised.value.reason == "worker shutdown"


def test_default_cancellation_is_never_requested() -> None:
    Cancellation().raise_if_canceled()

    assert Cancellation().reason() is None


def test_request_runs_to_completion_without_cancellation() -> None:
    assert run_until_canceled(_answer, Cancellation()) == "answer"


def test_request_is_not_started_after_cancellation() -> None:
    started = threading.Event()

    async def request() -> str:
        started.set()
        return "answer"

    with pytest.raises(InvestigationCanceledError):
        run_until_canceled(request, Cancellation({"worker shutdown": lambda: True}))

    assert not started.is_set()


def test_cancellation_cancels_the_active_request_and_waits_for_its_cleanup() -> None:
    started, cleaned_up = threading.Event(), threading.Event()

    async def request() -> str:
        started.set()
        try:
            await asyncio.sleep(3600)
        finally:
            cleaned_up.set()
        return "answer"

    began = time.monotonic()
    with pytest.raises(InvestigationCanceledError, match="lease lost"):
        run_until_canceled(request, Cancellation({"lease lost": started.is_set}))

    assert cleaned_up.is_set()
    assert time.monotonic() - began < 2


def test_request_exceeding_its_timeout_raises_timeout() -> None:
    async def request() -> str:
        await asyncio.sleep(3600)
        return "answer"

    with pytest.raises(TimeoutError):
        run_until_canceled(request, Cancellation(), timeout_seconds=0.1)


def test_request_errors_propagate() -> None:
    async def request() -> str:
        raise ValueError("failed")

    with pytest.raises(ValueError, match="failed"):
        run_until_canceled(request, Cancellation())
