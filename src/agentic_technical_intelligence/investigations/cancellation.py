"""Cooperative cancellation of a running investigation job.

A job's execution stops when its worker is shutting down or loses the job's
lease. The workflow checks for cancellation before each step, and awaits
inference requests and MCP tool calls with ``run_until_canceled``, which
cancels the awaiting task as soon as cancellation is requested. Canceling an
inference request closes its connection, so the inference server aborts
generation and releases the request's resources.

Cancellation never completes or fails the job: the job keeps its lease without
renewal and is recovered from its last checkpoint once the lease expires, or is
left to the worker that already reclaimed it. Lease fencing therefore applies
unchanged.
"""

import asyncio
from collections.abc import Callable, Coroutine, Mapping
from typing import Any

# How often an awaited request checks for cancellation.
CANCELLATION_CHECK_SECONDS = 0.1


class InvestigationCanceledError(Exception):
    """Raised when a job's execution stops because cancellation was requested.

    Attributes:
        reason: Why execution was canceled, such as ``worker shutdown``; safe to log.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class Cancellation:
    """Tells a job's execution whether it must stop.

    Each check is a named condition, such as ``worker shutdown``, evaluated
    when cancellation is checked. Checks must be cheap, thread-safe, and must
    not block, because they run between steps and while requests are awaited.

    Args:
        checks: Conditions that cancel execution, by the reason they report.
    """

    def __init__(self, checks: Mapping[str, Callable[[], bool]] | None = None) -> None:
        self._checks = dict(checks or {})

    def reason(self) -> str | None:
        """Return why execution must stop, or ``None`` if it may continue."""
        for reason, requested in self._checks.items():
            if requested():
                return reason
        return None

    def raise_if_canceled(self) -> None:
        """Raise if execution must stop.

        Raises:
            InvestigationCanceledError: If cancellation was requested.
        """
        reason = self.reason()
        if reason is not None:
            raise InvestigationCanceledError(reason)


def run_until_canceled[T](
    request: Callable[[], Coroutine[Any, Any, T]],
    cancellation: Cancellation,
    timeout_seconds: float | None = None,
) -> T:
    """Run an asynchronous request to completion unless cancellation is requested first.

    Cancellation is checked before the request starts and every
    ``CANCELLATION_CHECK_SECONDS`` while it runs. When it is requested, the
    request's task is canceled and awaited, so its connections are closed
    before this function raises.

    Args:
        request: Creates the coroutine to run.
        cancellation: Stops the request when cancellation is requested.
        timeout_seconds: The longest the request may run, if bounded.

    Returns:
        The request's result.

    Raises:
        InvestigationCanceledError: If cancellation was requested.
        TimeoutError: If the request did not finish within ``timeout_seconds``.
    """
    cancellation.raise_if_canceled()
    return asyncio.run(_run_until_canceled(request, cancellation, timeout_seconds))


async def _run_until_canceled[T](
    request: Callable[[], Coroutine[Any, Any, T]],
    cancellation: Cancellation,
    timeout_seconds: float | None,
) -> T:
    task = asyncio.create_task(_bounded(request(), timeout_seconds))
    while True:
        done, _ = await asyncio.wait({task}, timeout=CANCELLATION_CHECK_SECONDS)
        if done:
            return task.result()
        reason = cancellation.reason()
        if reason is not None:
            task.cancel()
            # The request's own error, if it finished meanwhile, no longer matters.
            await asyncio.gather(task, return_exceptions=True)
            raise InvestigationCanceledError(reason)


async def _bounded[T](coroutine: Coroutine[Any, Any, T], timeout_seconds: float | None) -> T:
    async with asyncio.timeout(timeout_seconds):
        return await coroutine
