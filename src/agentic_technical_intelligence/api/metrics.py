"""Prometheus metrics served by the API.

``GET /metrics`` serves the API's request metrics, its process metrics, and
the current job and investigation state read from PostgreSQL at each scrape
(see ``investigations.metrics``). Request metrics are labeled by route
template, never by the requested path, so IDs in paths never become labels.
"""

import time

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Histogram, generate_latest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agentic_technical_intelligence.investigations.metrics import InvestigationStateCollector

# The route label of requests that matched no route, such as 404s for arbitrary paths.
UNMATCHED_ROUTE = "unmatched"

# Other request methods are labeled "other", so clients cannot create arbitrary label values.
KNOWN_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})

REQUESTS = Counter(
    "ati_api_requests",
    "HTTP requests answered by the API, by route template and status code.",
    ["method", "route", "status"],
)
REQUEST_SECONDS = Histogram(
    "ati_api_request_duration_seconds",
    "Time until the API starts its response; for event streams, until the stream opens.",
    ["method", "route"],
)

REGISTRY.register(InvestigationStateCollector())

router = APIRouter()


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Serve the API's metrics in the Prometheus text format.

    A synchronous endpoint, so the database read for the job and investigation
    state runs in a worker thread instead of blocking the event loop.

    Returns:
        The metrics.
    """
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


def _route_template(scope: Scope) -> str:
    route = scope.get("route")
    return getattr(route, "path", UNMATCHED_ROUTE)


class RequestMetricsMiddleware:
    """Count and time HTTP requests when their response starts.

    A request whose handler raises before responding is recorded with status
    500, the response the server then sends.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request to the application and record its metrics."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        responded = False

        def record(status: int) -> None:
            method = scope["method"] if scope["method"] in KNOWN_METHODS else "other"
            route = _route_template(scope)
            REQUESTS.labels(method=method, route=route, status=str(status)).inc()
            REQUEST_SECONDS.labels(method=method, route=route).observe(
                time.perf_counter() - started
            )

        async def send_and_record(message: Message) -> None:
            nonlocal responded
            if message["type"] == "http.response.start" and not responded:
                responded = True
                record(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_and_record)
        except Exception:
            if not responded:
                record(500)
            raise
