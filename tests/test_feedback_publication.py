import socket
import threading
import time
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import httpx2
import pytest

from agentic_technical_intelligence.investigations import feedback_publication
from agentic_technical_intelligence.investigations.feedback_publication import (
    PHOENIX_BASE_URL_ENV_VAR,
    FeedbackPublisher,
    annotation,
    get_feedback_publisher,
)
from agentic_technical_intelligence.investigations.models import FeedbackRecord

SPAN_ID = "0123456789abcdef"


def _feedback(rating: str = "partially_correct") -> FeedbackRecord:
    return FeedbackRecord(
        id=uuid.UUID("00000000-0000-0000-0000-0000000000f1"),
        investigation_id=uuid.UUID("00000000-0000-0000-0000-0000000000a1"),
        engineer_id=uuid.UUID("00000000-0000-0000-0000-0000000000e1"),
        customer_id=uuid.uuid4(),
        rating=rating,
        data_origin="synthetic",
    )


def test_annotation_is_a_human_rating_identified_by_its_engineer() -> None:
    assert annotation(_feedback(), SPAN_ID) == {
        "span_id": SPAN_ID,
        "name": "engineer_accuracy",
        "annotator_kind": "HUMAN",
        "identifier": "engineer:00000000-0000-0000-0000-0000000000e1",
        "result": {"label": "partially_correct", "score": 0.5},
        "metadata": {
            "source": "engineer_feedback",
            "data_origin": "synthetic",
            "feedback_id": "00000000-0000-0000-0000-0000000000f1",
            "investigation_id": "00000000-0000-0000-0000-0000000000a1",
        },
    }


@pytest.mark.parametrize(("rating", "score"), [("correct", 1.0), ("incorrect", 0.0)])
def test_annotation_scores_each_rating(rating: str, score: float) -> None:
    assert annotation(_feedback(rating), SPAN_ID)["result"] == {"label": rating, "score": score}


def _send(handler: Callable[[httpx2.Request], httpx2.Response]) -> str | None:
    publisher = FeedbackPublisher("http://phoenix.test:6006", httpx2.MockTransport(handler))
    return publisher._send("http://phoenix.test:6006", annotation(_feedback(), SPAN_ID))


def test_send_posts_one_annotation_synchronously() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json={"data": [{"id": "1"}]})

    assert _send(handler) is None
    [request] = requests
    assert request.method == "POST"
    assert str(request.url) == "http://phoenix.test:6006/v1/span_annotations?sync=true"
    assert request.read() and b'"engineer_accuracy"' in request.content


@pytest.mark.parametrize(
    ("handler", "error"),
    [
        (lambda _request: httpx2.Response(404, json={"detail": "Span not found"}), "http_404"),
        (lambda _request: httpx2.Response(202, json={"data": [{"id": "1"}]}), "http_202"),
        (lambda _request: httpx2.Response(204), "http_204"),
        (lambda _request: httpx2.Response(500), "http_500"),
        (lambda _request: httpx2.Response(307, headers={"Location": "/elsewhere"}), "http_307"),
    ],
    ids=["missing-span", "accepted-not-synchronous", "no-content", "server-error", "redirect"],
)
def test_send_reports_unsuccessful_responses(
    handler: Callable[[httpx2.Request], httpx2.Response], error: str
) -> None:
    assert _send(handler) == error


@pytest.mark.parametrize(
    ("exception", "error"),
    [(httpx2.ReadTimeout, "timeout"), (httpx2.ConnectError, "connection")],
)
def test_send_reports_transport_failures(
    exception: type[httpx2.TransportError], error: str
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise exception("failed", request=request)

    assert _send(handler) == error


def test_publication_is_disabled_without_a_phoenix_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PHOENIX_BASE_URL_ENV_VAR, "  ")

    assert get_feedback_publisher()._base_url is None


def test_phoenix_url_loses_its_trailing_slash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PHOENIX_BASE_URL_ENV_VAR, "http://127.0.0.1:6006/")

    assert get_feedback_publisher()._base_url == "http://127.0.0.1:6006"


@pytest.mark.parametrize(
    "url", ["127.0.0.1:6006", "ftp://phoenix.test", "http://user:secret@phoenix.test:6006"]
)
def test_invalid_phoenix_url_is_rejected(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv(PHOENIX_BASE_URL_ENV_VAR, url)

    with pytest.raises(ValueError, match=PHOENIX_BASE_URL_ENV_VAR):
        get_feedback_publisher()


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(200, json={"data": []}),
        httpx2.Response(200, json={"data": [{"id": "1"}, {"id": "2"}]}),
        httpx2.Response(200, json={"data": [{}]}),
        httpx2.Response(200, json={"data": [{"id": ""}]}),
        httpx2.Response(200, json={"data": [{"id": 1}]}),
        httpx2.Response(200, json={"data": ["1"]}),
        httpx2.Response(200, json={"data": {"id": "1"}}),
        httpx2.Response(200, json=[{"id": "1"}]),
        httpx2.Response(200, json={}),
        httpx2.Response(200, text="OK"),
        httpx2.Response(200),
    ],
    ids=[
        "no-annotation",
        "two-annotations",
        "no-id",
        "empty-id",
        "numeric-id",
        "bare-id",
        "object-data",
        "list-body",
        "no-data",
        "not-json",
        "empty-body",
    ],
)
def test_success_without_an_acknowledged_annotation_is_not_publication(
    response: httpx2.Response,
) -> None:
    assert _send(lambda _request: response) == "invalid_response"


def _read_request(connection: socket.socket) -> None:
    """Read a whole HTTP request, so closing the connection afterwards does not reset it."""
    received = b""
    while b"\r\n\r\n" not in received:
        received += connection.recv(65536)
    head, body = received.split(b"\r\n\r\n", 1)
    length = next(
        int(line.split(b":", 1)[1])
        for line in head.split(b"\r\n")
        if line.lower().startswith(b"content-length:")
    )
    while len(body) < length:
        body += connection.recv(65536)


@contextmanager
def _slow_phoenix(headers_after: float, body: bytes, byte_interval: float) -> Generator[str]:
    """Serve one response whose headers and body bytes arrive slowly, each within the timeout."""
    server = socket.create_server(("127.0.0.1", 0))
    stop = threading.Event()

    def serve() -> None:
        connection, _ = server.accept()
        with connection:
            _read_request(connection)
            if stop.wait(headers_after):
                return
            connection.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
            )
            for index in range(len(body)):
                if stop.wait(byte_interval):
                    return
                try:
                    connection.sendall(body[index : index + 1])
                except OSError:
                    return

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.getsockname()[1]}"
    finally:
        stop.set()
        server.close()
        thread.join(5)


@pytest.mark.parametrize(
    ("headers_after", "byte_interval"),
    [(0.0, 0.05), (0.15, 0.05)],
    ids=["slow-body", "slow-headers-and-body"],
)
def test_publication_stops_at_its_total_deadline_while_phoenix_keeps_sending(
    monkeypatch: pytest.MonkeyPatch, headers_after: float, byte_interval: float
) -> None:
    deadline = 0.3
    monkeypatch.setattr(feedback_publication, "PUBLICATION_TIMEOUT_SECONDS", deadline)
    # A valid acknowledgement, sent one byte at a time: about 1.2 seconds in all, while no single
    # wait for data exceeds the timeout.
    body = b'{"data": [{"id": "annotation-1"}]}'
    with _slow_phoenix(headers_after, body, byte_interval) as url:
        started = time.monotonic()
        error = FeedbackPublisher(url)._send(url, annotation(_feedback(), SPAN_ID))
        elapsed = time.monotonic() - started

    assert error == "timeout"
    assert elapsed < deadline + 0.2


def test_publication_within_its_deadline_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(feedback_publication, "PUBLICATION_TIMEOUT_SECONDS", 2.0)
    body = b'{"data": [{"id": "annotation-1"}]}'
    with _slow_phoenix(0.0, body, 0.001) as url:
        assert FeedbackPublisher(url)._send(url, annotation(_feedback(), SPAN_ID)) is None


def test_publication_stops_at_its_total_deadline_while_the_host_name_resolves(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    deadline = 0.15
    monkeypatch.setattr(feedback_publication, "PUBLICATION_TIMEOUT_SECONDS", deadline)
    resolve = socket.getaddrinfo
    lookup_started, lookup_finished = threading.Event(), threading.Event()

    def slow_getaddrinfo(*args: Any, **kwargs: Any) -> Any:
        lookup_started.set()
        try:
            threading.Event().wait(0.8)  # A lookup that outlasts the deadline.
            return resolve(*args, **kwargs)
        finally:
            lookup_finished.set()

    monkeypatch.setattr(socket, "getaddrinfo", slow_getaddrinfo)
    # A host name, not an IP address, so the client must look it up before connecting.
    url = "http://localhost:9"

    started = time.monotonic()
    error = FeedbackPublisher(url)._send(url, annotation(_feedback(), SPAN_ID))
    elapsed = time.monotonic() - started

    assert lookup_started.is_set()
    assert error == "timeout"
    assert elapsed < deadline + 0.2
    # The abandoned lookup finishes in the background, without errors.
    assert lookup_finished.wait(5)
    assert [record for record in caplog.records if record.levelname == "ERROR"] == []
