"""Publication of engineers' accuracy ratings to Phoenix as human span annotations.

PostgreSQL is the authoritative store of ratings; Phoenix receives a copy so
that human judgments appear on the investigation's trace next to automated
evaluations. A rating is published right after it is saved, in a separate
transaction, so publication can never undo or block the save.

Each rating becomes a ``HUMAN`` annotation named ``engineer_accuracy`` on the
``investigation_attempt`` root span of the attempt that completed the
investigation, as stored with its diagnosis. Its label is the rating and its
score ``1``, ``0.5``, or ``0``. The annotation's identifier,
``engineer:<engineer ID>``, makes Phoenix replace that engineer's earlier
annotation on the span, so each engineer has one annotation that follows their
rating, and other engineers' annotations are untouched. Metadata marks the
annotation as engineer feedback and records the feedback's data origin, so
demo and synthetic ratings can be told apart from others.

Publication sends the rating stored when it runs, not the one the request
saved, while it holds the feedback row's lock. Saves and publications of the
same engineer's rating therefore take turns, and the last successful
publication always sends the latest stored rating, however requests overlap.

The call to Phoenix, from looking up its host name to reading its answer, is
abandoned after ``PUBLICATION_TIMEOUT_SECONDS`` in total; a host name lookup
still running then finishes in the background without delaying the save or
holding the feedback row. The deadline does not cover the database work around
the call. A publication succeeds only when Phoenix answers within it with
``200`` and the ID of the one annotation sent. Only then are
``published_rating`` and ``published_at`` updated.

Publication is best effort: a missing span, an unconfigured, unavailable, or
slow Phoenix, or any error is logged and recorded on the feedback row for
operators (``publication_status`` and related columns), never retried, and
never shown to engineers. The row records the last outcome that could be
recorded, not Phoenix's current state: a request that times out may still be
applied by Phoenix after a later, successful one, leaving the older rating
there while the row shows the later success. Annotations hold no free text, so
no content is sent.
"""

import asyncio
import logging
import os
import uuid
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit

import httpx2
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agentic_technical_intelligence.investigations.models import DiagnosisRecord, FeedbackRecord

logger = logging.getLogger(__name__)

PHOENIX_BASE_URL_ENV_VAR = "PHOENIX_BASE_URL"
ANNOTATION_NAME = "engineer_accuracy"
# The total time a publication may wait for Phoenix, which bounds how long a save request waits
# for it and how long the feedback row stays locked.
PUBLICATION_TIMEOUT_SECONDS = 3.0
SCORES = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


class PublicationStatus(StrEnum):
    """The outcome of the last attempt to publish a rating."""

    PUBLISHED = "published"
    # Phoenix was configured but did not acknowledge the annotation in time.
    FAILED = "failed"
    # The investigation has no stored span to annotate, for example because tracing was disabled.
    NO_TRACE = "no_trace"
    # No Phoenix URL is configured.
    DISABLED = "disabled"


class FeedbackPublisher:
    """Publishes ratings to the Phoenix at ``base_url``, or records that publication is disabled.

    Args:
        base_url: The Phoenix base URL, such as ``http://127.0.0.1:6006``; ``None`` disables
            publication.
        transport: The HTTP transport; for tests.
    """

    def __init__(
        self, base_url: str | None, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        self._base_url = base_url
        self._transport = transport

    def publish(self, session: Session, feedback_id: uuid.UUID) -> PublicationStatus | None:
        """Publish a stored rating and record the outcome on its feedback row.

        Runs and commits its own transaction on ``session``, which must have no
        transaction in progress. Never raises: a failure to publish is recorded,
        and a failure to record it is logged.

        Args:
            session: A database session.
            feedback_id: The saved feedback.

        Returns:
            The recorded outcome, or ``None`` if it could not be recorded.
        """
        try:
            return self._publish(session, feedback_id)
        except Exception as exc:
            session.rollback()
            logger.error(
                "Feedback publication not recorded: feedback_id=%s error=%s",
                feedback_id,
                type(exc).__name__,
            )
            return None

    def _publish(self, session: Session, feedback_id: uuid.UUID) -> PublicationStatus:
        # The lock makes saves and publications of this rating take turns; see the module docs.
        feedback = session.scalars(
            select(FeedbackRecord)
            .where(FeedbackRecord.id == feedback_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).one()
        span_id = session.scalar(
            select(DiagnosisRecord.span_id).where(
                DiagnosisRecord.investigation_id == feedback.investigation_id
            )
        )
        error = None
        if self._base_url is None:
            status = PublicationStatus.DISABLED
        elif span_id is None:
            status = PublicationStatus.NO_TRACE
        else:
            error = self._send(self._base_url, annotation(feedback, span_id))
            status = PublicationStatus.FAILED if error else PublicationStatus.PUBLISHED
        feedback.publication_status = status.value
        feedback.publication_error = error
        if status == PublicationStatus.PUBLISHED:
            feedback.published_rating = feedback.rating
            feedback.published_at = func.now()
        session.commit()
        _log_outcome(feedback, status, error, span_id)
        return status

    def _send(self, base_url: str, data: dict[str, Any]) -> str | None:
        """Send one annotation, within ``PUBLICATION_TIMEOUT_SECONDS`` in total.

        Runs on a new event loop, since the publication runs on a request thread
        without one. Unlike ``asyncio.run``, which waits for the loop's executor
        to finish, closing the loop leaves work the deadline abandoned, such as a
        slow host name lookup, to finish in the background, so it cannot delay
        the return or keep the feedback row locked.

        Returns:
            ``None`` once Phoenix acknowledges the annotation, otherwise a short error code.
        """
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self._send_within_deadline(base_url, data))
        finally:
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    async def _send_within_deadline(self, base_url: str, data: dict[str, Any]) -> str | None:
        # HTTP client timeouts bound each network operation; this bounds the whole request,
        # including a response that keeps arriving slowly, while the feedback row is locked.
        try:
            async with (
                asyncio.timeout(PUBLICATION_TIMEOUT_SECONDS),
                httpx2.AsyncClient(
                    base_url=base_url,
                    timeout=PUBLICATION_TIMEOUT_SECONDS,
                    follow_redirects=False,
                    trust_env=False,
                    transport=self._transport,
                ) as client,
            ):
                response = await client.post(
                    "/v1/span_annotations", params={"sync": "true"}, json={"data": [data]}
                )
        except (TimeoutError, httpx2.TimeoutException):
            return "timeout"
        except httpx2.HTTPError:
            return "connection"
        if response.status_code != 200:
            return f"http_{response.status_code}"
        return None if _acknowledged(response) else "invalid_response"


def _acknowledged(response: httpx2.Response) -> bool:
    """Whether Phoenix's response names the one annotation sent by its ID."""
    try:
        body = response.json()
    except ValueError:
        return False
    items = body.get("data") if isinstance(body, dict) else None
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        return False
    annotation_id = items[0].get("id")
    return isinstance(annotation_id, str) and bool(annotation_id.strip())


def annotation(feedback: FeedbackRecord, span_id: str) -> dict[str, Any]:
    """Return the Phoenix annotation of a rating on a span.

    Args:
        feedback: The stored feedback.
        span_id: The hex ID of the span to annotate.

    Returns:
        The annotation, in Phoenix's span annotation format.
    """
    return {
        "span_id": span_id,
        "name": ANNOTATION_NAME,
        "annotator_kind": "HUMAN",
        "identifier": f"engineer:{feedback.engineer_id}",
        "result": {"label": feedback.rating, "score": SCORES[feedback.rating]},
        "metadata": {
            "source": "engineer_feedback",
            "data_origin": feedback.data_origin,
            "feedback_id": str(feedback.id),
            "investigation_id": str(feedback.investigation_id),
        },
    }


def _log_outcome(
    feedback: FeedbackRecord, status: PublicationStatus, error: str | None, span_id: str | None
) -> None:
    message = (
        "Feedback publication %s: feedback_id=%s investigation_id=%s engineer_id=%s rating=%s"
        " span_id=%s error=%s"
    )
    level = logging.WARNING if status == PublicationStatus.FAILED else logging.INFO
    logger.log(
        level,
        message,
        status.value,
        feedback.id,
        feedback.investigation_id,
        feedback.engineer_id,
        feedback.rating,
        span_id,
        error,
    )


def get_feedback_publisher() -> FeedbackPublisher:
    """Return the publisher configured by ``PHOENIX_BASE_URL``.

    Returns:
        A publisher for the configured Phoenix, or one that records publication
        as disabled if the variable is unset or empty.

    Raises:
        ValueError: If the variable is not an absolute http or https URL without credentials.
    """
    raw = os.environ.get(PHOENIX_BASE_URL_ENV_VAR, "").strip()
    if not raw:
        return FeedbackPublisher(None)
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{PHOENIX_BASE_URL_ENV_VAR} must be an absolute http or https URL.")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{PHOENIX_BASE_URL_ENV_VAR} must not contain credentials.")
    return FeedbackPublisher(raw.rstrip("/"))
