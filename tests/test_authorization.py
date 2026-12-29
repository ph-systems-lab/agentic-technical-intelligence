import logging
import uuid
from typing import cast

import pytest
from sqlalchemy.orm import Session

from agentic_technical_intelligence.identity import authorization
from agentic_technical_intelligence.identity.authorization import (
    CustomerAccessDeniedError,
    require_customer_access,
)

ENGINEER_ID = uuid.UUID("00000000-0000-0000-0000-00000000e001")
CUSTOMER_ID = uuid.UUID("00000000-0000-0000-0000-00000000c001")


class _UnusedSession:
    """Fails the test if the check reaches the database."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"Database session was used unexpectedly: {name}")


UNUSED_SESSION = cast(Session, _UnusedSession())


def _stub_access(monkeypatch: pytest.MonkeyPatch, *, allowed: bool) -> list[tuple]:
    calls: list[tuple] = []

    def has_customer_access(
        session: Session, engineer_id: uuid.UUID, customer_id: uuid.UUID
    ) -> bool:
        calls.append((engineer_id, customer_id))
        return allowed

    monkeypatch.setattr(authorization, "has_customer_access", has_customer_access)
    return calls


def test_unknown_customer_is_denied_without_database_access(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        caplog.at_level(logging.WARNING, logger="agentic_technical_intelligence"),
        pytest.raises(CustomerAccessDeniedError),
    ):
        require_customer_access(UNUSED_SESSION, ENGINEER_ID, None)

    assert f"Customer access denied: engineer_id={ENGINEER_ID} customer_id=None" in caplog.text


def test_denied_access_raises_and_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = _stub_access(monkeypatch, allowed=False)

    with (
        caplog.at_level(logging.WARNING, logger="agentic_technical_intelligence"),
        pytest.raises(CustomerAccessDeniedError),
    ):
        require_customer_access(UNUSED_SESSION, ENGINEER_ID, CUSTOMER_ID)

    assert calls == [(ENGINEER_ID, CUSTOMER_ID)]
    assert f"engineer_id={ENGINEER_ID} customer_id={CUSTOMER_ID}" in caplog.text


def test_granted_access_returns_without_logging(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = _stub_access(monkeypatch, allowed=True)

    with caplog.at_level(logging.WARNING, logger="agentic_technical_intelligence"):
        require_customer_access(UNUSED_SESSION, ENGINEER_ID, CUSTOMER_ID)

    assert calls == [(ENGINEER_ID, CUSTOMER_ID)]
    assert caplog.text == ""
