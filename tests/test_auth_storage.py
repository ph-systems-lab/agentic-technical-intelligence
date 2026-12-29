import logging
import traceback
from typing import cast

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from agentic_technical_intelligence.database import get_engine, get_session_factory
from agentic_technical_intelligence.identity.dependencies import auth_storage

SECRET = "secret-pkce-verifier-value"


class _RecordingSession:
    def __init__(self, rollback_error: Exception | None = None) -> None:
        self.rollbacks = 0
        self.rollback_error = rollback_error

    def rollback(self) -> None:
        self.rollbacks += 1
        if self.rollback_error is not None:
            raise self.rollback_error


def _database_error() -> IntegrityError:
    # Shaped like PostgreSQL's check violation, which echoes the failing row's values.
    return IntegrityError(
        "INSERT INTO identity.login_requests ...",
        {"code_verifier": SECRET},
        Exception(f"DETAIL:  Failing row contains (hash, nonce, {SECRET})."),
    )


def _fail_inside_auth_storage(session: _RecordingSession) -> HTTPException:
    with (
        pytest.raises(HTTPException) as excinfo,
        auth_storage(cast(Session, session), "login request creation"),
    ):
        raise _database_error()
    return excinfo.value


def test_database_error_becomes_generic_unavailable_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = _RecordingSession()

    with caplog.at_level(logging.DEBUG):
        error = _fail_inside_auth_storage(session)

    assert error.status_code == 503
    assert error.detail == "Authentication is temporarily unavailable."
    assert session.rollbacks == 1
    assert (
        "Authentication storage failed: operation=login request creation error=IntegrityError"
        in caplog.text
    )
    assert SECRET not in caplog.text


def test_database_error_is_not_shown_in_traceback() -> None:
    error = _fail_inside_auth_storage(_RecordingSession())

    formatted = "".join(traceback.format_exception(error))

    assert error.__cause__ is None
    assert error.__suppress_context__ is True
    assert SECRET not in formatted
    assert "IntegrityError" not in formatted


def test_rollback_failure_does_not_expose_original_error() -> None:
    session = _RecordingSession(rollback_error=OperationalError("ROLLBACK", None, Exception()))

    error = _fail_inside_auth_storage(session)

    assert error.status_code == 503
    assert SECRET not in "".join(traceback.format_exception(error))


def test_other_errors_pass_through_unchanged() -> None:
    with (
        pytest.raises(ValueError, match="not a database error"),
        auth_storage(cast(Session, _RecordingSession()), "session creation"),
    ):
        raise ValueError("not a database error")


def test_engine_hides_sql_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://ati:unused@127.0.0.1:1/ati")
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    try:
        assert get_engine().hide_parameters is True
    finally:
        get_engine.cache_clear()
        get_session_factory.cache_clear()
