import io
import logging
import logging.config
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from uvicorn.config import LOGGING_CONFIG

from agentic_technical_intelligence.access_log import (
    UVICORN_ACCESS_LOGGER,
    QueryRedactionFilter,
    install_access_log_redaction,
)
from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.logging_config import (
    APP_LOGGER_NAME,
    LOG_FORMAT,
    configure_logging,
)

MANAGED_LOGGERS = ("", APP_LOGGER_NAME, "uvicorn", "uvicorn.error", UVICORN_ACCESS_LOGGER)


@pytest.fixture(autouse=True)
def isolated_logging() -> Iterator[None]:
    """Start each test with unconfigured loggers, as in a new process, and restore them after."""
    loggers = [logging.getLogger(name) for name in MANAGED_LOGGERS]
    saved = [(logger, logger.handlers[:], logger.level, logger.propagate) for logger in loggers]
    for logger in loggers:
        logger.handlers.clear()
        logger.setLevel(logging.NOTSET)
        logger.propagate = True
    try:
        yield
    finally:
        for logger, handlers, level, propagate in saved:
            logger.handlers[:] = handlers
            logger.setLevel(level)
            logger.propagate = propagate


def _remove_pytest_root_handlers() -> None:
    # pytest attaches its capture handlers to the root logger when the test body starts.
    logging.getLogger().handlers.clear()


def _shared_format(handlers: list[logging.Handler]) -> list[str | None]:
    return [handler.formatter._fmt if handler.formatter else None for handler in handlers]


def test_configure_logging_adds_one_handler_each_for_root_and_application() -> None:
    _remove_pytest_root_handlers()

    configure_logging()
    configure_logging()

    app_logger = logging.getLogger(APP_LOGGER_NAME)
    assert _shared_format(logging.getLogger().handlers) == [LOG_FORMAT]
    assert _shared_format(app_logger.handlers) == [LOG_FORMAT]
    assert app_logger.propagate is False


def test_application_info_is_logged_once_and_library_info_is_not(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _remove_pytest_root_handlers()
    configure_logging()
    configure_logging()

    logging.getLogger(f"{APP_LOGGER_NAME}.investigations.api").info("Investigation created: id=1")
    logging.getLogger("httpx2").info("HTTP Request: GET https://idp.example.test/")
    logging.getLogger("httpx2").warning("Library warning")

    stderr = capsys.readouterr().err
    assert (
        stderr.count(f"INFO [{APP_LOGGER_NAME}.investigations.api] Investigation created: id=1")
        == 1
    )
    assert "HTTP Request" not in stderr
    assert stderr.count("WARNING [httpx2] Library warning") == 1


def test_existing_warning_root_handler_does_not_suppress_or_duplicate_application_logs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _remove_pytest_root_handlers()
    existing_output = io.StringIO()
    existing = logging.StreamHandler(existing_output)
    existing.setLevel(logging.WARNING)
    existing.setFormatter(logging.Formatter("existing %(levelname)s %(message)s"))
    logging.getLogger().addHandler(existing)

    configure_logging()
    app_logger = logging.getLogger(f"{APP_LOGGER_NAME}.identity.api")
    app_logger.info("Engineer logged in: engineer_id=1")
    app_logger.warning("Login failed: reason=invalid")
    logging.getLogger("httpx2").warning("Library warning")

    stderr = capsys.readouterr().err
    assert stderr.count(f"INFO [{APP_LOGGER_NAME}.identity.api] Engineer logged in") == 1
    assert stderr.count(f"WARNING [{APP_LOGGER_NAME}.identity.api] Login failed") == 1
    # The existing handler is kept for other libraries and receives no application records.
    assert logging.getLogger().handlers == [existing]
    assert existing_output.getvalue() == "existing WARNING Library warning\n"
    assert "Library warning" not in stderr


def test_uvicorn_logging_and_redaction_are_unchanged(capsys: pytest.CaptureFixture[str]) -> None:
    _remove_pytest_root_handlers()
    logging.config.dictConfig(LOGGING_CONFIG)  # What Uvicorn applies before it starts the app.
    install_access_log_redaction()
    access_logger = logging.getLogger(UVICORN_ACCESS_LOGGER)
    uvicorn_handlers = {
        name: logging.getLogger(name).handlers[:] for name in ("uvicorn", UVICORN_ACCESS_LOGGER)
    }

    configure_logging()
    access_logger.info(
        '%s - "%s %s HTTP/%s" %d',
        "127.0.0.1:5000",
        "GET",
        "/auth/callback?code=secret-code",
        "1.1",
        401,
    )

    for name, handlers in uvicorn_handlers.items():
        assert logging.getLogger(name).handlers == handlers
    assert any(isinstance(f, QueryRedactionFilter) for f in access_logger.filters)
    output = "".join(capsys.readouterr())
    assert output.count("/auth/callback?[redacted]") == 1
    assert "secret-code" not in output


def test_api_configures_logging_when_started(capsys: pytest.CaptureFixture[str]) -> None:
    _remove_pytest_root_handlers()
    with TestClient(app):
        pass
    with TestClient(app):
        pass

    assert len(logging.getLogger().handlers) == 1
    assert len(logging.getLogger(APP_LOGGER_NAME).handlers) == 1
    stderr = capsys.readouterr().err
    assert stderr.count(f"INFO [{APP_LOGGER_NAME}.api.main] API started.") == 2
