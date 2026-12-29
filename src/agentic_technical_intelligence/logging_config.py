"""Logging configuration shared by the API, worker, and MCP server processes."""

import logging

APP_LOGGER_NAME = "agentic_technical_intelligence"
LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


class _SharedHandler(logging.StreamHandler):
    """A stderr handler in the shared format, recognizable so it is added only once."""

    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(logging.Formatter(LOG_FORMAT))


def _add_shared_handler(logger: logging.Logger) -> None:
    if not any(isinstance(handler, _SharedHandler) for handler in logger.handlers):
        logger.addHandler(_SharedHandler())


def configure_logging() -> None:
    """Send log records to stderr in the shared format.

    This application's loggers log at INFO and above through their own handler
    and do not propagate to the root logger. So their records are written
    exactly once, whatever handlers or thresholds the root logger already has.

    Other libraries log through the root logger. If it has no handler yet, a
    shared-format handler is added and the root logger logs warnings and errors
    only, so library request details stay out of the logs. Existing root
    handlers are kept unchanged.

    Uvicorn's loggers keep the handlers and filters Uvicorn configures,
    including access-log redaction. Calling this again adds no handler.
    """
    root = logging.getLogger()
    if not root.handlers:
        _add_shared_handler(root)
        root.setLevel(logging.WARNING)
    app_logger = logging.getLogger(APP_LOGGER_NAME)
    app_logger.setLevel(logging.INFO)
    _add_shared_handler(app_logger)
    app_logger.propagate = False
