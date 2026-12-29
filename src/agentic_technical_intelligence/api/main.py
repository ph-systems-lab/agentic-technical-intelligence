"""FastAPI application entry point.

Run locally with:

    uv run uvicorn agentic_technical_intelligence.api.main:app --reload
"""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from agentic_technical_intelligence.access_log import install_access_log_redaction
from agentic_technical_intelligence.api.metrics import RequestMetricsMiddleware
from agentic_technical_intelligence.api.metrics import router as metrics_router
from agentic_technical_intelligence.customers.api import router as customers_router
from agentic_technical_intelligence.demo.api import router as demo_router
from agentic_technical_intelligence.demo.config import get_demo_settings
from agentic_technical_intelligence.environment import get_app_environment
from agentic_technical_intelligence.identity.api import router as auth_router
from agentic_technical_intelligence.investigations.api import router as investigations_router
from agentic_technical_intelligence.investigations.feedback_publication import (
    get_feedback_publisher,
)
from agentic_technical_intelligence.logging_config import configure_logging

logger = logging.getLogger(__name__)

# Query strings can carry OIDC authorization codes, credentials, and customer data, so none
# may reach request logs.
install_access_log_redaction()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """Configure application logging when the server starts the application.

    Uvicorn configures its own loggers before it starts the application, so this
    runs after that and leaves them unchanged. The environment and Demo Mode
    settings are checked here, so an API with an unknown ``APP_ENVIRONMENT``, or
    that may not enable Demo Mode, refuses to start. So is the Phoenix URL that
    feedback is published to.

    Yields:
        Nothing; the application serves requests while suspended here.

    Raises:
        ValueError: If the environment, Demo Mode, or Phoenix settings are invalid.
    """
    configure_logging()
    get_app_environment()
    get_demo_settings()
    get_feedback_publisher()
    logger.info("API started.")
    yield


app = FastAPI(title="Agentic Technical Intelligence API", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(customers_router)
app.include_router(demo_router)
app.include_router(investigations_router)
app.include_router(metrics_router)
app.add_middleware(RequestMetricsMiddleware)


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the API process is running.

    This is a liveness check only; it does not check external dependencies.

    Returns:
        A status payload indicating the API is up.
    """
    return {"status": "ok"}
