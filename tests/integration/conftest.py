import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from model_fakes import InvestigatingModel, ScriptedValidator
from sqlalchemy import URL, Engine, create_engine, make_url, pool, text
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.investigations import workflow

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"


@pytest.fixture(scope="session")
def database_url() -> str:
    """Return DATABASE_URL, skipping locally if unset and failing in CI."""
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    message = "DATABASE_URL is not set; integration tests need a PostgreSQL database."
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture
def fresh_database_url(database_url: str) -> Iterator[URL]:
    """Create an empty, uniquely named database and drop it after the test."""
    name = f"ati_test_{uuid4().hex[:12]}"
    admin_engine = create_engine(
        database_url, isolation_level="AUTOCOMMIT", poolclass=pool.NullPool
    )
    with admin_engine.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield make_url(database_url).set(database=name)
    finally:
        with admin_engine.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin_engine.dispose()


@pytest.fixture
def migrated_database_url(fresh_database_url: URL) -> URL:
    """Return a fresh database with all migrations applied."""
    engine = create_engine(fresh_database_url, poolclass=pool.NullPool)
    try:
        # Alembic owns the transaction, as in migrations/env.py, so revisions can use
        # autocommit blocks.
        with engine.connect() as connection:
            config = Config(str(ALEMBIC_INI))
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
    finally:
        engine.dispose()
    return fresh_database_url


@pytest.fixture
def engine(migrated_database_url: URL) -> Iterator[Engine]:
    """Return an engine for a migrated database.

    A lock timeout makes a claim that wrongly waits on a locked job fail instead of hang.
    """
    engine = create_engine(migrated_database_url, connect_args={"options": "-c lock_timeout=5000"})
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a session factory bound to the migrated database."""
    return sessionmaker(bind=engine, expire_on_commit=False)


class FakeMcpTransport:
    """Answers the workflow's tool calls in place of the MCP server."""

    def __init__(self, url: str, lease_token: uuid.UUID, **_options: Any) -> None:
        pass

    def call_tool(
        self, name: str, arguments: dict[str, Any], timeout_seconds: float | None = None
    ) -> dict[str, Any]:
        return {"customer_id": arguments["customer_id"], "reference": "CUST-1001"}


@pytest.fixture(autouse=True)
def mcp_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep workflows from calling a real MCP server.

    Tests of tool execution against the MCP server override this fixture.
    """
    monkeypatch.setattr(workflow, "McpToolTransport", FakeMcpTransport)


@pytest.fixture(autouse=True)
def inference_model(monkeypatch: pytest.MonkeyPatch) -> InvestigatingModel:
    """Answer the workflow's inference requests with a deterministic model.

    It calls ``get_customer`` once and then finishes.
    """
    model = InvestigatingModel()
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: model)
    return model


@pytest.fixture(autouse=True)
def validator(monkeypatch: pytest.MonkeyPatch) -> ScriptedValidator:
    """Accept every candidate diagnosis, recording what the workflow submits.

    Tests that run the real validator against an inference server override this fixture.
    """
    scripted = ScriptedValidator()
    monkeypatch.setattr(workflow, "_default_validator", lambda: scripted)
    return scripted
