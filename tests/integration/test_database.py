import pytest
from sqlalchemy import text

from agentic_technical_intelligence.database import get_engine, session_scope

pytestmark = pytest.mark.integration


def test_engine_connects_to_postgresql(database_url: str) -> None:
    with get_engine().connect() as connection:
        version = connection.execute(text("SHOW server_version")).scalar_one()

    assert version


def test_session_scope_executes_queries(database_url: str) -> None:
    with session_scope() as session:
        result = session.execute(text("SELECT 1")).scalar_one()

    assert result == 1
