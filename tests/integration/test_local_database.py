"""PostgreSQL tests of the development scripts' local database guard."""

from collections.abc import Iterator

import pytest
from debug_investigation import (
    DEBUG_ENGINEER_ID,
    delete_debug_data,
    queue_debug_investigation,
)
from local_database import LocalDatabaseRefusedError, enforce_local_database
from seed_api_authentication import seed_api_authentication_data
from sqlalchemy import URL, Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.identity.models import Engineer
from agentic_technical_intelligence.investigations.models import Investigation

pytestmark = pytest.mark.integration


@pytest.fixture
def failover_engine(migrated_database_url: URL) -> Iterator[Engine]:
    """Return an engine for the database whose URL lists two local hosts with ports."""
    host, port = migrated_database_url.host, migrated_database_url.port or 5432
    if not host or host.startswith("/"):
        pytest.skip("needs PostgreSQL over TCP to list hosts with ports")
    url = migrated_database_url.set(host=None, port=None).update_query_dict(
        {"host": [f"{host}:{port}", f"127.0.0.1:{port}"]}
    )
    engine = create_engine(url)
    try:
        yield engine
    finally:
        engine.dispose()


def test_scripts_write_through_an_all_local_failover_list(failover_engine: Engine) -> None:
    session_factory = sessionmaker(bind=failover_engine, expire_on_commit=False)

    enforce_local_database(failover_engine)
    investigation_id, _ = queue_debug_investigation(session_factory)

    assert seed_api_authentication_data(session_factory)
    with session_factory() as session:
        assert session.get(Investigation, investigation_id) is not None


def test_cleanup_refuses_a_checkpoint_connection_libpq_reads_differently(
    failover_engine: Engine,
) -> None:
    session_factory: sessionmaker[Session] = sessionmaker(
        bind=failover_engine, expire_on_commit=False
    )
    investigation_id, _ = queue_debug_investigation(session_factory)

    # libpq reads the checkpoint string's last host as "127.0.0.1:<port>", not a local address.
    with pytest.raises(LocalDatabaseRefusedError, match="127.0.0.1:"):
        delete_debug_data(session_factory)

    with session_factory() as session:
        assert session.get(Investigation, investigation_id) is not None
        assert session.get(Engineer, DEBUG_ENGINEER_ID) is not None
