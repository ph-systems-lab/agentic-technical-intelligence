import logging
import uuid
from collections.abc import Iterator
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import URL, Engine, create_engine, pool, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.database import get_engine, get_session_factory
from agentic_technical_intelligence.identity.dependencies import require_engineer
from agentic_technical_intelligence.identity.sessions import AuthenticatedEngineer

from .access_helpers import grant_customer_access

pytestmark = pytest.mark.integration

# Authentication is covered by test_auth.py; these tests focus on investigation persistence.
ENGINEER = AuthenticatedEngineer(
    id=uuid.UUID("00000000-0000-0000-0000-00000000e001"), email=None, display_name=None
)
PAYLOAD = {
    "customer_reference": "CUST-1001",
    "problem_description": "Nightly CSV import fails with a schema mismatch error.",
}


def _start_app(database_url: URL) -> tuple[TestClient, Engine]:
    """Start a client whose requests use ``database_url``, like a fresh application process."""
    engine = create_engine(database_url, poolclass=pool.NullPool)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    def override_session() -> Iterator[Session]:
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[require_engineer] = lambda: ENGINEER
    grant_customer_access(session_factory, ENGINEER.id, PAYLOAD["customer_reference"])
    return TestClient(app), engine


@pytest.fixture
def client(migrated_database_url: URL) -> Iterator[TestClient]:
    test_client, engine = _start_app(migrated_database_url)
    try:
        yield test_client
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_create_investigation_returns_pending_investigation(client: TestClient) -> None:
    response = client.post("/investigations", json=PAYLOAD)

    assert response.status_code == 201
    body = response.json()
    assert body["customer_reference"] == PAYLOAD["customer_reference"]
    assert uuid.UUID(body["customer_id"])
    assert body["problem_description"] == PAYLOAD["problem_description"]
    assert body["status"] == "pending"
    investigation_id = uuid.UUID(body["id"])
    assert response.headers["Location"].endswith(f"/investigations/{investigation_id}")
    created_at = datetime.fromisoformat(body["created_at"])
    assert created_at.tzinfo is not None
    assert datetime.fromisoformat(body["updated_at"]) == created_at
    assert body["customer_access_verified_at"] is None


def test_create_investigation_trims_surrounding_whitespace(client: TestClient) -> None:
    response = client.post(
        "/investigations",
        json={"customer_reference": "  CUST-1001 ", "problem_description": "\n Imports fail. \n"},
    )

    assert response.status_code == 201
    assert response.json()["customer_reference"] == "CUST-1001"
    assert response.json()["problem_description"] == "Imports fail."


def test_created_investigation_can_be_retrieved_by_id(client: TestClient) -> None:
    created = client.post("/investigations", json=PAYLOAD).json()

    response = client.get(f"/investigations/{created['id']}")

    assert response.status_code == 200
    assert response.json() == created


def test_create_investigation_logs_without_problem_description(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        created = client.post("/investigations", json=PAYLOAD).json()

    messages = [record.getMessage() for record in caplog.records]
    expected_prefix = (
        f"Investigation created: investigation_id={created['id']} "
        f"customer_id={created['customer_id']} customer_reference=CUST-1001 status=pending job_id="
    )
    assert any(message.startswith(expected_prefix) for message in messages)
    assert not any(PAYLOAD["problem_description"] in message for message in messages)


def test_get_unknown_investigation_returns_not_found(client: TestClient) -> None:
    response = client.get(f"/investigations/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Investigation not found."}


def test_investigation_persists_across_application_restart(migrated_database_url: URL) -> None:
    first_client, first_engine = _start_app(migrated_database_url)
    try:
        created = first_client.post("/investigations", json=PAYLOAD).json()
    finally:
        app.dependency_overrides.clear()
        first_engine.dispose()

    second_client, second_engine = _start_app(migrated_database_url)
    try:
        response = second_client.get(f"/investigations/{created['id']}")
    finally:
        app.dependency_overrides.clear()
        second_engine.dispose()

    assert response.status_code == 200
    assert response.json() == created


def test_database_rejects_unknown_status(migrated_database_url: URL) -> None:
    engine = create_engine(migrated_database_url, poolclass=pool.NullPool)
    try:
        with pytest.raises(IntegrityError, match="ck_investigations_status"), engine.begin() as c:
            c.execute(
                text(
                    "INSERT INTO investigations.investigations "
                    "(id, customer_reference, problem_description, status) "
                    "VALUES (gen_random_uuid(), 'CUST-1001', 'Imports fail.', 'bogus')"
                )
            )
    finally:
        engine.dispose()


def test_api_uses_configured_database_without_overrides(
    migrated_database_url: URL, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", migrated_database_url.render_as_string(hide_password=False))
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    app.dependency_overrides[require_engineer] = lambda: ENGINEER
    grant_customer_access(get_session_factory(), ENGINEER.id, PAYLOAD["customer_reference"])
    try:
        client = TestClient(app)
        created = client.post("/investigations", json=PAYLOAD)
        retrieved = client.get(f"/investigations/{created.json()['id']}")
    finally:
        app.dependency_overrides.clear()
        get_engine().dispose()
        get_engine.cache_clear()
        get_session_factory.cache_clear()

    assert created.status_code == 201
    assert retrieved.status_code == 200
    assert retrieved.json() == created.json()
