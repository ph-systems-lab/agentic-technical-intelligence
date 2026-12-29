import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity.dependencies import require_engineer, require_session
from agentic_technical_intelligence.identity.sessions import (
    AuthenticatedEngineer,
    AuthenticatedSession,
)

VALID_PAYLOAD = {
    "customer_reference": "CUST-1001",
    "problem_description": "API requests return 401 since the key was rotated.",
}


ENGINEER = AuthenticatedEngineer(
    id=uuid.UUID("00000000-0000-0000-0000-00000000e001"), email=None, display_name=None
)


class _UnusedSession:
    """Fails the test if a request that should be rejected reaches the database."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"Database session was used unexpectedly: {name}")


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_session] = _UnusedSession
    app.dependency_overrides[require_engineer] = lambda: ENGINEER
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("payload", "invalid_field"),
    [
        ({"problem_description": "Imports fail."}, "customer_reference"),
        ({"customer_reference": "CUST-1001"}, "problem_description"),
        ({**VALID_PAYLOAD, "customer_reference": ""}, "customer_reference"),
        ({**VALID_PAYLOAD, "customer_reference": "   "}, "customer_reference"),
        ({**VALID_PAYLOAD, "customer_reference": "C" * 101}, "customer_reference"),
        ({**VALID_PAYLOAD, "problem_description": "\n\t "}, "problem_description"),
        ({**VALID_PAYLOAD, "problem_description": "x" * 10_001}, "problem_description"),
        ({**VALID_PAYLOAD, "customer_reference": 1001}, "customer_reference"),
        ({**VALID_PAYLOAD, "status": "completed"}, "status"),
        ({**VALID_PAYLOAD, "customer_id": str(uuid.uuid4())}, "customer_id"),
        ({**VALID_PAYLOAD, "customer_reference": "CUST-\u00001001"}, "customer_reference"),
        ({**VALID_PAYLOAD, "customer_reference": "\u0000"}, "customer_reference"),
        (
            {**VALID_PAYLOAD, "problem_description": "Imports fail\u0000 since Monday."},
            "problem_description",
        ),
        ({**VALID_PAYLOAD, "problem_description": "Imports fail.\u0000"}, "problem_description"),
    ],
    ids=[
        "missing-customer",
        "missing-description",
        "empty-customer",
        "blank-customer",
        "customer-too-long",
        "blank-description",
        "description-too-long",
        "customer-not-string",
        "client-sets-status",
        "client-sets-customer-id",
        "nul-inside-customer",
        "nul-only-customer",
        "nul-inside-description",
        "nul-at-end-of-description",
    ],
)
def test_create_investigation_rejects_invalid_request(
    client: TestClient, payload: dict[str, object], invalid_field: str
) -> None:
    response = client.post("/investigations", json=payload)

    assert response.status_code == 422
    assert [error["loc"][-1] for error in response.json()["detail"]] == [invalid_field]


def test_create_investigation_rejects_non_json_body(client: TestClient) -> None:
    response = client.post(
        "/investigations", content="not json", headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


def test_get_investigation_rejects_malformed_id(client: TestClient) -> None:
    response = client.get("/investigations/not-a-uuid")

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["path", "investigation_id"]


def test_get_investigation_with_valid_id_uses_database() -> None:
    # Guards the fixture: a well-formed request does reach the session dependency.
    app.dependency_overrides[get_session] = _UnusedSession
    app.dependency_overrides[require_engineer] = lambda: ENGINEER
    try:
        with pytest.raises(AssertionError, match="Database session was used"):
            TestClient(app).get(f"/investigations/{uuid.uuid4()}")
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("field", ["customer_reference", "problem_description"])
def test_create_investigation_explains_nul_character_rejection(
    client: TestClient, field: str
) -> None:
    payload = {**VALID_PAYLOAD, field: "valid\u0000text"}

    response = client.post("/investigations", json=payload)

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", field]
    assert error["msg"] == "Value error, must not contain NUL characters"


@pytest.mark.parametrize(
    "query",
    [
        "limit=0",
        "limit=101",
        "offset=-1",
        "status=bogus",
        "mine=maybe",
        f"customer_reference={'C' * 101}",
        "customer_reference=CUST%001001",
    ],
    ids=[
        "limit-zero",
        "limit-too-large",
        "negative-offset",
        "unknown-status",
        "mine-not-boolean",
        "customer-too-long",
        "customer-with-nul",
    ],
)
def test_list_investigations_rejects_invalid_query(client: TestClient, query: str) -> None:
    response = client.get(f"/investigations?{query}")

    assert response.status_code == 422


def test_investigation_events_reject_malformed_id(client: TestClient) -> None:
    app.dependency_overrides[require_session] = lambda: AuthenticatedSession(
        id=uuid.uuid4(), engineer=ENGINEER, csrf_token="unused"
    )

    response = client.get("/investigations/not-a-uuid/events")

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["path", "investigation_id"]


@pytest.mark.parametrize(
    "query",
    ["limit=0", "limit=101", f"q={'x' * 101}", "q=CUST%00"],
    ids=["limit-zero", "limit-too-large", "search-too-long", "search-with-nul"],
)
def test_customer_directory_rejects_invalid_query(client: TestClient, query: str) -> None:
    response = client.get(f"/customers?{query}")

    assert response.status_code == 422


@pytest.mark.parametrize(
    "path",
    [
        "/customers",
        "/investigations",
        "/investigations/00000000-0000-0000-0000-000000000000/events",
    ],
)
def test_frontend_endpoints_require_a_session(path: str) -> None:
    app.dependency_overrides[get_session] = _UnusedSession
    try:
        response = TestClient(app).get(path)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated."}
