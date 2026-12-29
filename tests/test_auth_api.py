import logging
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity import api as identity_api
from agentic_technical_intelligence.identity.oidc import OidcError, OidcIdentity, get_oidc_client

PAYLOAD = {"customer_reference": "CUST-1001", "problem_description": "Imports fail."}


class _UnusedSession:
    """Fails the test if a request that should be rejected reaches the database."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"Database session was used unexpectedly: {name}")


class _UnavailableOidcClient:
    def authorization_url(self, *, state: str, nonce: str, code_verifier: str) -> str:
        raise OidcError("Could not retrieve the provider metadata: ConnectError.")

    def end_session_url(self) -> str | None:
        raise OidcError("Could not retrieve the provider metadata: ConnectError.")

    def exchange_code(self, *, code: str, code_verifier: str, nonce: str) -> OidcIdentity:
        raise AssertionError("The code must not be exchanged.")


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_session] = _UnusedSession
    app.dependency_overrides[get_oidc_client] = _UnavailableOidcClient
    try:
        yield TestClient(app, base_url="https://testserver")
    finally:
        app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def audit_events(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, ...]]:
    """Record best-effort audit events in place of writing them to the database."""
    recorded: list[tuple[object, ...]] = []

    def record(_session: object, event_type: str, **values: object) -> None:
        recorded.append((event_type, values["reason"], values.get("engineer_id")))

    monkeypatch.setattr(identity_api, "record_authentication_event_best_effort", record)
    return recorded


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/investigations"),
        ("GET", "/investigations/00000000-0000-0000-0000-000000000001"),
        ("GET", "/auth/me"),
    ],
)
def test_protected_endpoints_reject_requests_without_session(
    client: TestClient, method: str, path: str
) -> None:
    response = client.request(method, path, json=PAYLOAD)

    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated."}


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Bearer forged-id-token"},
        {"X-Engineer-Id": "00000000-0000-0000-0000-000000000001"},
        {"X-Forwarded-User": "ada@example.test", "X-Forwarded-Email": "ada@example.test"},
    ],
    ids=["bearer-token", "engineer-id-header", "forwarded-identity-headers"],
)
def test_client_supplied_identity_claims_do_not_authenticate(
    client: TestClient, headers: dict[str, str]
) -> None:
    response = client.post("/investigations", json=PAYLOAD, headers=headers)

    assert response.status_code == 401


def test_unauthenticated_request_is_rejected_before_body_validation(client: TestClient) -> None:
    response = client.post("/investigations", json={"customer_reference": ""})

    assert response.status_code == 401


def test_logout_without_session_needs_no_database_or_csrf_token(client: TestClient) -> None:
    # The provider is unavailable here, so there is no provider logout URL either.
    response = client.post("/auth/logout")

    assert response.status_code == 200
    assert response.json() == {"provider_logout_url": None}
    assert "set-cookie" not in response.headers


def test_health_does_not_require_authentication(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


def test_login_reports_unavailable_provider_without_starting_login(
    client: TestClient, audit_events: list[tuple[object, ...]], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR, logger="agentic_technical_intelligence"):
        response = client.get("/auth/login", follow_redirects=False)

    assert response.status_code == 503
    assert response.json() == {"detail": "Login is unavailable."}
    assert "ati_login_state" not in response.cookies
    assert "Login could not start: reason=Could not retrieve" in caplog.text
    assert audit_events == [("login", "provider_unavailable", None)]


@pytest.mark.parametrize(
    ("params", "cookies", "reason"),
    [
        (
            {"error": "access_denied", "state": "state-1"},
            {"ati_login_state": "state-1"},
            "provider_error",
        ),
        ({"code": "code-1", "state": "state-1"}, {}, "missing_callback_parameters"),
        (
            {"code": "code-1", "state": "state-1"},
            {"ati_login_state": "state-2"},
            "state_mismatch",
        ),
        ({"code": "code-1"}, {"ati_login_state": "state-1"}, "missing_callback_parameters"),
        ({"state": "state-1"}, {"ati_login_state": "state-1"}, "missing_callback_parameters"),
    ],
    ids=[
        "provider-error",
        "missing-state-cookie",
        "state-mismatch",
        "missing-state",
        "missing-code",
    ],
)
def test_callback_rejects_invalid_requests_without_database_access(
    client: TestClient,
    audit_events: list[tuple[object, ...]],
    params: dict[str, str],
    cookies: dict[str, str],
    reason: str,
) -> None:
    client.cookies.update(cookies)

    response = client.get("/auth/callback", params=params, follow_redirects=False)

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication failed."}
    assert "ati_session" not in response.cookies
    assert audit_events == [("login", reason, None)]


def test_callback_logs_sanitized_provider_error(
    client: TestClient, audit_events: list[tuple[object, ...]], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="agentic_technical_intelligence"):
        client.get(
            "/auth/callback",
            params={"error": "<script>secret-value</script>", "code": "code-value"},
            follow_redirects=False,
        )

    assert "Login failed: reason=Provider returned an error: error=invalid." in caplog.text
    assert "secret-value" not in caplog.text
    assert "code-value" not in caplog.text
    # Only the fixed reason is audited, never the provider's error value.
    assert audit_events == [("login", "provider_error", None)]
