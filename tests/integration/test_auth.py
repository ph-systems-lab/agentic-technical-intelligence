import logging
import uuid
from collections.abc import Callable, Iterator
from datetime import timedelta
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, pool, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.dependencies import get_session
from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity import api as identity_api
from agentic_technical_intelligence.identity import sessions as identity_sessions
from agentic_technical_intelligence.identity.config import SessionSettings, get_session_settings
from agentic_technical_intelligence.identity.oidc import (
    OidcError,
    OidcIdentity,
    generate_secret,
    get_oidc_client,
)
from agentic_technical_intelligence.identity.sessions import hash_token, save_login_request

from .access_helpers import grant_customer_access

pytestmark = pytest.mark.integration

ISSUER = "https://idp.example.test/realms/ati"
VALID_CODE = "valid-authorization-code"
ADA = OidcIdentity(
    issuer=ISSUER, subject="subject-ada", email="ada@example.test", display_name="Ada Lovelace"
)
GRACE = OidcIdentity(
    issuer=ISSUER, subject="subject-grace", email="grace@example.test", display_name="Grace Hopper"
)
PAYLOAD = {"customer_reference": "CUST-1001", "problem_description": "Imports fail."}


class FakeOidcClient:
    """Stands in for the provider; ID token validation is covered by the unit tests."""

    def __init__(self) -> None:
        self.identity = ADA
        self.issued: dict[str, tuple[str, str]] = {}
        self.end_session: str | OidcError | None = None
        self.authorization_error: OidcError | None = None

    def authorization_url(self, *, state: str, nonce: str, code_verifier: str) -> str:
        if self.authorization_error is not None:
            raise self.authorization_error
        self.issued[state] = (nonce, code_verifier)
        return f"{ISSUER}/auth?state={state}"

    def exchange_code(self, *, code: str, code_verifier: str, nonce: str) -> OidcIdentity:
        if code != VALID_CODE:
            raise OidcError("Token request was rejected: status=400 error=invalid_grant.")
        assert (nonce, code_verifier) in self.issued.values()
        return self.identity

    def end_session_url(self) -> str | None:
        if isinstance(self.end_session, OidcError):
            raise self.end_session
        return self.end_session


@pytest.fixture
def oidc() -> FakeOidcClient:
    return FakeOidcClient()


@pytest.fixture
def client(session_factory: sessionmaker[Session], oidc: FakeOidcClient) -> Iterator[TestClient]:
    def override_session() -> Iterator[Session]:
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_oidc_client] = lambda: oidc
    # The defaults, independent of a developer's .env; tests override them as needed.
    app.dependency_overrides[get_session_settings] = SessionSettings
    try:
        yield TestClient(app, base_url="https://testserver")
    finally:
        app.dependency_overrides.clear()


def _start_login(client: TestClient) -> str:
    response = client.get("/auth/login", follow_redirects=False)
    assert response.status_code == 302
    return parse_qs(urlsplit(response.headers["Location"]).query)["state"][0]


def _callback(client: TestClient, state: str, code: str = VALID_CODE) -> httpx2.Response:
    return client.get(
        "/auth/callback", params={"code": code, "state": state}, follow_redirects=False
    )


def _login(client: TestClient, oidc: FakeOidcClient, identity: OidcIdentity = ADA) -> str:
    """Log in as ``identity`` and return the session's CSRF token."""
    oidc.identity = identity
    response = _callback(client, _start_login(client))
    assert response.status_code == 302
    return client.get("/auth/me").json()["csrf_token"]


def _grant_access(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    """Assign the payload's customer to the logged-in engineer."""
    engineer_id = uuid.UUID(client.get("/auth/me").json()["engineer"]["id"])
    grant_customer_access(session_factory, engineer_id, PAYLOAD["customer_reference"])


def _set_cookie_header(response: httpx2.Response, name: str) -> str:
    [header] = [h for h in response.headers.get_list("set-cookie") if h.startswith(f"{name}=")]
    return header


def _scalar(engine: Engine, statement: str, **params: object) -> object:
    with engine.connect() as connection:
        return connection.execute(text(statement), params).scalar_one()


def test_login_redirects_to_provider_with_browser_bound_state(
    client: TestClient, engine: Engine
) -> None:
    response = client.get("/auth/login", follow_redirects=False)

    assert response.status_code == 302
    state = parse_qs(urlsplit(response.headers["Location"]).query)["state"][0]
    cookie = _set_cookie_header(response, "ati_login_state")
    assert cookie.startswith(f"ati_login_state={state};")
    for attribute in ("HttpOnly", "Secure", "SameSite=lax", "Path=/auth", "Max-Age=600"):
        assert attribute in cookie
    stored = _scalar(engine, "SELECT state_hash FROM identity.login_requests")
    assert stored == hash_token(state)


def test_callback_creates_session_for_engineer(client: TestClient, engine: Engine) -> None:
    response = _callback(client, _start_login(client))

    assert response.status_code == 302
    assert response.headers["Location"] == "/auth/me"
    cookie = _set_cookie_header(response, "ati_session")
    for attribute in ("HttpOnly", "Secure", "SameSite=lax", "Path=/", "Max-Age=28800"):
        assert attribute in cookie
    token = client.cookies["ati_session"]
    assert (
        _scalar(
            engine,
            "SELECT count(*) FROM identity.sessions WHERE token_hash = :h",
            h=hash_token(token),
        )
        == 1
    )
    assert _scalar(engine, "SELECT count(*) FROM identity.login_requests") == 0

    me = client.get("/auth/me")

    assert me.status_code == 200
    assert me.headers["Cache-Control"] == "no-store"
    body = me.json()
    assert body["engineer"]["email"] == "ada@example.test"
    assert body["engineer"]["display_name"] == "Ada Lovelace"
    assert body["csrf_token"]
    engineer_id = uuid.UUID(body["engineer"]["id"])
    subject = _scalar(
        engine, "SELECT oidc_subject FROM identity.engineers WHERE id = :id", id=engineer_id
    )
    assert subject == "subject-ada"


def test_sessions_identify_individual_engineers(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc, ADA)
    ada_id = client.get("/auth/me").json()["engineer"]["id"]
    _login(client, oidc, GRACE)
    grace_id = client.get("/auth/me").json()["engineer"]["id"]
    _login(client, oidc, OidcIdentity(ISSUER, "subject-ada", "ada@new.example.test", None))
    ada_again = client.get("/auth/me").json()["engineer"]

    assert ada_id != grace_id
    assert ada_again == {"id": ada_id, "email": "ada@new.example.test", "display_name": None}
    assert _scalar(engine, "SELECT count(*) FROM identity.engineers") == 2


def test_same_subject_from_another_issuer_is_another_engineer(
    client: TestClient, oidc: FakeOidcClient
) -> None:
    _login(client, oidc, ADA)
    first = client.get("/auth/me").json()["engineer"]["id"]
    _login(client, oidc, OidcIdentity("https://other-idp.example.test", ADA.subject, None, None))

    assert client.get("/auth/me").json()["engineer"]["id"] != first


def test_state_changing_requests_require_csrf_token(
    client: TestClient, oidc: FakeOidcClient, session_factory: sessionmaker[Session]
) -> None:
    csrf_token = _login(client, oidc)
    _grant_access(client, session_factory)

    missing = client.post("/investigations", json=PAYLOAD)
    wrong = client.post("/investigations", json=PAYLOAD, headers={"X-CSRF-Token": "wrong"})
    non_ascii = client.post(
        "/investigations", json=PAYLOAD, headers=[(b"X-CSRF-Token", "café".encode("latin-1"))]
    )
    created = client.post("/investigations", json=PAYLOAD, headers={"X-CSRF-Token": csrf_token})

    assert [missing.status_code, wrong.status_code, non_ascii.status_code] == [403, 403, 403]
    assert missing.json() == {"detail": "Missing or invalid CSRF token."}
    assert created.status_code == 201
    assert client.get(f"/investigations/{created.json()['id']}").status_code == 200


def test_investigation_creation_logs_authenticated_engineer(
    client: TestClient,
    oidc: FakeOidcClient,
    session_factory: sessionmaker[Session],
    caplog: pytest.LogCaptureFixture,
) -> None:
    csrf_token = _login(client, oidc)
    _grant_access(client, session_factory)
    engineer_id = client.get("/auth/me").json()["engineer"]["id"]

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        response = client.post(
            "/investigations", json=PAYLOAD, headers={"X-CSRF-Token": csrf_token}
        )

    assert response.status_code == 201
    assert f"engineer_id={engineer_id}" in caplog.text


def test_session_engineer_is_authorized_by_own_assignments(
    client: TestClient, oidc: FakeOidcClient, session_factory: sessionmaker[Session]
) -> None:
    _login(client, oidc, ADA)
    _grant_access(client, session_factory)
    ada_csrf_token = client.get("/auth/me").json()["csrf_token"]
    created = client.post("/investigations", json=PAYLOAD, headers={"X-CSRF-Token": ada_csrf_token})
    assert created.status_code == 201

    grace_csrf_token = _login(client, oidc, GRACE)

    denied = client.post(
        "/investigations", json=PAYLOAD, headers={"X-CSRF-Token": grace_csrf_token}
    )
    assert denied.status_code == 403
    assert client.get(f"/investigations/{created.json()['id']}").status_code == 404


def test_logout_ends_session(client: TestClient, oidc: FakeOidcClient, engine: Engine) -> None:
    csrf_token = _login(client, oidc)
    token = client.cookies["ati_session"]

    response = client.post("/auth/logout", headers={"X-CSRF-Token": csrf_token})

    assert response.status_code == 200
    assert response.json() == {"provider_logout_url": None}
    assert response.headers["Cache-Control"] == "no-store"
    assert 'ati_session=""' in _set_cookie_header(response, "ati_session")
    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 0
    # A client that keeps the old cookie is still rejected.
    client.cookies.set("ati_session", token)
    assert client.get("/auth/me").status_code == 401
    assert client.get(f"/investigations/{uuid.uuid4()}").status_code == 401


def test_logout_returns_provider_logout_url(client: TestClient, oidc: FakeOidcClient) -> None:
    csrf_token = _login(client, oidc)
    oidc.end_session = f"{ISSUER}/logout?client_id=ati-api"

    response = client.post("/auth/logout", headers={"X-CSRF-Token": csrf_token})

    assert response.json() == {"provider_logout_url": f"{ISSUER}/logout?client_id=ati-api"}
    assert client.get("/auth/me").status_code == 401


def test_logout_ends_session_when_provider_logout_is_unavailable(
    client: TestClient, oidc: FakeOidcClient, engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    csrf_token = _login(client, oidc)
    oidc.end_session = OidcError("Could not retrieve the provider metadata: ConnectError.")

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        response = client.post("/auth/logout", headers={"X-CSRF-Token": csrf_token})

    assert response.status_code == 200
    assert response.json() == {"provider_logout_url": None}
    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 0
    assert "Provider logout unavailable: reason=Could not retrieve" in caplog.text
    assert "provider_logout=False" in caplog.text


PROVIDER_LOGOUT_URL = f"{ISSUER}/logout?client_id=ati-api"


def test_logout_after_session_expiry_still_returns_provider_logout_url(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc)
    with engine.begin() as connection:
        connection.execute(text("UPDATE identity.sessions SET expires_at = now()"))
    oidc.end_session = PROVIDER_LOGOUT_URL

    # The browser only has the CSRF token of the expired session, or none.
    response = client.post("/auth/logout")

    assert response.status_code == 200
    assert response.json() == {"provider_logout_url": PROVIDER_LOGOUT_URL}
    assert response.headers["Cache-Control"] == "no-store"
    assert "set-cookie" not in response.headers


def test_logout_without_session_changes_nothing(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc)
    token = client.cookies["ati_session"]
    oidc.end_session = PROVIDER_LOGOUT_URL

    # As a forged cross-site request: the SameSite session cookie is not sent.
    client.cookies.clear()
    response = client.post("/auth/logout")

    assert response.status_code == 200
    assert response.json() == {"provider_logout_url": PROVIDER_LOGOUT_URL}
    assert "set-cookie" not in response.headers
    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 1
    client.cookies.set("ati_session", token)
    assert client.get("/auth/me").status_code == 200


def test_logout_with_unknown_session_cookie_returns_provider_logout_url(
    client: TestClient, oidc: FakeOidcClient
) -> None:
    oidc.end_session = PROVIDER_LOGOUT_URL
    client.cookies.set("ati_session", "unknown-session-token")

    response = client.post("/auth/logout")

    assert response.status_code == 200
    assert response.json() == {"provider_logout_url": PROVIDER_LOGOUT_URL}
    assert "set-cookie" not in response.headers


def test_logout_requires_csrf_token(client: TestClient, oidc: FakeOidcClient) -> None:
    _login(client, oidc)

    response = client.post("/auth/logout")

    assert response.status_code == 403
    assert client.get("/auth/me").status_code == 200


def test_expired_session_is_rejected(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    csrf_token = _login(client, oidc)
    with engine.begin() as connection:
        connection.execute(text("UPDATE identity.sessions SET expires_at = now()"))

    assert client.get("/auth/me").status_code == 401
    created = client.post("/investigations", json=PAYLOAD, headers={"X-CSRF-Token": csrf_token})
    assert created.status_code == 401


def test_expired_sessions_are_deleted_at_next_login(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc)
    with engine.begin() as connection:
        connection.execute(text("UPDATE identity.sessions SET expires_at = now()"))

    other_browser = TestClient(app, base_url="https://testserver")
    _login(other_browser, oidc, GRACE)

    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 1


def test_session_lifetime_is_configurable(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    app.dependency_overrides[get_session_settings] = lambda: SessionSettings(
        lifetime=timedelta(minutes=5)
    )

    response = _callback(client, _start_login(client))

    assert "Max-Age=300" in _set_cookie_header(response, "ati_session")
    remaining = _scalar(engine, "SELECT expires_at - now() FROM identity.sessions")
    assert isinstance(remaining, timedelta)
    assert timedelta(minutes=4) < remaining <= timedelta(minutes=5)


def test_post_login_redirect_is_configurable(client: TestClient, oidc: FakeOidcClient) -> None:
    app.dependency_overrides[get_session_settings] = lambda: SessionSettings(
        post_login_redirect_path="/"
    )

    response = _callback(client, _start_login(client))

    assert response.status_code == 302
    assert response.headers["Location"] == "/"


def test_login_replaces_previous_session_of_browser(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc)
    first_token = client.cookies["ati_session"]

    _login(client, oidc)

    assert client.cookies["ati_session"] != first_token
    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 1


def test_login_state_cannot_be_reused(client: TestClient) -> None:
    state = _start_login(client)
    assert _callback(client, state).status_code == 302

    client.cookies.set("ati_login_state", state, path="/auth")
    replayed = _callback(client, state)

    assert replayed.status_code == 401


def test_expired_login_request_is_rejected(client: TestClient, engine: Engine) -> None:
    state = _start_login(client)
    with engine.begin() as connection:
        connection.execute(text("UPDATE identity.login_requests SET expires_at = now()"))

    response = _callback(client, state)

    assert response.status_code == 401
    assert "ati_session" not in client.cookies


def test_failed_code_exchange_creates_no_session_and_leaks_nothing(
    client: TestClient, engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    state = _start_login(client)

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        response = _callback(client, state, code="rejected-code-value")

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication failed."}
    assert "rejected-code-value" not in response.text
    assert "rejected-code-value" not in caplog.text
    assert "Login failed: reason=Token request was rejected" in caplog.text
    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 0
    assert _scalar(engine, "SELECT count(*) FROM identity.engineers") == 0
    # The login request is consumed even though the exchange failed.
    assert _scalar(engine, "SELECT count(*) FROM identity.login_requests") == 0


@pytest.fixture
def login_error_redirect(client: TestClient) -> None:
    app.dependency_overrides[get_session_settings] = lambda: SessionSettings(
        login_error_redirect_path="/login?error=login_failed"
    )


@pytest.mark.usefixtures("login_error_redirect")
@pytest.mark.parametrize(
    "params",
    [{"code": "rejected-code-value"}, {"error": "access_denied"}],
    ids=["rejected-code", "provider-error"],
)
def test_failed_login_redirects_to_login_error_path(
    client: TestClient, engine: Engine, params: dict[str, str]
) -> None:
    state = _start_login(client)

    response = client.get(
        "/auth/callback", params={"state": state, **params}, follow_redirects=False
    )

    assert response.status_code == 302
    # Only the configured path: no provider error, code, or failure reason.
    assert response.headers["Location"] == "/login?error=login_failed"
    assert response.text == ""
    assert 'ati_login_state=""' in _set_cookie_header(response, "ati_login_state")
    assert "ati_session" not in response.cookies
    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 0


@pytest.mark.usefixtures("login_error_redirect")
def test_session_storage_failure_redirects_to_login_error_path(
    client: TestClient, engine: Engine
) -> None:
    state = _start_login(client)
    _block_inserts(engine, "sessions")

    response = _callback(client, state)

    assert response.status_code == 302
    assert response.headers["Location"] == "/login?error=login_failed"
    assert "ati_session" not in response.cookies


def test_login_logs_identifiers_but_no_secrets(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="agentic_technical_intelligence"):
        state = _start_login(client)
        _callback(client, state)
    token = client.cookies["ati_session"]
    csrf_token = client.get("/auth/me").json()["csrf_token"]

    assert "Engineer logged in: engineer_id=" in caplog.text
    for secret in (state, token, csrf_token, VALID_CODE, ADA.email or ""):
        assert secret not in caplog.text


def test_forged_session_cookie_is_rejected(client: TestClient, oidc: FakeOidcClient) -> None:
    _login(client, oidc)
    token = client.cookies["ati_session"]

    # The database stores only token hashes, so a stored value is not a usable cookie.
    client.cookies.clear()
    client.cookies.set("ati_session", hash_token(token))

    assert client.get("/auth/me").status_code == 401


@pytest.fixture
def generated_secrets(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every state, nonce, PKCE verifier, session token, and CSRF token generated."""
    recorded: list[str] = []

    def record() -> str:
        value = generate_secret()
        recorded.append(value)
        return value

    monkeypatch.setattr(identity_api, "generate_secret", record)
    monkeypatch.setattr(identity_sessions, "generate_secret", record)
    return recorded


def _block_inserts(engine: Engine, table: str) -> None:
    # PostgreSQL reports a violated check constraint with the full failing row.
    with engine.begin() as connection:
        connection.execute(
            text(
                f"ALTER TABLE identity.{table} ADD CONSTRAINT ck_test_block CHECK (false) NOT VALID"
            )
        )


def _server_logs(caplog: pytest.LogCaptureFixture) -> str:
    # The test client's own request log shows the URL the browser requested; leave it out.
    return "\n".join(r.getMessage() for r in caplog.records if not r.name.startswith("httpx2"))


def _assert_not_exposed(secrets: list[str], *texts: str) -> None:
    assert secrets
    for secret in secrets:
        for exposed in texts:
            assert secret not in exposed


def test_postgresql_error_detail_echoes_login_secrets(engine: Engine) -> None:
    # Guards the tests below: hiding SQL parameters alone does not keep secrets out of errors.
    _block_inserts(engine, "login_requests")
    hiding_engine = create_engine(engine.url, hide_parameters=True, poolclass=pool.NullPool)
    try:
        with Session(hiding_engine) as session, pytest.raises(IntegrityError) as excinfo:
            save_login_request(
                session, state="state", nonce="nonce", code_verifier="echoed-verifier-value"
            )
            session.commit()
    finally:
        hiding_engine.dispose()

    assert "echoed-verifier-value" in str(excinfo.value)


def test_login_request_storage_failure_exposes_no_secrets(
    client: TestClient,
    engine: Engine,
    generated_secrets: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _block_inserts(engine, "login_requests")

    # The client raises unhandled server exceptions, so a 503 means the error never reached
    # the server's traceback logging.
    with caplog.at_level(logging.DEBUG):
        response = client.get("/auth/login", follow_redirects=False)

    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication is temporarily unavailable."}
    assert "ati_login_state" not in response.cookies
    assert (
        "Authentication storage failed: operation=login request creation error=IntegrityError"
        in caplog.text
    )
    assert "Failing row" not in caplog.text
    _assert_not_exposed(
        generated_secrets, _server_logs(caplog), response.text, str(response.headers)
    )


def test_session_storage_failure_exposes_no_secrets(
    client: TestClient,
    engine: Engine,
    generated_secrets: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    state = _start_login(client)
    _block_inserts(engine, "sessions")

    with caplog.at_level(logging.DEBUG):
        response = _callback(client, state)

    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication is temporarily unavailable."}
    assert "ati_session" not in response.cookies
    assert (
        "Authentication storage failed: operation=session creation error=IntegrityError"
        in caplog.text
    )
    assert "Failing row" not in caplog.text
    # State, nonce, PKCE verifier, then the session token and CSRF token of the failed session.
    assert len(generated_secrets) == 5
    _assert_not_exposed(
        generated_secrets, _server_logs(caplog), response.text, str(response.headers)
    )
    # The engineer is rolled back with the session, and the login request stays consumed.
    assert _scalar(engine, "SELECT count(*) FROM identity.engineers") == 0
    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 0
    assert _scalar(engine, "SELECT count(*) FROM identity.login_requests") == 0


def _audit_events(engine: Engine) -> list[tuple[object, ...]]:
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT event_type, outcome, reason, engineer_id, session_id "
                "FROM audit.authentication_events ORDER BY occurred_at, id"
            )
        )
        return [tuple(row) for row in rows]


def _audit_rows_text(engine: Engine) -> str:
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT * FROM audit.authentication_events"))
        return repr([tuple(row) for row in rows])


def _block_audit_inserts(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "ALTER TABLE audit.authentication_events "
                "ADD CONSTRAINT ck_test_block CHECK (false) NOT VALID"
            )
        )


def _session_row(engine: Engine) -> tuple[object, ...]:
    with engine.connect() as connection:
        return tuple(
            connection.execute(text("SELECT engineer_id, id FROM identity.sessions")).one()
        )


def test_login_is_audited_with_engineer_and_session(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc)

    engineer_id, session_id = _session_row(engine)
    assert _audit_events(engine) == [("login", "success", None, engineer_id, session_id)]


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({"code": "rejected-code-value"}, "code_exchange_failed"),
        ({"error": "access_denied"}, "provider_error"),
        ({"code": VALID_CODE, "state": "unknown-state-value"}, "state_mismatch"),
    ],
    ids=["rejected-code", "provider-error", "state-mismatch"],
)
def test_failed_login_is_audited_without_engineer(
    client: TestClient, engine: Engine, params: dict[str, str], reason: str
) -> None:
    state = _start_login(client)

    response = client.get(
        "/auth/callback", params={"state": state, **params}, follow_redirects=False
    )

    assert response.status_code == 401
    assert _audit_events(engine) == [("login", "failure", reason, None, None)]


def test_reused_login_state_is_audited(client: TestClient, engine: Engine) -> None:
    state = _start_login(client)
    _callback(client, state)
    client.cookies.clear()
    client.cookies.set("ati_login_state", state, path="/auth")

    assert _callback(client, state).status_code == 401
    assert [event[:3] for event in _audit_events(engine)] == [
        ("login", "success", None),
        ("login", "failure", "login_request_invalid"),
    ]


def test_session_storage_failure_is_audited(client: TestClient, engine: Engine) -> None:
    state = _start_login(client)
    _block_inserts(engine, "sessions")

    assert _callback(client, state).status_code == 503
    assert _audit_events(engine) == [("login", "failure", "storage_unavailable", None, None)]


def test_logout_is_audited(client: TestClient, oidc: FakeOidcClient, engine: Engine) -> None:
    csrf_token = _login(client, oidc)
    engineer_id, session_id = _session_row(engine)

    client.post("/auth/logout", headers={"X-CSRF-Token": csrf_token})

    assert _audit_events(engine)[1:] == [("logout", "success", None, engineer_id, session_id)]


def test_logout_without_session_is_not_audited(client: TestClient, engine: Engine) -> None:
    assert client.post("/auth/logout").status_code == 200
    assert _audit_events(engine) == []


def test_csrf_rejection_is_audited(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc)
    engineer_id, session_id = _session_row(engine)

    response = client.post("/investigations", json=PAYLOAD, headers={"X-CSRF-Token": "wrong"})

    assert response.status_code == 403
    assert _audit_events(engine)[1:] == [
        ("csrf_validation", "failure", "csrf_token_invalid", engineer_id, session_id)
    ]


def test_unknown_session_cookie_is_not_audited(client: TestClient, engine: Engine) -> None:
    client.cookies.set("ati_session", "unknown-session-token")

    assert client.get("/auth/me").status_code == 401
    assert _audit_events(engine) == []


def test_login_fails_closed_when_it_cannot_be_audited(
    client: TestClient, engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    state = _start_login(client)
    _block_audit_inserts(engine)

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        response = _callback(client, state)

    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication is temporarily unavailable."}
    assert "ati_session" not in response.cookies
    assert "Engineer logged in" not in caplog.text
    assert "operation=session creation error=IntegrityError" in caplog.text
    assert "Failing row" not in caplog.text
    # The engineer and session are rolled back with the audit event.
    assert _scalar(engine, "SELECT count(*) FROM identity.engineers") == 0
    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 0
    assert _audit_events(engine) == []


def test_logout_ends_session_when_it_cannot_be_audited(
    client: TestClient, oidc: FakeOidcClient, engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    csrf_token = _login(client, oidc)
    token = client.cookies["ati_session"]
    _block_audit_inserts(engine)

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        response = client.post("/auth/logout", headers={"X-CSRF-Token": csrf_token})

    assert response.status_code == 200
    assert 'ati_session=""' in _set_cookie_header(response, "ati_session")
    assert _scalar(engine, "SELECT count(*) FROM identity.sessions") == 0
    assert (
        "Authentication audit event not recorded: event_type=logout reason=None "
        "error=IntegrityError" in caplog.text
    )
    assert "Engineer logged out" in caplog.text
    assert "Failing row" not in caplog.text
    # The old cookie no longer authenticates.
    client.cookies.set("ati_session", token)
    assert client.get("/auth/me").status_code == 401


def test_failed_login_responds_the_same_when_it_cannot_be_audited(
    client: TestClient, engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    state = _start_login(client)
    _block_audit_inserts(engine)

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        response = _callback(client, state, code="rejected-code-value")

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication failed."}
    assert 'ati_login_state=""' in _set_cookie_header(response, "ati_login_state")
    assert (
        "Authentication audit event not recorded: event_type=login "
        "reason=code_exchange_failed error=IntegrityError" in caplog.text
    )
    assert "Failing row" not in caplog.text


def test_csrf_rejection_responds_the_same_when_it_cannot_be_audited(
    client: TestClient, oidc: FakeOidcClient, engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    _login(client, oidc)
    _block_audit_inserts(engine)

    with caplog.at_level(logging.INFO, logger="agentic_technical_intelligence"):
        response = client.post("/investigations", json=PAYLOAD, headers={"X-CSRF-Token": "x"})

    assert response.status_code == 403
    assert response.json() == {"detail": "Missing or invalid CSRF token."}
    assert "event_type=csrf_validation reason=csrf_token_invalid error=IntegrityError" in (
        caplog.text
    )
    # The session stays usable, and nothing was created.
    assert client.get("/auth/me").status_code == 200
    assert _scalar(engine, "SELECT count(*) FROM investigations.investigations") == 0


def test_audit_events_persist_no_secrets_or_provider_values(
    client: TestClient, oidc: FakeOidcClient, engine: Engine, generated_secrets: list[str]
) -> None:
    csrf_token = _login(client, oidc)
    client.post("/investigations", json=PAYLOAD, headers={"X-CSRF-Token": "forged-csrf-value"})
    client.post("/auth/logout", headers={"X-CSRF-Token": csrf_token})
    _callback(client, _start_login(client), code="rejected-code-value")
    state = _start_login(client)
    client.get(
        "/auth/callback",
        params={"state": state, "error": "access_denied", "error_description": "provider-text"},
    )

    stored = _audit_rows_text(engine)
    assert len(_audit_events(engine)) == 5
    _assert_not_exposed(
        [
            *generated_secrets,
            VALID_CODE,
            "rejected-code-value",
            "forged-csrf-value",
            "access_denied",
            "provider-text",
            ADA.email or "",
            ADA.subject,
        ],
        stored,
    )


def test_failed_session_deletion_is_audited(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    csrf_token = _login(client, oidc)
    engineer_id, session_id = _session_row(engine)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE FUNCTION identity.test_block() RETURNS trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'blocked'; END; $$;"
                "CREATE TRIGGER test_block BEFORE DELETE ON identity.sessions "
                "FOR EACH ROW EXECUTE FUNCTION identity.test_block()"
            )
        )

    response = client.post("/auth/logout", headers={"X-CSRF-Token": csrf_token})

    assert response.status_code == 503
    assert _audit_events(engine)[1:] == [
        ("logout", "failure", "storage_unavailable", engineer_id, session_id)
    ]


def test_unavailable_provider_at_login_start_is_audited(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    oidc.authorization_error = OidcError("Could not retrieve the provider metadata: ConnectError.")

    response = client.get("/auth/login", follow_redirects=False)

    assert response.status_code == 503
    assert response.json() == {"detail": "Login is unavailable."}
    assert "ati_login_state" not in response.cookies
    assert _audit_events(engine) == [("login", "failure", "provider_unavailable", None, None)]


def test_login_request_storage_failure_is_audited(client: TestClient, engine: Engine) -> None:
    _block_inserts(engine, "login_requests")

    response = client.get("/auth/login", follow_redirects=False)

    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication is temporarily unavailable."}
    assert "ati_login_state" not in response.cookies
    assert _audit_events(engine) == [("login", "failure", "storage_unavailable", None, None)]


@pytest.mark.parametrize(
    "configure_oidc",
    [lambda oidc: None, lambda oidc: setattr(oidc, "authorization_error", OidcError("Down."))],
    ids=["provider-available", "provider-unavailable"],
)
def test_login_start_responds_the_same_when_it_cannot_be_audited(
    client: TestClient,
    oidc: FakeOidcClient,
    engine: Engine,
    configure_oidc: Callable[[FakeOidcClient], None],
) -> None:
    _block_audit_inserts(engine)
    _block_inserts(engine, "login_requests")
    configure_oidc(oidc)

    response = client.get("/auth/login", follow_redirects=False)

    assert response.status_code == 503
    assert "ati_login_state" not in response.cookies
    assert _audit_events(engine) == []


def test_failed_repeat_login_is_audited_with_existing_engineer(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc)
    engineer_id, _ = _session_row(engine)
    state = _start_login(client)
    _block_inserts(engine, "sessions")

    assert _callback(client, state).status_code == 503
    assert _audit_events(engine)[1:] == [
        ("login", "failure", "storage_unavailable", engineer_id, None)
    ]


def test_failed_first_login_does_not_audit_rolled_back_engineer(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc, GRACE)
    client.cookies.clear()
    oidc.identity = ADA
    state = _start_login(client)
    _block_inserts(engine, "sessions")

    assert _callback(client, state).status_code == 503
    # Ada's engineer row was created and rolled back with the session; Grace's is unrelated.
    assert _scalar(engine, "SELECT count(*) FROM identity.engineers") == 1
    assert _audit_events(engine)[1:] == [("login", "failure", "storage_unavailable", None, None)]


def test_csrf_rejection_is_audited_when_the_pool_has_one_connection(
    client: TestClient, oidc: FakeOidcClient, engine: Engine
) -> None:
    _login(client, oidc)
    engineer_id, session_id = _session_row(engine)
    # The request's session lookup and the audit write share this pool. If the lookup kept
    # its connection, the audit write would wait for the pool timeout and be lost.
    saturated = create_engine(engine.url, pool_size=1, max_overflow=0, pool_timeout=1)
    saturated_sessions = sessionmaker(bind=saturated, expire_on_commit=False)

    def override_session() -> Iterator[Session]:
        with saturated_sessions() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    try:
        response = client.post("/investigations", json=PAYLOAD, headers={"X-CSRF-Token": "x"})
    finally:
        saturated.dispose()

    assert response.status_code == 403
    assert _audit_events(engine)[1:] == [
        ("csrf_validation", "failure", "csrf_token_invalid", engineer_id, session_id)
    ]
