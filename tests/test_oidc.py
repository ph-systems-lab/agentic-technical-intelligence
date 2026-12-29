import json
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from agentic_technical_intelligence.identity.config import OidcSettings, get_oidc_settings
from agentic_technical_intelligence.identity.oidc import (
    OidcClient,
    OidcError,
    OidcIdentity,
    code_challenge,
)

ISSUER = "https://idp.example.test/realms/ati"
CLIENT_ID = "ati-api"
CLIENT_SECRET = "client-secret-value-with-at-least-32-bytes"
REDIRECT_URI = "https://ati.example.test/auth/callback"
NONCE = "nonce-value"
CODE = "authorization-code-value"
CODE_VERIFIER = "code-verifier-value-that-is-long-enough-for-pkce-0123456789"
SETTINGS = OidcSettings(
    issuer=ISSUER, client_id=CLIENT_ID, client_secret=CLIENT_SECRET, redirect_uri=REDIRECT_URI
)


def _new_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _public_jwk(key: rsa.RSAPrivateKey, key_id: str) -> dict[str, Any]:
    jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    return {**jwk, "kid": key_id, "use": "sig", "alg": "RS256"}


class FakeProvider:
    """An OIDC provider served through an httpx2 mock transport."""

    def __init__(self, settings: OidcSettings = SETTINGS) -> None:
        self.settings = settings
        issuer = settings.issuer
        self.requested_urls: list[str] = []
        self.key = _new_key()
        self.key_id = "key-1"
        self.published_keys = [_public_jwk(self.key, self.key_id)]
        self.metadata: dict[str, Any] = {
            "issuer": issuer,
            "authorization_endpoint": f"{issuer}/auth",
            "token_endpoint": f"{issuer}/token",
            "jwks_uri": f"{issuer}/certs",
        }
        self.token_status = 200
        self.token_headers: dict[str, str] = {}
        self.token_body: dict[str, Any] = {}
        self.token_requests: list[httpx2.Request] = []
        self.jwks_requests = 0

    def claims(self, **overrides: Any) -> dict[str, Any]:
        now = int(time.time())
        claims = {
            "iss": self.settings.issuer,
            "sub": "engineer-subject-1",
            "aud": CLIENT_ID,
            "exp": now + 300,
            "iat": now,
            "nonce": NONCE,
            "email": "ada@example.test",
            "name": "Ada Lovelace",
        }
        claims.update(overrides)
        return {name: value for name, value in claims.items() if value is not None}

    def issue(self, claims: dict[str, Any] | None = None, **encode_kwargs: Any) -> None:
        encode_kwargs.setdefault("key", self.key)
        encode_kwargs.setdefault("algorithm", "RS256")
        encode_kwargs.setdefault("headers", {"kid": self.key_id})
        id_token = jwt.encode(claims or self.claims(), **encode_kwargs)
        self.token_body = {"access_token": "access-token-value", "id_token": id_token}

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        self.requested_urls.append(url)
        issuer = self.settings.issuer
        if url == f"{issuer}/.well-known/openid-configuration":
            return httpx2.Response(200, json=self.metadata)
        if url == f"{issuer}/certs":
            self.jwks_requests += 1
            return httpx2.Response(200, json={"keys": self.published_keys})
        if url == f"{issuer}/token":
            self.token_requests.append(request)
            return httpx2.Response(
                self.token_status, json=self.token_body, headers=self.token_headers
            )
        return httpx2.Response(404)

    def client(self) -> OidcClient:
        return OidcClient(self.settings, httpx2.Client(transport=httpx2.MockTransport(self.handle)))


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


def _exchange(client: OidcClient) -> OidcIdentity:
    return client.exchange_code(code=CODE, code_verifier=CODE_VERIFIER, nonce=NONCE)


def test_authorization_url_requests_code_flow_with_pkce(provider: FakeProvider) -> None:
    url = provider.client().authorization_url(
        state="state-value", nonce=NONCE, code_verifier=CODE_VERIFIER
    )

    parts = urlsplit(url)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == f"{ISSUER}/auth"
    params = {name: values[0] for name, values in parse_qs(parts.query).items()}
    assert params == {
        "response_type": "code",
        "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI,
        "scope": "openid email profile",
        "state": "state-value",
        "nonce": NONCE,
        "code_challenge": code_challenge(CODE_VERIFIER),
        "code_challenge_method": "S256",
    }
    assert CODE_VERIFIER not in url
    assert CLIENT_SECRET not in url


def test_code_challenge_matches_rfc_7636_example() -> None:
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"

    assert code_challenge(verifier) == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


def test_exchange_code_returns_identity_from_valid_id_token(provider: FakeProvider) -> None:
    provider.issue()

    identity = _exchange(provider.client())

    assert identity == OidcIdentity(
        issuer=ISSUER,
        subject="engineer-subject-1",
        email="ada@example.test",
        display_name="Ada Lovelace",
    )


def test_exchange_code_sends_code_verifier_and_client_credentials(provider: FakeProvider) -> None:
    provider.issue()

    _exchange(provider.client())

    [request] = provider.token_requests
    form = {name: values[0] for name, values in parse_qs(request.content.decode()).items()}
    assert form == {
        "grant_type": "authorization_code",
        "code": CODE,
        "redirect_uri": REDIRECT_URI,
        "code_verifier": CODE_VERIFIER,
    }
    assert (
        request.headers["Authorization"] == httpx2.BasicAuth(CLIENT_ID, CLIENT_SECRET)._auth_header
    )


def test_exchange_code_accepts_missing_optional_claims(provider: FakeProvider) -> None:
    provider.issue(provider.claims(email=None, name=None))

    identity = _exchange(provider.client())

    assert identity.email is None
    assert identity.display_name is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"nonce": "another-nonce"}, "nonce does not match"),
        ({"nonce": None}, "MissingRequiredClaimError"),
        ({"aud": "another-client"}, "InvalidAudienceError"),
        ({"iss": "https://attacker.example.test"}, "InvalidIssuerError"),
        ({"exp": int(time.time()) - 3600}, "ExpiredSignatureError"),
        ({"sub": None}, "MissingRequiredClaimError"),
        ({"sub": ""}, "subject is invalid"),
        ({"azp": "another-client", "aud": [CLIENT_ID, "another-client"]}, "another client"),
    ],
    ids=[
        "wrong-nonce",
        "missing-nonce",
        "wrong-audience",
        "wrong-issuer",
        "expired",
        "missing-subject",
        "empty-subject",
        "wrong-authorized-party",
    ],
)
def test_exchange_code_rejects_invalid_claims(
    provider: FakeProvider, overrides: dict[str, Any], reason: str
) -> None:
    provider.issue(provider.claims(**overrides))

    with pytest.raises(OidcError, match=reason):
        _exchange(provider.client())


def test_exchange_code_rejects_token_signed_by_unknown_key(provider: FakeProvider) -> None:
    provider.issue(key=_new_key())

    with pytest.raises(OidcError, match="InvalidSignatureError"):
        _exchange(provider.client())


def test_exchange_code_rejects_token_signed_with_client_secret(provider: FakeProvider) -> None:
    # A symmetric token would be forgeable by anyone who knows the client secret.
    provider.issue(key=CLIENT_SECRET, algorithm="HS256")

    with pytest.raises(OidcError, match="InvalidAlgorithmError"):
        _exchange(provider.client())


def test_exchange_code_rejects_unsigned_token(provider: FakeProvider) -> None:
    provider.issue(key=None, algorithm="none")

    with pytest.raises(OidcError, match="InvalidAlgorithmError"):
        _exchange(provider.client())


def test_exchange_code_refetches_keys_after_key_rotation(provider: FakeProvider) -> None:
    client = provider.client()
    provider.issue()
    _exchange(client)

    provider.key, provider.key_id = _new_key(), "key-2"
    provider.published_keys = [_public_jwk(provider.key, provider.key_id)]
    provider.issue()

    assert _exchange(client).subject == "engineer-subject-1"
    assert provider.jwks_requests == 2


def test_exchange_code_rejects_unknown_key_id_after_refetch(provider: FakeProvider) -> None:
    provider.issue(headers={"kid": "unpublished"})

    with pytest.raises(OidcError, match="unknown key"):
        _exchange(provider.client())


def test_exchange_code_reports_rejection_without_leaking_secrets(provider: FakeProvider) -> None:
    provider.token_status = 400
    provider.token_body = {
        "error": "invalid_grant",
        "error_description": f"Code {CODE} was already used by {CLIENT_SECRET}",
    }

    with pytest.raises(OidcError) as excinfo:
        _exchange(provider.client())

    message = str(excinfo.value)
    assert "status=400 error=invalid_grant" in message
    assert CODE not in message
    assert CLIENT_SECRET not in message
    assert CODE_VERIFIER not in message


def test_exchange_code_rejects_response_without_id_token(provider: FakeProvider) -> None:
    provider.token_body = {"access_token": "access-token-value"}

    with pytest.raises(OidcError, match="no ID token"):
        _exchange(provider.client())


def test_provider_metadata_with_another_issuer_is_rejected(provider: FakeProvider) -> None:
    provider.metadata["issuer"] = "https://attacker.example.test"

    with pytest.raises(OidcError, match="issuer does not match"):
        provider.client().authorization_url(state="s", nonce=NONCE, code_verifier=CODE_VERIFIER)


def test_unreachable_provider_raises_oidc_error() -> None:
    def fail(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    client = OidcClient(SETTINGS, httpx2.Client(transport=httpx2.MockTransport(fail)))

    with pytest.raises(OidcError, match="ConnectError"):
        client.authorization_url(state="s", nonce=NONCE, code_verifier=CODE_VERIFIER)


LOOPBACK_SETTINGS = OidcSettings(
    issuer="http://127.0.0.1:8080/realms/ati",
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    redirect_uri="http://localhost:8000/auth/callback",
    allow_loopback_http=True,
)


def _settings(**overrides: Any) -> OidcSettings:
    values: dict[str, Any] = {
        "issuer": ISSUER,
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "redirect_uri": REDIRECT_URI,
    }
    return OidcSettings(**{**values, **overrides})


@pytest.mark.parametrize("field", ["issuer", "redirect_uri"])
@pytest.mark.parametrize(
    ("url", "allow_loopback_http"),
    [
        ("http://idp.example.test/realms/ati", False),
        ("http://idp.example.test/realms/ati", True),
        ("http://localhost:8080/realms/ati", False),
        ("http://127.0.0.1:8080/realms/ati", False),
        ("http://localhost.attacker.test/realms/ati", True),
        ("http://127.0.0.1.attacker.test/realms/ati", True),
        ("http://10.0.0.5/realms/ati", True),
        ("ftp://idp.example.test/realms/ati", False),
        ("idp.example.test/realms/ati", False),
        ("https://user:password@idp.example.test/realms/ati", False),
    ],
    ids=[
        "http",
        "http-with-loopback-exception",
        "loopback-http-without-exception",
        "loopback-ip-http-without-exception",
        "localhost-lookalike",
        "loopback-ip-lookalike",
        "private-network-http",
        "other-scheme",
        "relative",
        "credentials",
    ],
)
def test_settings_reject_untrusted_urls(field: str, url: str, allow_loopback_http: bool) -> None:
    with pytest.raises(ValueError, match="must"):
        _settings(**{field: url, "allow_loopback_http": allow_loopback_http})


@pytest.mark.parametrize(
    "url",
    ["http://localhost:8080/realms/ati", "http://127.0.0.1/realms/ati", "http://[::1]:8080/x"],
)
def test_settings_allow_loopback_http_only_with_explicit_exception(url: str) -> None:
    settings = _settings(issuer=url, redirect_uri=url, allow_loopback_http=True)

    assert settings.issuer == url


def test_settings_from_environment_reject_http_issuer_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OIDC_ISSUER", "http://localhost:8080/realms/ati")
    monkeypatch.setenv("OIDC_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("OIDC_CLIENT_SECRET", CLIENT_SECRET)
    monkeypatch.setenv("OIDC_REDIRECT_URI", "http://localhost:8000/auth/callback")
    monkeypatch.delenv("OIDC_ALLOW_LOOPBACK_HTTP", raising=False)
    get_oidc_settings.cache_clear()
    try:
        with pytest.raises(ValueError, match="OIDC issuer must use HTTPS"):
            get_oidc_settings()

        monkeypatch.setenv("OIDC_ALLOW_LOOPBACK_HTTP", "true")
        get_oidc_settings.cache_clear()
        assert get_oidc_settings().allow_loopback_http is True
    finally:
        get_oidc_settings.cache_clear()


@pytest.mark.parametrize("endpoint", ["authorization_endpoint", "token_endpoint", "jwks_uri"])
@pytest.mark.parametrize(
    "url",
    [
        "http://idp.example.test/realms/ati/endpoint",
        "http://127.0.0.1/realms/ati/endpoint",
        "/realms/ati/endpoint",
        "javascript:alert(1)",
    ],
    ids=["http", "loopback-http-without-exception", "relative", "other-scheme"],
)
def test_untrusted_discovered_endpoint_is_rejected_before_use(
    provider: FakeProvider, endpoint: str, url: str
) -> None:
    provider.metadata[endpoint] = url
    provider.issue()
    client = provider.client()

    with pytest.raises(OidcError, match=f"Provider metadata is untrusted: The {endpoint} must"):
        client.authorization_url(state="s", nonce=NONCE, code_verifier=CODE_VERIFIER)
    with pytest.raises(OidcError, match="untrusted"):
        _exchange(client)

    assert provider.requested_urls == [f"{ISSUER}/.well-known/openid-configuration"] * 2
    assert provider.token_requests == []


def test_loopback_http_endpoint_is_rejected_for_https_provider(provider: FakeProvider) -> None:
    # The loopback exception does not let a remote provider point the client at loopback HTTP.
    provider.metadata["token_endpoint"] = "http://127.0.0.1:8080/token"
    provider.issue()

    with pytest.raises(OidcError, match="token_endpoint must use HTTPS"):
        _exchange(provider.client())


def test_loopback_http_provider_works_with_explicit_exception() -> None:
    provider = FakeProvider(LOOPBACK_SETTINGS)
    provider.issue()

    identity = _exchange(provider.client())

    assert identity.issuer == LOOPBACK_SETTINGS.issuer
    assert len(provider.token_requests) == 1


POST_LOGOUT_REDIRECT_URI = "https://ati.example.test/login?logged_out=1"


def _logout_provider(**metadata: Any) -> FakeProvider:
    provider = FakeProvider(_settings(post_logout_redirect_uri=POST_LOGOUT_REDIRECT_URI))
    provider.metadata.update(metadata)
    return provider


def test_end_session_url_follows_rp_initiated_logout() -> None:
    provider = _logout_provider(end_session_endpoint=f"{ISSUER}/logout")

    url = provider.client().end_session_url()

    assert url is not None
    parts = urlsplit(url)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == f"{ISSUER}/logout"
    assert parse_qs(parts.query) == {
        "client_id": [CLIENT_ID],
        "post_logout_redirect_uri": [POST_LOGOUT_REDIRECT_URI],
    }
    assert CLIENT_SECRET not in url


def test_end_session_url_is_none_without_post_logout_redirect_uri(provider: FakeProvider) -> None:
    provider.metadata["end_session_endpoint"] = f"{ISSUER}/logout"

    assert provider.client().end_session_url() is None
    # Without a post-logout redirect URI, the provider is not contacted at all.
    assert provider.requested_urls == []


def test_end_session_url_is_none_when_provider_does_not_support_logout() -> None:
    assert _logout_provider().client().end_session_url() is None


@pytest.mark.parametrize(
    "endpoint",
    ["http://idp.example.test/logout", "javascript:alert(1)", "/logout", 42],
    ids=["http", "other-scheme", "relative", "not-a-string"],
)
def test_end_session_url_rejects_invalid_endpoint(endpoint: object) -> None:
    client = _logout_provider(end_session_endpoint=endpoint).client()

    with pytest.raises(OidcError, match="end_session_endpoint"):
        client.end_session_url()


@pytest.mark.parametrize(
    "url",
    ["http://ati.example.test/login", "http://localhost:5173/login", "/login"],
    ids=["http", "loopback-http-without-exception", "relative"],
)
def test_settings_reject_untrusted_post_logout_redirect_uri(url: str) -> None:
    with pytest.raises(ValueError, match="post-logout redirect URI must"):
        _settings(post_logout_redirect_uri=url)


def test_token_endpoint_redirect_is_not_followed(provider: FakeProvider) -> None:
    provider.token_status = 307
    provider.token_headers = {"Location": "http://attacker.example.test/token"}

    with pytest.raises(OidcError, match="status=307"):
        _exchange(provider.client())

    assert not any("attacker" in url for url in provider.requested_urls)


def test_default_http_client_does_not_follow_redirects() -> None:
    client = OidcClient(SETTINGS)

    assert client._http.follow_redirects is False
