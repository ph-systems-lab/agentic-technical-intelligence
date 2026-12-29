"""OpenID Connect client for the authorization code flow with PKCE."""

import base64
import hashlib
import logging
import secrets
from dataclasses import dataclass
from functools import cache
from typing import Any
from urllib.parse import quote, urlencode

import httpx2
import jwt

from agentic_technical_intelligence.identity.config import (
    OidcSettings,
    get_oidc_settings,
    require_trusted_url,
)

logger = logging.getLogger(__name__)

SCOPES = "openid email profile"
HTTP_TIMEOUT_SECONDS = 10
# Tolerated clock difference between this application and the provider.
CLOCK_SKEW_LEEWAY_SECONDS = 60
# Only asymmetric algorithms: symmetric ones would make the client secret a signing key.
ALLOWED_ID_TOKEN_ALGORITHMS = [
    "RS256",
    "RS384",
    "RS512",
    "PS256",
    "PS384",
    "PS512",
    "ES256",
    "ES384",
    "ES512",
    "EdDSA",
]
_ENDPOINT_METADATA = ("authorization_endpoint", "token_endpoint", "jwks_uri")
_REQUIRED_METADATA = ("issuer", *_ENDPOINT_METADATA)


class OidcError(Exception):
    """Authentication with the OIDC provider failed.

    Messages never contain tokens, codes, or credentials.
    """


@dataclass(frozen=True)
class OidcIdentity:
    """Identity claims taken from a validated ID token.

    Attributes:
        issuer: The token's ``iss`` claim.
        subject: The token's ``sub`` claim, unique and stable within the issuer.
        email: The ``email`` claim, if present.
        display_name: The ``name`` claim, if present.
    """

    issuer: str
    subject: str
    email: str | None
    display_name: str | None


def generate_secret() -> str:
    """Return a new URL-safe random value with 256 bits of entropy."""
    return secrets.token_urlsafe(32)


def code_challenge(code_verifier: str) -> str:
    """Return the PKCE ``S256`` code challenge for a code verifier.

    Args:
        code_verifier: The PKCE code verifier.

    Returns:
        The unpadded base64url-encoded SHA-256 digest of the verifier.
    """
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _optional_string(claims: dict[str, Any], name: str) -> str | None:
    value = claims.get(name)
    return value if isinstance(value, str) and value else None


class OidcClient:
    """Client for one OIDC provider, using a confidential client with PKCE.

    Provider metadata and signing keys are fetched on first use and cached.
    Signing keys are refetched once when an ID token uses an unknown key.
    """

    def __init__(self, settings: OidcSettings, http_client: httpx2.Client | None = None) -> None:
        self._settings = settings
        # Redirects are never followed, so a trusted endpoint cannot forward secrets elsewhere.
        self._http = http_client or httpx2.Client(
            timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=False
        )
        self._metadata: dict[str, Any] | None = None
        self._jwks: jwt.PyJWKSet | None = None

    def authorization_url(self, *, state: str, nonce: str, code_verifier: str) -> str:
        """Return the provider URL that starts a login.

        Args:
            state: The OAuth ``state`` value that binds the callback to this login.
            nonce: The value the provider must echo in the ID token.
            code_verifier: The PKCE code verifier; only its challenge is sent.

        Returns:
            The authorization endpoint URL with the request parameters.

        Raises:
            OidcError: If the provider metadata cannot be retrieved or is invalid.
        """
        params = {
            "response_type": "code",
            "client_id": self._settings.client_id,
            "redirect_uri": self._settings.redirect_uri,
            "scope": SCOPES,
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge(code_verifier),
            "code_challenge_method": "S256",
        }
        endpoint = self._get_metadata()["authorization_endpoint"]
        separator = "&" if "?" in endpoint else "?"
        return f"{endpoint}{separator}{urlencode(params)}"

    def end_session_url(self) -> str | None:
        """Return the provider URL that ends the browser's provider session at logout.

        Implements OpenID Connect RP-Initiated Logout 1.0 without ``id_token_hint``,
        because ID tokens are not stored; ``client_id`` identifies this application,
        and the provider may ask the engineer to confirm.

        Returns:
            The ``end_session_endpoint`` URL with ``client_id`` and
            ``post_logout_redirect_uri``, or ``None`` if no post-logout redirect URI
            is configured or the provider does not support RP-initiated logout.

        Raises:
            OidcError: If the provider metadata cannot be retrieved, or its
                ``end_session_endpoint`` is invalid or untrusted.
        """
        post_logout_redirect_uri = self._settings.post_logout_redirect_uri
        if post_logout_redirect_uri is None:
            return None
        endpoint = self._get_metadata().get("end_session_endpoint")
        if endpoint is None:
            return None
        if not isinstance(endpoint, str):
            raise OidcError("Provider metadata end_session_endpoint is not a string.")
        try:
            require_trusted_url(
                endpoint,
                "end_session_endpoint",
                allow_loopback_http=self._settings.allow_loopback_http,
            )
        except ValueError as exc:
            raise OidcError(f"Provider metadata is untrusted: {exc}") from exc
        params = {
            "client_id": self._settings.client_id,
            "post_logout_redirect_uri": post_logout_redirect_uri,
        }
        separator = "&" if "?" in endpoint else "?"
        return f"{endpoint}{separator}{urlencode(params)}"

    def exchange_code(self, *, code: str, code_verifier: str, nonce: str) -> OidcIdentity:
        """Exchange an authorization code and return the validated identity.

        Args:
            code: The authorization code from the callback.
            code_verifier: The PKCE code verifier of this login.
            nonce: The nonce sent with this login's authorization request.

        Returns:
            The identity from the validated ID token.

        Raises:
            OidcError: If the exchange fails or the ID token is invalid.
        """
        tokens = self._request_tokens(code, code_verifier)
        id_token = tokens.get("id_token")
        if not isinstance(id_token, str):
            raise OidcError("Token response has no ID token.")
        return self._validate_id_token(id_token, nonce)

    def _get_json(self, url: str, description: str) -> dict[str, Any]:
        try:
            response = self._http.get(url)
            response.raise_for_status()
            body = response.json()
        except (httpx2.HTTPError, ValueError) as exc:
            raise OidcError(f"Could not retrieve the {description}: {type(exc).__name__}.") from exc
        if not isinstance(body, dict):
            raise OidcError(f"The {description} is not a JSON object.")
        return body

    def _get_metadata(self) -> dict[str, Any]:
        if self._metadata is not None:
            return self._metadata
        url = f"{self._settings.issuer.rstrip('/')}/.well-known/openid-configuration"
        metadata = self._get_json(url, "provider metadata")
        missing = [name for name in _REQUIRED_METADATA if not isinstance(metadata.get(name), str)]
        if missing:
            raise OidcError(f"Provider metadata is missing: {', '.join(missing)}.")
        if metadata["issuer"] != self._settings.issuer:
            raise OidcError("Provider metadata issuer does not match the configured issuer.")
        # The token endpoint receives the client secret, code, and PKCE verifier, and the other
        # endpoints are trusted for the login redirect and the ID token signing keys.
        for name in _ENDPOINT_METADATA:
            try:
                require_trusted_url(
                    metadata[name], name, allow_loopback_http=self._settings.allow_loopback_http
                )
            except ValueError as exc:
                raise OidcError(f"Provider metadata is untrusted: {exc}") from exc
        self._metadata = metadata
        logger.info("OIDC provider metadata loaded: issuer=%s", self._settings.issuer)
        return metadata

    def _request_tokens(self, code: str, code_verifier: str) -> dict[str, Any]:
        # client_secret_basic requires form-encoding the credentials (RFC 6749, section 2.3.1).
        auth = httpx2.BasicAuth(
            quote(self._settings.client_id, safe=""), quote(self._settings.client_secret, safe="")
        )
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self._settings.redirect_uri,
            "code_verifier": code_verifier,
        }
        token_endpoint = self._get_metadata()["token_endpoint"]
        try:
            response = self._http.post(token_endpoint, data=data, auth=auth)
        except httpx2.HTTPError as exc:
            raise OidcError(f"Token request failed: {type(exc).__name__}.") from exc
        if response.status_code != 200:
            # Only the standard error code is reported; the body may echo request values.
            raise OidcError(
                f"Token request was rejected: status={response.status_code} "
                f"error={_error_code(response)}."
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise OidcError("Token response is not valid JSON.") from exc
        if not isinstance(body, dict):
            raise OidcError("Token response is not a JSON object.")
        return body

    def _signing_key(self, id_token: str) -> jwt.PyJWK:
        try:
            key_id = jwt.get_unverified_header(id_token).get("kid")
        except jwt.InvalidTokenError as exc:
            raise OidcError("ID token is malformed.") from exc
        for refresh in (False, True):
            key = self._find_key(key_id, refresh=refresh)
            if key is not None:
                return key
        raise OidcError("ID token is signed with an unknown key.")

    def _find_key(self, key_id: str | None, *, refresh: bool) -> jwt.PyJWK | None:
        if self._jwks is None or refresh:
            jwks = self._get_json(self._get_metadata()["jwks_uri"], "provider signing keys")
            try:
                self._jwks = jwt.PyJWKSet.from_dict(jwks)
            except jwt.PyJWTError as exc:
                raise OidcError("Provider signing keys are invalid.") from exc
        signing_keys = [key for key in self._jwks.keys if key.public_key_use in (None, "sig")]
        if key_id is None:
            return signing_keys[0] if len(signing_keys) == 1 else None
        return next((key for key in signing_keys if key.key_id == key_id), None)

    def _validate_id_token(self, id_token: str, nonce: str) -> OidcIdentity:
        key = self._signing_key(id_token)
        try:
            claims = jwt.decode(
                id_token,
                key=key,
                algorithms=ALLOWED_ID_TOKEN_ALGORITHMS,
                audience=self._settings.client_id,
                issuer=self._settings.issuer,
                leeway=CLOCK_SKEW_LEEWAY_SECONDS,
                options={"require": ["iss", "sub", "aud", "exp", "iat", "nonce"]},
            )
        except jwt.InvalidTokenError as exc:
            raise OidcError(f"ID token is invalid: {type(exc).__name__}.") from exc
        if not isinstance(claims["nonce"], str) or not secrets.compare_digest(
            claims["nonce"].encode(), nonce.encode()
        ):
            raise OidcError("ID token nonce does not match the login request.")
        if "azp" in claims and claims["azp"] != self._settings.client_id:
            raise OidcError("ID token was issued to another client.")
        subject = claims["sub"]
        if not isinstance(subject, str) or not subject:
            raise OidcError("ID token subject is invalid.")
        return OidcIdentity(
            issuer=claims["iss"],
            subject=subject,
            email=_optional_string(claims, "email"),
            display_name=_optional_string(claims, "name"),
        )


def _error_code(response: httpx2.Response) -> str:
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return "unknown"
    return error if isinstance(error, str) and error.replace("_", "").isalpha() else "unknown"


@cache
def get_oidc_client() -> OidcClient:
    """Return the process-wide OIDC client for the configured provider.

    Returns:
        The OIDC client.

    Raises:
        RuntimeError: If a required ``OIDC_*`` variable is not set or is empty.
    """
    return OidcClient(get_oidc_settings())
