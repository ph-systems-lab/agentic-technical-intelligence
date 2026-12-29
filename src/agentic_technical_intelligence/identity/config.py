"""Authentication configuration read from the environment."""

import ipaddress
import os
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cache
from urllib.parse import urlsplit

OIDC_ISSUER_ENV_VAR = "OIDC_ISSUER"
OIDC_CLIENT_ID_ENV_VAR = "OIDC_CLIENT_ID"
OIDC_CLIENT_SECRET_ENV_VAR = "OIDC_CLIENT_SECRET"
OIDC_REDIRECT_URI_ENV_VAR = "OIDC_REDIRECT_URI"
OIDC_ALLOW_LOOPBACK_HTTP_ENV_VAR = "OIDC_ALLOW_LOOPBACK_HTTP"
OIDC_POST_LOGOUT_REDIRECT_URI_ENV_VAR = "OIDC_POST_LOGOUT_REDIRECT_URI"
SESSION_LIFETIME_ENV_VAR = "SESSION_LIFETIME_SECONDS"
SESSION_COOKIE_SECURE_ENV_VAR = "SESSION_COOKIE_SECURE"
POST_LOGIN_REDIRECT_PATH_ENV_VAR = "POST_LOGIN_REDIRECT_PATH"
LOGIN_ERROR_REDIRECT_PATH_ENV_VAR = "LOGIN_ERROR_REDIRECT_PATH"

DEFAULT_SESSION_LIFETIME = timedelta(hours=8)
DEFAULT_POST_LOGIN_REDIRECT_PATH = "/auth/me"

_TRUE_VALUES = {"true", "1", "yes"}
_FALSE_VALUES = {"false", "0", "no"}


def is_loopback_host(host: str) -> bool:
    """Return whether a host is ``localhost`` or a loopback IP address.

    Args:
        host: A URL's host name, without brackets for IPv6 addresses.

    Returns:
        ``True`` if the host refers to the local machine's loopback interface.
    """
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_trusted_url(url: str, description: str, *, allow_loopback_http: bool) -> None:
    """Reject URLs that OIDC secrets must not be sent to.

    HTTPS URLs are trusted. Plain HTTP is trusted only when
    ``allow_loopback_http`` is true and the host is ``localhost`` or a loopback
    IP address, for local development against a provider on the same machine.

    Args:
        url: The URL to check.
        description: What the URL is, for the error message.
        allow_loopback_http: Whether to allow plain HTTP to loopback hosts.

    Raises:
        ValueError: If the URL is not trusted.
    """
    parts = urlsplit(url)
    host = parts.hostname
    if not host:
        raise ValueError(f"The {description} must be an absolute URL.")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"The {description} must not contain credentials.")
    if parts.scheme == "https":
        return
    if parts.scheme == "http" and allow_loopback_http and is_loopback_host(host):
        return
    raise ValueError(
        f"The {description} must use HTTPS; plain HTTP is allowed only for loopback hosts "
        f"when {OIDC_ALLOW_LOOPBACK_HTTP_ENV_VAR} is true."
    )


@dataclass(frozen=True)
class OidcSettings:
    """Connection settings for the OIDC provider.

    Attributes:
        issuer: The provider's issuer identifier; discovery metadata is read from
            ``<issuer>/.well-known/openid-configuration``.
        client_id: This application's client ID at the provider.
        client_secret: This application's client secret at the provider.
        redirect_uri: The callback URL registered at the provider.
        allow_loopback_http: Whether the issuer, redirect URI, post-logout redirect
            URI, and provider endpoints may use plain HTTP to loopback hosts. For local
            development only.
        post_logout_redirect_uri: Where the provider sends the browser after ending
            its session at logout, registered at the provider. ``None`` disables
            provider logout, so logging out ends only the application session.

    Raises:
        ValueError: If the issuer, redirect URI, or post-logout redirect URI is not
            a trusted URL.
    """

    issuer: str
    client_id: str
    client_secret: str = field(repr=False)
    redirect_uri: str
    allow_loopback_http: bool = False
    post_logout_redirect_uri: str | None = None

    def __post_init__(self) -> None:
        urls = [(self.issuer, "OIDC issuer"), (self.redirect_uri, "redirect URI")]
        if self.post_logout_redirect_uri is not None:
            urls.append((self.post_logout_redirect_uri, "post-logout redirect URI"))
        for url, description in urls:
            require_trusted_url(url, description, allow_loopback_http=self.allow_loopback_http)


@dataclass(frozen=True)
class SessionSettings:
    """Settings for browser sessions.

    Attributes:
        lifetime: How long a session stays valid after login.
        cookie_secure: Whether session cookies are sent over HTTPS only.
        post_login_redirect_path: The local path the browser is sent to after a
            successful login, such as the frontend's start page.
        login_error_redirect_path: The local path the browser is sent to when a
            login fails at the callback, such as the frontend's login page. ``None``
            returns an error response instead.

    Raises:
        ValueError: If a redirect path is not a local path.
    """

    lifetime: timedelta = DEFAULT_SESSION_LIFETIME
    cookie_secure: bool = True
    post_login_redirect_path: str = DEFAULT_POST_LOGIN_REDIRECT_PATH
    login_error_redirect_path: str | None = None

    def __post_init__(self) -> None:
        require_local_path(self.post_login_redirect_path, POST_LOGIN_REDIRECT_PATH_ENV_VAR)
        if self.login_error_redirect_path is not None:
            require_local_path(self.login_error_redirect_path, LOGIN_ERROR_REDIRECT_PATH_ENV_VAR)


def require_local_path(path: str, name: str) -> None:
    """Reject redirect targets that could leave this application's origin.

    Args:
        path: The redirect target to check.
        name: The setting's name, for the error message.

    Raises:
        ValueError: If the target is not an absolute path on this origin.
    """
    parts = urlsplit(path)
    # Browsers treat "//host" and "/\\host" as other origins, and strip control characters.
    is_local = (
        path.startswith("/")
        and not path.startswith("//")
        and "\\" not in path
        and path.isprintable()
        and not parts.scheme
        and not parts.netloc
    )
    if not is_local:
        raise ValueError(f"{name} must be a path on this origin starting with /, got {path!r}.")


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"The {name} environment variable is not set.")
    return value


@cache
def get_oidc_settings() -> OidcSettings:
    """Return the OIDC settings configured in the environment.

    ``OIDC_ALLOW_LOOPBACK_HTTP`` defaults to false. ``OIDC_POST_LOGOUT_REDIRECT_URI``
    is optional; without it, logout does not end the provider session.

    Returns:
        The OIDC provider settings.

    Raises:
        RuntimeError: If a required ``OIDC_*`` variable is not set or is empty.
        ValueError: If a configured value is invalid, including an issuer or
            redirect URI that is not HTTPS.
    """
    raw_allow_http = os.environ.get(OIDC_ALLOW_LOOPBACK_HTTP_ENV_VAR)
    return OidcSettings(
        issuer=_require(OIDC_ISSUER_ENV_VAR),
        client_id=_require(OIDC_CLIENT_ID_ENV_VAR),
        client_secret=_require(OIDC_CLIENT_SECRET_ENV_VAR),
        redirect_uri=_require(OIDC_REDIRECT_URI_ENV_VAR),
        allow_loopback_http=_parse_bool(OIDC_ALLOW_LOOPBACK_HTTP_ENV_VAR, raw_allow_http)
        if raw_allow_http
        else False,
        post_logout_redirect_uri=os.environ.get(OIDC_POST_LOGOUT_REDIRECT_URI_ENV_VAR) or None,
    )


def _parse_lifetime(raw: str) -> timedelta:
    if not raw.isdigit() or int(raw) == 0:
        raise ValueError(f"{SESSION_LIFETIME_ENV_VAR} must be a positive integer, got {raw!r}.")
    return timedelta(seconds=int(raw))


def _parse_bool(name: str, raw: str) -> bool:
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be true or false, got {raw!r}.")


@cache
def get_session_settings() -> SessionSettings:
    """Return the session settings configured in the environment.

    ``SESSION_LIFETIME_SECONDS`` defaults to eight hours. ``SESSION_COOKIE_SECURE``
    defaults to true; set it to false only for local development over plain HTTP.
    ``POST_LOGIN_REDIRECT_PATH`` defaults to ``/auth/me``. ``LOGIN_ERROR_REDIRECT_PATH``
    is optional; without it, failed logins return a ``401`` response.

    Returns:
        The session settings.

    Raises:
        ValueError: If a configured value is invalid.
    """
    raw_lifetime = os.environ.get(SESSION_LIFETIME_ENV_VAR)
    raw_secure = os.environ.get(SESSION_COOKIE_SECURE_ENV_VAR)
    return SessionSettings(
        lifetime=_parse_lifetime(raw_lifetime) if raw_lifetime else DEFAULT_SESSION_LIFETIME,
        cookie_secure=_parse_bool(SESSION_COOKIE_SECURE_ENV_VAR, raw_secure)
        if raw_secure
        else True,
        post_login_redirect_path=os.environ.get(POST_LOGIN_REDIRECT_PATH_ENV_VAR)
        or DEFAULT_POST_LOGIN_REDIRECT_PATH,
        login_error_redirect_path=os.environ.get(LOGIN_ERROR_REDIRECT_PATH_ENV_VAR) or None,
    )
