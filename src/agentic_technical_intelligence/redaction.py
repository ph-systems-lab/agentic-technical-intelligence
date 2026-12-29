"""Best-effort redaction of secrets from structured values and free text.

Secrets must not enter diagnostic data in the first place: data producers
record structured failure reasons and sanitized messages, never credentials,
tokens, or raw connection strings. Redaction is defense in depth against
accidental exposure. It is applied where data leaves the application's
control: to every string a customer data tool returns, and again to tool
results before they are stored as evidence or shown to the model.

Redaction recognizes secrets by structure, label, or well-known format:

- User information in URLs, removed structurally, and URL query parameters
  with secret names.
- Values labeled as secrets, such as ``password=...``, ``"api_key": "..."``,
  or ``Authorization: ...``.
- HTTP ``Bearer`` and ``Basic`` credentials, PEM private keys, and tokens in
  well-known formats, such as JSON Web Tokens and AWS access key IDs.

Known limitations: it cannot detect a secret that has neither a label nor a
recognizable format, such as a bare random string in a sentence; a URL whose
password contains ``/``, ``?``, or ``#`` is not parsed and relies on the
pattern fallback; and a value labeled as a secret, such as ``signature:
invalid``, is redacted even when it is not one. It is not a data-loss
prevention system and must not be relied on in place of the ingestion
contract above.
"""

import base64
import binascii
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import SplitResult, unquote_plus, urlsplit, urlunsplit

REDACTED = "[redacted]"

# Names of keys whose values are secrets, compared without case or separators, so
# ``api_key``, ``apiKey``, and ``API-Key`` all match ``apikey``. Matching exact names,
# not substrings, keeps fields such as ``token_count`` visible.
SECRET_KEY_NAMES = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "clientsecret",
        "apikey",
        "apisecret",
        "token",
        "accesstoken",
        "refreshtoken",
        "idtoken",
        "apitoken",
        "authtoken",
        "bearertoken",
        "sessiontoken",
        "sessionid",
        "credential",
        "credentials",
        "authorization",
        "privatekey",
        "cookie",
        "setcookie",
    }
)
# Labels of secrets in free text that are not also key names of structured results.
_SECRET_TEXT_LABELS = SECRET_KEY_NAMES | {"pwd", "sig", "signature"}

_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s\"'<>]+", re.IGNORECASE)
# ``label=value``, ``label: value``, or ``"label": "value"``. A quoted value may contain
# escaped quotes and runs to its closing quote or the end of the line; an unquoted one
# runs to whitespace or punctuation. An ``Authorization`` value keeps its scheme with it.
_LABELED_VALUE = re.compile(
    r"""(?P<label>\b[A-Za-z][\w-]*)["']?\s*[:=]\s*"""
    # A lookahead, so a label inside another label's value, as in
    # ``user: password=...``, is still found.
    r"""(?=(?P<value>"(?:[^"\\\n]|\\.)*"?|'(?:[^'\\\n]|\\.)*'?"""
    r"""|(?:(?:bearer|basic)\s+)?[^\s"',;&)]+))""",
    re.IGNORECASE,
)
_AUTHORIZATION = re.compile(
    r"\b(?P<scheme>bearer|basic)(?P<space>\s+)(?P<credentials>[\w.~+/=-]+)", re.IGNORECASE
)
# Credentials recognizable by their format alone.
_SECRET_PATTERNS = (
    # Fallback for URL user information that ``urlsplit`` cannot parse.
    re.compile(r"(?<=://)[^\s/@:]+:[^\s/@]+(?=@)"),
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)", re.S
    ),
    # JSON Web Tokens.
    re.compile(r"\beyJ[\w-]{5,}\.[\w-]{5,}\.[\w-]{5,}"),
    # AWS access key IDs, and GitHub, Slack, and Stripe tokens.
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,}"),
    # Full API keys of this product; non-secret display prefixes, such as
    # ``ak_live_3f9a``, are shorter.
    re.compile(r"\bak_(?:live|test)_[A-Za-z0-9]{20,}"),
)


def is_secret_key(key: str) -> bool:
    """Return whether a structured value's key names a secret, such as ``api_key``."""
    return re.sub(r"[^a-z0-9]", "", key.lower()) in SECRET_KEY_NAMES


def _is_secret_label(label: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", label.lower())
    # A suffix match also covers labels such as ``db_password``, while ``token_count``
    # ends with another word and is kept.
    return any(normalized.endswith(name) for name in _SECRET_TEXT_LABELS)


def _redact_query(query: str) -> str:
    parameters = []
    for parameter in query.split("&"):
        name, separator, _ = parameter.partition("=")
        # The name is classified decoded, so ``api%5Fkey`` is ``api_key``, and kept as written.
        is_secret = separator and _is_secret_label(unquote_plus(name))
        parameters.append(f"{name}={REDACTED}" if is_secret else parameter)
    return "&".join(parameters)


def _strip_url_credentials(match: re.Match[str]) -> str:
    url = match[0]
    try:
        parts: SplitResult = urlsplit(url)
    except ValueError:
        return url
    netloc = parts.netloc
    if "@" in netloc:
        netloc = f"{REDACTED}@{netloc.rpartition('@')[2]}"
    stripped = urlunsplit(parts._replace(netloc=netloc, query=_redact_query(parts.query)))
    # ``urlunsplit`` drops an empty query's ``?``; keep the original text if nothing changed.
    return url if stripped.rstrip("?") == url.rstrip("?") else stripped


def _redact_labeled_values(text: str) -> str:
    parts = []
    redacted_until = 0
    for match in _LABELED_VALUE.finditer(text):
        # A label inside an already redacted value is redacted with it.
        if match.start() < redacted_until or not _is_secret_label(match["label"]):
            continue
        value = match["value"]
        quote = value[0] if value[0] in "\"'" else ""
        parts += [text[redacted_until : match.end()], f"{quote}{REDACTED}{quote}"]
        redacted_until = match.end() + len(value)
    parts.append(text[redacted_until:])
    return "".join(parts)


def _is_basic_credentials(value: str) -> bool:
    """Return whether a value is Base64 of ``user:password``, as Basic authentication sends."""
    try:
        decoded = base64.b64decode(value + "=" * (-len(value) % 4), validate=True).decode()
    except (binascii.Error, UnicodeDecodeError):
        return False
    return ":" in decoded and decoded.isprintable()


def _redact_authorization(match: re.Match[str]) -> str:
    credentials = match["credentials"]
    if match["scheme"].lower() == "basic":
        is_secret = _is_basic_credentials(credentials)
    else:
        # Words such as "Bearer authentication" are kept; tokens are long or contain digits.
        is_secret = len(credentials) >= 16 or (
            len(credentials) >= 8 and any(char.isdigit() for char in credentials)
        )
    if not is_secret:
        return match[0]
    return f"{match['scheme']}{match['space']}{REDACTED}"


def redact_secret_text(text: str) -> str:
    """Return free text with recognized secrets replaced by ``REDACTED``.

    Keeps the rest of the text, so an error message stays useful. Repeated
    redaction changes nothing. Best effort; see the module's limitations.

    Args:
        text: Untrusted free text, such as an error message or a name.

    Returns:
        The text with recognized secrets redacted.
    """
    text = _URL.sub(_strip_url_credentials, text)
    text = _redact_labeled_values(text)
    text = _AUTHORIZATION.sub(_redact_authorization, text)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def redact_text_values(value: Any) -> Any:
    """Return a copy of a JSON-like value with every string passed through ``redact_secret_text``.

    Keys and non-string values, such as IDs and times, are unchanged.

    Args:
        value: A JSON-like value, such as a dumped tool result.

    Returns:
        The value with its strings redacted.
    """
    if isinstance(value, Mapping):
        return {key: redact_text_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_text_values(item) for item in value]
    if isinstance(value, str):
        return redact_secret_text(value)
    return value


def redact_secrets(value: Any) -> Any:
    """Return a copy of a JSON value with secret-named keys and secret-shaped text redacted.

    Args:
        value: A JSON value, such as a tool's structured result.

    Returns:
        The value, with every value under a key in ``SECRET_KEY_NAMES``, such
        as ``password`` or ``api_token``, at any depth, replaced by ``REDACTED``,
        and every other string passed through ``redact_secret_text``.
    """
    if isinstance(value, Mapping):
        return {
            key: REDACTED if is_secret_key(str(key)) else redact_secrets(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    return redact_text_values(value)
