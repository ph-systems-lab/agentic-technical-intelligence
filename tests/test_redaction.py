import pytest

from agentic_technical_intelligence.redaction import (
    REDACTED,
    redact_secret_text,
    redact_secrets,
    redact_text_values,
)


def test_values_of_secret_keys_are_redacted_at_any_depth() -> None:
    result = {
        "reference": "CUST-1001",
        "password": "hunter2",
        "integration": {"API-Key": "k-123", "accessToken": "t-456", "region": "eu"},
        "users": [{"name": "Ada", "client_secret": "s-789"}],
    }

    assert redact_secrets(result) == {
        "reference": "CUST-1001",
        "password": REDACTED,
        "integration": {"API-Key": REDACTED, "accessToken": REDACTED, "region": "eu"},
        "users": [{"name": "Ada", "client_secret": REDACTED}],
    }


@pytest.mark.parametrize(
    "key",
    ["token_count", "tokens", "secret_santa", "password_last_changed_at", "credential_type"],
)
def test_fields_merely_containing_secret_words_are_kept(key: str) -> None:
    assert redact_secrets({key: 42}) == {key: 42}


def test_redaction_does_not_modify_the_original() -> None:
    result = {"nested": {"password": "hunter2"}}

    redact_secrets(result)

    assert result == {"nested": {"password": "hunter2"}}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "SFTP login failed for user acme: password=hunter2; check the host.",
            "SFTP login failed for user acme: password=[redacted]; check the host.",
        ),
        (
            "Could not connect to postgresql://etl:S3cr3t!@db.internal:5432/orders.",
            "Could not connect to postgresql://[redacted]@db.internal:5432/orders.",
        ),
        (
            'CRM replied {"error": "invalid_grant", "refresh_token": "1//0gAbC-xyz"}',
            'CRM replied {"error": "invalid_grant", "refresh_token": "[redacted]"}',
        ),
        (
            "Upstream rejected Authorization: Bearer abcd1234efgh5678; reconnect the CRM.",
            "Upstream rejected Authorization: [redacted]; reconnect the CRM.",
        ),
        (
            "401 for Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl (token expired)",
            "401 for Bearer [redacted] (token expired)",
        ),
        (
            "GET https://crm.example.com/v1?access_token=abc123&page=2 returned 401",
            "GET https://crm.example.com/v1?access_token=[redacted]&page=2 returned 401",
        ),
        (
            "S3 import failed for key AKIAIOSFODNN7EXAMPLE: AccessDenied",
            "S3 import failed for key [redacted]: AccessDenied",
        ),
        ("Rejected key ak_live_3f9a8b7c6d5e4f3a2b1c0d9e", "Rejected key [redacted]"),
        ("db_password = 'two words' was rejected", "db_password = '[redacted]' was rejected"),
        (
            "Key file: -----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY----- bad",
            "Key file: [redacted] bad",
        ),
        ("GitHub said ghp_abcdefghijklmnopqrstuvwxyz0123456789", "GitHub said [redacted]"),
    ],
    ids=[
        "labeled-password",
        "url-credentials",
        "json-token",
        "authorization-header",
        "jwt",
        "query-parameter",
        "aws-key",
        "full-api-key",
        "quoted-value",
        "private-key",
        "github-token",
    ],
)
def test_secrets_inside_useful_messages_are_redacted(text: str, expected: str) -> None:
    assert redact_secret_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Required column 'order_date' is missing; found 'orderDate'.",
        "50 rows have an invalid 'email' value.",
        "Key prefix ak_live_3f9a is revoked.",
        "token_count: 1200; tokens: 5",
        "Token expired: reconnect the integration.",
        "Basic authentication failed for user acme.",
        "Integration 0b6c1d2e-3f4a-4b5c-8d9e-0f1a2b3c4d5e failed at 2026-11-11T10:00:00+00:00.",
    ],
)
def test_diagnostic_text_without_secrets_is_kept(text: str) -> None:
    assert redact_secret_text(text) == text


def test_text_redaction_is_idempotent() -> None:
    once = redact_secret_text("password=a token: b Bearer c0ffee12345")

    assert redact_secret_text(once) == once
    assert "c0ffee12345" not in once


def test_strings_in_tool_results_are_redacted_wherever_they_are() -> None:
    result = {
        "import_jobs": [{"error_summary": "Login failed: password=hunter2", "rows_total": 5}],
        "note": "api_key=k-123",
    }

    assert redact_secrets(result) == {
        "import_jobs": [{"error_summary": "Login failed: password=[redacted]", "rows_total": 5}],
        "note": "api_key=[redacted]",
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('password="abc\\"def" rejected', 'password="[redacted]" rejected'),
        ("password='it\\'s' rejected", "password='[redacted]' rejected"),
        ('token="unterminated secret', 'token="[redacted]"'),
        (
            "Authorization header was Basic dXNlcjpwYXNz",
            "Authorization header was Basic [redacted]",
        ),
        ("got BEARER abcdefghijklmnop from client", "got BEARER [redacted] from client"),
        ("bearer   c0ffee12", "bearer   [redacted]"),
    ],
    ids=[
        "escaped-double-quote",
        "escaped-single-quote",
        "unterminated-quote",
        "basic-without-digits",
        "uppercase-bearer",
        "lowercase-bearer-extra-space",
    ],
)
def test_reported_redaction_bypasses_are_fixed(text: str, expected: str) -> None:
    redacted = redact_secret_text(text)

    assert redacted == expected
    for secret in ("abc", "def", "it", "dXNlcjpwYXNz", "abcdefghijklmnop", "c0ffee12"):
        if secret not in expected:
            assert secret not in redacted


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Lost postgresql://etl:p@ss:w0rd@db.internal:5432/orders?sslmode=require now",
            "Lost postgresql://[redacted]@db.internal:5432/orders?sslmode=require now",
        ),
        (
            "Fetched https://token@api.example.com/v1",
            "Fetched https://[redacted]@api.example.com/v1",
        ),
        (
            "Timeout for https://files.example.com/o.csv?X-Amz-Signature=abc123&expires=60",
            "Timeout for https://files.example.com/o.csv?X-Amz-Signature=[redacted]&expires=60",
        ),
        (
            "jdbc:sqlserver via mssql://sa:Str0ng@sql.internal:1433 refused",
            "jdbc:sqlserver via mssql://[redacted]@sql.internal:1433 refused",
        ),
    ],
    ids=["password-with-at-and-colon", "user-only", "signed-query", "other-scheme"],
)
def test_url_credentials_are_stripped_structurally(text: str, expected: str) -> None:
    assert redact_secret_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Fetched https://api.example.com/v1/reports?page=2&format=csv",
        "Bearer authentication is required.",
        "Basic authentication failed.",
    ],
)
def test_urls_and_scheme_words_without_credentials_are_kept(text: str) -> None:
    assert redact_secret_text(text) == text


def test_text_values_are_redacted_without_touching_keys_or_other_values() -> None:
    value = {"password": 5, "items": [{"name": "Login password=hunter2", "count": 3}], "ok": True}

    assert redact_text_values(value) == {
        "password": 5,
        "items": [{"name": "Login password=[redacted]", "count": 3}],
        "ok": True,
    }


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://host/x?api%5Fkey=abcd", "https://host/x?api%5Fkey=[redacted]"),
        (
            "https://host/x?%61ccess%5Ftoken=abcd&page=2",
            "https://host/x?%61ccess%5Ftoken=[redacted]&page=2",
        ),
        ("https://host/x?Api+Key=abcd", "https://host/x?Api+Key=[redacted]"),
        ("https://host/x?api_key=abcd", "https://host/x?api_key=[redacted]"),
    ],
    ids=["encoded-underscore", "encoded-letter-and-underscore", "plus-as-space", "plain-name"],
)
def test_query_parameter_names_are_classified_decoded_and_kept_as_written(
    url: str, expected: str
) -> None:
    assert redact_secret_text(f"GET {url} returned 401") == f"GET {expected} returned 401"


@pytest.mark.parametrize(
    "url",
    [
        "https://host/x?page%5Fsize=50&sort=name",
        "https://host/x?token%5Fcount=5&q=a%20b",
    ],
)
def test_ordinary_encoded_query_parameters_are_kept(url: str) -> None:
    assert redact_secret_text(url) == url
