import pytest

from agentic_technical_intelligence.identity.config import SessionSettings, get_session_settings


@pytest.mark.parametrize("path", ["/", "/auth/me", "/investigations?view=mine"])
def test_post_login_redirect_accepts_local_paths(path: str) -> None:
    assert SessionSettings(post_login_redirect_path=path).post_login_redirect_path == path


@pytest.mark.parametrize(
    "path",
    [
        "",
        "investigations",
        "https://attacker.example/",
        "//attacker.example/",
        "/\\attacker.example/",
        "javascript:alert(1)",
        "/\tattacker",
    ],
)
def test_post_login_redirect_rejects_targets_outside_this_origin(path: str) -> None:
    with pytest.raises(ValueError, match="POST_LOGIN_REDIRECT_PATH"):
        SessionSettings(post_login_redirect_path=path)


def test_login_error_redirect_is_optional_and_must_be_local() -> None:
    assert SessionSettings().login_error_redirect_path is None
    assert SessionSettings(login_error_redirect_path="/login?error=1").login_error_redirect_path
    with pytest.raises(ValueError, match="LOGIN_ERROR_REDIRECT_PATH"):
        SessionSettings(login_error_redirect_path="https://attacker.example/")


def test_post_login_redirect_is_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POST_LOGIN_REDIRECT_PATH", raising=False)
    get_session_settings.cache_clear()
    try:
        assert get_session_settings().post_login_redirect_path == "/auth/me"

        monkeypatch.setenv("POST_LOGIN_REDIRECT_PATH", "/")
        get_session_settings.cache_clear()
        assert get_session_settings().post_login_redirect_path == "/"

        monkeypatch.setenv("POST_LOGIN_REDIRECT_PATH", "//attacker.example")
        get_session_settings.cache_clear()
        with pytest.raises(ValueError, match="POST_LOGIN_REDIRECT_PATH"):
            get_session_settings()
    finally:
        get_session_settings.cache_clear()
