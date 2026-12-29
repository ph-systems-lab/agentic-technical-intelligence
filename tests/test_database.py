import pytest

from agentic_technical_intelligence.database import get_database_url


def test_get_database_url_returns_environment_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://user:secret@db:5432/app")

    assert get_database_url() == "postgresql+psycopg://user:secret@db:5432/app"


@pytest.mark.parametrize("value", [None, ""])
def test_get_database_url_raises_when_not_configured(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("DATABASE_URL", value)

    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        get_database_url()
