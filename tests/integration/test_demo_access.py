"""Tests of Demo Mode access control through the API."""

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.demo.config import DemoSettings, get_demo_settings
from agentic_technical_intelligence.identity.dependencies import require_session
from agentic_technical_intelligence.identity.models import Role

from .access_helpers import grant_customer_access, set_roles
from .api_helpers import ApiClient

pytestmark = pytest.mark.integration

OPERATOR = uuid.UUID("00000000-0000-0000-0000-00000000d0d0")
ENGINEER = uuid.UUID("00000000-0000-0000-0000-00000000e0e0")


def _set_demo_mode(enabled: bool) -> None:
    app.dependency_overrides[get_demo_settings] = lambda: DemoSettings(enabled=enabled)


@pytest.fixture
def api(session_factory: sessionmaker[Session]) -> Iterator[ApiClient]:
    try:
        client = ApiClient(session_factory)
        grant_customer_access(
            session_factory, OPERATOR, roles=(Role.SUPPORT_ENGINEER, Role.DEMO_OPERATOR)
        )
        grant_customer_access(session_factory, ENGINEER)
        _set_demo_mode(True)
        yield client
    finally:
        app.dependency_overrides.clear()


def test_demo_operator_may_use_enabled_demo_mode(api: ApiClient) -> None:
    api.act_as(OPERATOR)

    response = api.client.get("/demo/access")

    assert response.status_code == 200
    assert response.json() == {"status": "available"}
    assert response.headers["cache-control"] == "no-store"


def test_ordinary_engineer_is_denied(api: ApiClient) -> None:
    api.act_as(ENGINEER)

    response = api.client.get("/demo/access")

    assert response.status_code == 403
    assert response.json() == {"detail": "Demo Mode requires a demo operator."}


@pytest.mark.parametrize("engineer_id", [OPERATOR, ENGINEER])
def test_disabled_demo_mode_is_not_found_for_everyone(
    api: ApiClient, engineer_id: uuid.UUID
) -> None:
    _set_demo_mode(False)
    api.act_as(engineer_id)

    response = api.client.get("/demo/access")

    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


def test_unauthenticated_request_is_rejected(api: ApiClient) -> None:
    # Authenticates from the request's session cookie, which it does not have.
    del app.dependency_overrides[require_session]

    response = api.client.get("/demo/access")

    assert response.status_code == 401


def test_revoking_the_role_takes_effect_immediately(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    api.act_as(OPERATOR)
    assert api.client.get("/demo/access").status_code == 200

    set_roles(session_factory, OPERATOR, [Role.SUPPORT_ENGINEER])

    assert api.client.get("/demo/access").status_code == 403


def test_demo_operator_role_alone_grants_no_customer_access(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    set_roles(session_factory, OPERATOR, [Role.DEMO_OPERATOR])
    api.act_as(OPERATOR)

    assert api.client.get("/demo/access").status_code == 200
    assert api.client.get("/customers").json() == []
