"""Security tests of the Customer Isolation demonstration's two requests.

The demonstration requests the prepared investigations through the ordinary
investigation API as the demo operator. These tests check that one identity is
allowed one and denied the other by customer access alone, and that a denial
reveals nothing about the restricted investigation.
"""

import uuid
from collections.abc import Iterator

import pytest
from seed_demo_engineers import (
    ISOLATION_AUTHORIZED_INVESTIGATION,
    ISOLATION_RESTRICTED_INVESTIGATION,
    seed_demo_engineers,
)
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.demo.config import DemoSettings, get_demo_settings

from .api_helpers import ApiClient

pytestmark = pytest.mark.integration

AUTHORIZED = ISOLATION_AUTHORIZED_INVESTIGATION
RESTRICTED = ISOLATION_RESTRICTED_INVESTIGATION
NOT_FOUND = {"detail": "Investigation not found."}


@pytest.fixture
def engineer_ids(session_factory: sessionmaker[Session]) -> dict[str, uuid.UUID]:
    return seed_demo_engineers(session_factory)


@pytest.fixture
def api(session_factory: sessionmaker[Session]) -> Iterator[ApiClient]:
    try:
        client = ApiClient(session_factory)
        # Demo Mode is enabled and alice is a demo operator, yet neither grants customer access.
        app.dependency_overrides[get_demo_settings] = lambda: DemoSettings(enabled=True)
        yield client
    finally:
        app.dependency_overrides.clear()


def _restricted_values(engineer_ids: dict[str, uuid.UUID]) -> list[str]:
    return [
        str(RESTRICTED.id),
        RESTRICTED.customer_reference,
        RESTRICTED.problem_description,
        str(engineer_ids["ben"]),
        "Harbor Logistics",
    ]


def test_same_operator_is_allowed_one_investigation_and_denied_the_other(
    api: ApiClient, engineer_ids: dict[str, uuid.UUID]
) -> None:
    session = api.act_as(engineer_ids["alice"])

    allowed = api.client.get(f"/investigations/{AUTHORIZED.id}")
    denied = api.client.get(f"/investigations/{RESTRICTED.id}")

    assert api.client.get("/demo/access").status_code == 200
    assert api.client.get("/auth/me").json()["engineer"]["id"] == str(session.engineer.id)
    assert allowed.status_code == 200
    assert allowed.json()["id"] == str(AUTHORIZED.id)
    assert allowed.json()["customer_reference"] == AUTHORIZED.customer_reference
    assert denied.status_code == 404
    assert denied.json() == NOT_FOUND


def test_denial_matches_an_investigation_that_does_not_exist(
    api: ApiClient, engineer_ids: dict[str, uuid.UUID]
) -> None:
    api.act_as(engineer_ids["alice"])

    denied = api.client.get(f"/investigations/{RESTRICTED.id}")
    missing = api.client.get(f"/investigations/{uuid.uuid4()}")

    assert (denied.status_code, denied.content) == (missing.status_code, missing.content)
    for value in _restricted_values(engineer_ids):
        assert value not in denied.text
        assert value not in str(denied.headers)


def test_restricted_investigation_exists_for_its_assigned_engineer(
    api: ApiClient, engineer_ids: dict[str, uuid.UUID]
) -> None:
    api.act_as(engineer_ids["ben"])

    response = api.client.get(f"/investigations/{RESTRICTED.id}")

    assert response.status_code == 200
    assert response.json()["customer_reference"] == RESTRICTED.customer_reference


def test_restricted_investigation_is_not_listed_or_streamed_to_the_operator(
    api: ApiClient, engineer_ids: dict[str, uuid.UUID]
) -> None:
    api.act_as(engineer_ids["alice"])

    listed = api.client.get("/investigations", params={"limit": 100})
    by_customer = api.client.get(
        "/investigations", params={"customer_reference": RESTRICTED.customer_reference}
    )
    events = api.client.get(f"/investigations/{RESTRICTED.id}/events")

    listed_ids = {item["id"] for item in listed.json()}
    assert str(AUTHORIZED.id) in listed_ids
    assert str(RESTRICTED.id) not in listed_ids
    assert by_customer.json() == []
    assert events.status_code == 404
    assert events.json() == NOT_FOUND
    for value in _restricted_values(engineer_ids):
        assert value not in listed.text
