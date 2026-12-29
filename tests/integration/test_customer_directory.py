import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity.models import Role

from .access_helpers import add_customer, grant_customer_access, revoke_customer_access, set_roles
from .api_helpers import ApiClient

pytestmark = pytest.mark.integration

ADA = uuid.UUID("00000000-0000-0000-0000-00000000a0a0")
GRACE = uuid.UUID("00000000-0000-0000-0000-00000000b0b0")


@pytest.fixture
def api(session_factory: sessionmaker[Session]) -> Iterator[ApiClient]:
    try:
        yield ApiClient(session_factory)
    finally:
        app.dependency_overrides.clear()


def _references(api: ApiClient, query: str = "") -> list[str]:
    response = api.client.get(f"/customers{query}")
    assert response.status_code == 200
    return [item["reference"] for item in response.json()]


def test_directory_lists_only_assigned_customers_in_reference_order(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    for reference in ("CUST-1003", "CUST-1001"):
        grant_customer_access(session_factory, ADA, reference)
    grant_customer_access(session_factory, GRACE, "CUST-2001")
    add_customer(session_factory, "CUST-9999")
    api.act_as(ADA)

    response = api.client.get("/customers")

    assert response.status_code == 200
    [first, second] = response.json()
    assert set(first) == {"customer_id", "reference", "name"}
    assert (first["reference"], first["name"]) == ("CUST-1001", "Customer CUST-1001")
    assert second["reference"] == "CUST-1003"


def test_directory_search_matches_reference_or_name_ignoring_case(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    for reference in ("CUST-1001", "CUST-1002", "ACME-7"):
        grant_customer_access(session_factory, ADA, reference)
    grant_customer_access(session_factory, GRACE, "CUST-1009")
    api.act_as(ADA)

    assert _references(api, "?q=cust-100") == ["CUST-1001", "CUST-1002"]
    assert _references(api, "?q=customer acme") == ["ACME-7"]
    assert _references(api, "?q=%20") == ["ACME-7", "CUST-1001", "CUST-1002"]
    assert _references(api, "?limit=1") == ["ACME-7"]


@pytest.mark.parametrize("wildcard", ["%25", "_"])
def test_directory_search_treats_wildcards_literally(
    api: ApiClient, session_factory: sessionmaker[Session], wildcard: str
) -> None:
    grant_customer_access(session_factory, ADA, "CUST-1001")
    api.act_as(ADA)

    assert _references(api, f"?q={wildcard}") == []


def test_directory_reflects_revoked_assignments_and_roles(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    customer_id = grant_customer_access(session_factory, ADA, "CUST-1001")
    grant_customer_access(session_factory, ADA, "CUST-1002")
    api.act_as(ADA)

    revoke_customer_access(session_factory, ADA, customer_id)
    assert _references(api) == ["CUST-1002"]

    set_roles(session_factory, ADA, [Role.ADMIN])
    assert _references(api) == []


def test_engineer_without_assignments_sees_no_customers(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    grant_customer_access(session_factory, GRACE, "CUST-1001")
    api.act_as(ADA)

    assert _references(api) == []
    assert _references(api, "?q=CUST-1001") == []
