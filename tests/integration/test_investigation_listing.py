import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.identity.models import Role
from agentic_technical_intelligence.investigations.models import InvestigationStatus

from .access_helpers import grant_customer_access, revoke_customer_access, set_roles
from .api_helpers import ApiClient, add_investigation, at

pytestmark = pytest.mark.integration

ADA = uuid.UUID("00000000-0000-0000-0000-00000000a0a0")
GRACE = uuid.UUID("00000000-0000-0000-0000-00000000b0b0")


@pytest.fixture
def api(session_factory: sessionmaker[Session]) -> Iterator[ApiClient]:
    try:
        yield ApiClient(session_factory)
    finally:
        app.dependency_overrides.clear()


def _listed(api: ApiClient, query: str = "") -> list[str]:
    response = api.client.get(f"/investigations{query}")
    assert response.status_code == 200
    return [item["id"] for item in response.json()]


def test_lists_investigations_of_accessible_customers_newest_first(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    shared = grant_customer_access(session_factory, ADA, "CUST-1001")
    grant_customer_access(session_factory, GRACE, "CUST-1001")
    hidden = grant_customer_access(session_factory, GRACE, "CUST-2001")
    older = add_investigation(session_factory, shared, ADA, created_at=at(0))
    # Investigations of an accessible customer are listed whoever started them.
    newer = add_investigation(session_factory, shared, GRACE, created_at=at(10))
    add_investigation(session_factory, hidden, GRACE, customer_reference="CUST-2001")
    # Investigations from before customer records existed are accessible to no one.
    add_investigation(session_factory, None, None)
    api.act_as(ADA)

    response = api.client.get("/investigations")

    assert response.status_code == 200
    body = response.json()
    assert [item["id"] for item in body] == [str(newer), str(older)]
    assert set(body[0]) == {
        "id",
        "customer_id",
        "customer_reference",
        "problem_description",
        "status",
        "created_by_engineer_id",
        "created_at",
        "updated_at",
    }
    assert (body[0]["status"], body[0]["created_by_engineer_id"]) == ("pending", str(GRACE))


def test_listing_filters_by_customer_status_and_creator(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    first = grant_customer_access(session_factory, ADA, "CUST-1001")
    second = grant_customer_access(session_factory, ADA, "CUST-1002")
    grant_customer_access(session_factory, GRACE, "CUST-1001")
    mine_pending = add_investigation(session_factory, first, ADA, created_at=at(0))
    theirs_completed = add_investigation(
        session_factory, first, GRACE, InvestigationStatus.COMPLETED, created_at=at(1)
    )
    other_customer = add_investigation(
        session_factory, second, ADA, created_at=at(2), customer_reference="CUST-1002"
    )
    api.act_as(ADA)

    assert _listed(api, "?customer_reference=CUST-1001") == [
        str(theirs_completed),
        str(mine_pending),
    ]
    assert _listed(api, "?status=completed") == [str(theirs_completed)]
    assert _listed(api, "?mine=true") == [str(other_customer), str(mine_pending)]
    assert _listed(api, "?limit=1&offset=1") == [str(theirs_completed)]


@pytest.mark.parametrize("reference", ["CUST-2001", "CUST-404"], ids=["unassigned", "unknown"])
def test_filtering_by_inaccessible_customer_lists_nothing(
    api: ApiClient, session_factory: sessionmaker[Session], reference: str
) -> None:
    grant_customer_access(session_factory, ADA, "CUST-1001")
    hidden = grant_customer_access(session_factory, GRACE, "CUST-2001")
    add_investigation(session_factory, hidden, GRACE, customer_reference="CUST-2001")
    api.act_as(ADA)

    response = api.client.get(f"/investigations?customer_reference={reference}")

    # Unassigned and unknown customers are reported alike.
    assert (response.status_code, response.json()) == (200, [])


def test_listing_reflects_revoked_access_and_roles(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    first = grant_customer_access(session_factory, ADA, "CUST-1001")
    second = grant_customer_access(session_factory, ADA, "CUST-1002")
    add_investigation(session_factory, first, ADA)
    kept = add_investigation(session_factory, second, ADA, customer_reference="CUST-1002")
    api.act_as(ADA)

    revoke_customer_access(session_factory, ADA, first)
    assert _listed(api) == [str(kept)]

    set_roles(session_factory, ADA, [Role.ADMIN])
    assert _listed(api) == []
