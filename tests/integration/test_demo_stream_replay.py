"""PostgreSQL tests of the SSE Reconnection demonstration's replay probe."""

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.demo.config import DemoSettings, get_demo_settings
from agentic_technical_intelligence.identity.models import Role
from agentic_technical_intelligence.investigations.models import InvestigationStatus

from .access_helpers import grant_customer_access, revoke_customer_access, set_roles
from .api_helpers import ApiClient, add_evidence, add_investigation, at

pytestmark = pytest.mark.integration

OPERATOR = uuid.UUID("00000000-0000-0000-0000-00000000d0d0")
ENGINEER = uuid.UUID("00000000-0000-0000-0000-00000000e0e0")


def _set_demo_mode(enabled: bool) -> None:
    app.dependency_overrides[get_demo_settings] = lambda: DemoSettings(enabled=enabled)


@pytest.fixture
def api(session_factory: sessionmaker[Session]) -> Iterator[ApiClient]:
    try:
        _set_demo_mode(True)
        yield ApiClient(session_factory)
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def customer_id(session_factory: sessionmaker[Session]) -> uuid.UUID:
    grant_customer_access(session_factory, ENGINEER)
    return grant_customer_access(
        session_factory, OPERATOR, roles=(Role.SUPPORT_ENGINEER, Role.DEMO_OPERATOR)
    )


def _probe(api: ApiClient, investigation_id: uuid.UUID, after: object) -> tuple[int, dict]:
    api.act_as(OPERATOR)
    response = api.client.get(f"/demo/sse-replay/{investigation_id}", params={"after": str(after)})
    return response.status_code, response.json()


def test_probe_counts_evidence_stored_after_the_cursor(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, OPERATOR, InvestigationStatus.RUNNING
    )
    first = add_evidence(session_factory, investigation_id, customer_id, at(1))
    # Stored in one transaction, so ordered by ID after the shared timestamp.
    second = add_evidence(session_factory, investigation_id, customer_id, at(2))
    third = add_evidence(session_factory, investigation_id, customer_id, at(2))
    last = max(second, third)

    status_code, body = _probe(api, investigation_id, first)

    assert status_code == 200
    assert body == {
        "investigation_id": str(investigation_id),
        "investigation_status": "running",
        "evidence_after": 2,
    }
    assert _probe(api, investigation_id, min(second, third))[1]["evidence_after"] == 1
    assert _probe(api, investigation_id, last)[1]["evidence_after"] == 0


def test_probe_reports_the_current_status_and_is_not_cached(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, OPERATOR, InvestigationStatus.COMPLETED
    )
    evidence_id = add_evidence(session_factory, investigation_id, customer_id, at(1))
    api.act_as(OPERATOR)

    response = api.client.get(
        f"/demo/sse-replay/{investigation_id}", params={"after": str(evidence_id)}
    )

    assert response.status_code == 200
    assert response.json()["investigation_status"] == "completed"
    assert response.json()["evidence_after"] == 0
    assert response.headers["Cache-Control"] == "no-store"


def test_probe_excludes_evidence_recorded_for_another_customer(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    other_customer = grant_customer_access(session_factory, ENGINEER, "CUST-2001")
    investigation_id = add_investigation(
        session_factory, customer_id, OPERATOR, InvestigationStatus.RUNNING
    )
    evidence_id = add_evidence(session_factory, investigation_id, customer_id, at(1))
    add_evidence(session_factory, investigation_id, other_customer, at(2))

    assert _probe(api, investigation_id, evidence_id)[1]["evidence_after"] == 0


@pytest.mark.parametrize(
    "cursor",
    [
        "other-investigation",
        "other-engineers-investigation",
        "other-customers-investigation",
        "recorded-for-other-customer",
        "unknown",
    ],
)
def test_probe_rejects_a_cursor_that_is_not_the_investigations_evidence(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID, cursor: str
) -> None:
    # Counting from the beginning instead would report evidence as missed that was not, and a
    # count after another investigation's or customer's evidence would reveal its activity.
    other_customer = grant_customer_access(session_factory, ENGINEER, "CUST-2001")
    investigation_id = add_investigation(
        session_factory, customer_id, OPERATOR, InvestigationStatus.RUNNING
    )
    add_evidence(session_factory, investigation_id, customer_id, at(1))
    if cursor == "other-investigation":
        other = add_investigation(session_factory, customer_id, OPERATOR)
        after = add_evidence(session_factory, other, customer_id, at(2))
    elif cursor == "other-engineers-investigation":
        other = add_investigation(session_factory, customer_id, ENGINEER)
        after = add_evidence(session_factory, other, customer_id, at(2))
    elif cursor == "other-customers-investigation":
        other = add_investigation(
            session_factory, other_customer, ENGINEER, customer_reference="CUST-2001"
        )
        after = add_evidence(session_factory, other, other_customer, at(2))
    elif cursor == "recorded-for-other-customer":
        after = add_evidence(session_factory, investigation_id, other_customer, at(0))
    else:
        after = uuid.uuid4()
    add_evidence(session_factory, investigation_id, customer_id, at(3))

    assert _probe(api, investigation_id, after) == (
        422,
        {"detail": "The evidence is not this investigation's."},
    )


@pytest.mark.parametrize("after", [None, "not-a-uuid"])
def test_probe_requires_a_valid_cursor(
    api: ApiClient,
    session_factory: sessionmaker[Session],
    customer_id: uuid.UUID,
    after: str | None,
) -> None:
    investigation_id = add_investigation(session_factory, customer_id, OPERATOR)
    api.act_as(OPERATOR)
    params = {"after": after} if after is not None else {}

    response = api.client.get(f"/demo/sse-replay/{investigation_id}", params=params)

    assert response.status_code == 422


def test_probe_requires_a_demo_operator_and_demo_mode(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    investigation_id = add_investigation(
        session_factory, customer_id, OPERATOR, InvestigationStatus.RUNNING
    )
    evidence_id = add_evidence(session_factory, investigation_id, customer_id, at(1))
    path = f"/demo/sse-replay/{investigation_id}"
    params = {"after": str(evidence_id)}

    api.act_as(ENGINEER)
    assert api.client.get(path, params=params).status_code == 403
    _set_demo_mode(False)
    api.act_as(OPERATOR)
    assert api.client.get(path, params=params).status_code == 404
    _set_demo_mode(True)
    set_roles(session_factory, OPERATOR, [Role.SUPPORT_ENGINEER])
    assert api.client.get(path, params=params).status_code == 403


def test_probe_is_limited_to_the_operators_own_accessible_investigations(
    api: ApiClient, session_factory: sessionmaker[Session], customer_id: uuid.UUID
) -> None:
    others = add_investigation(session_factory, customer_id, ENGINEER, InvestigationStatus.RUNNING)
    others_evidence = add_evidence(session_factory, others, customer_id, at(1))
    own = add_investigation(session_factory, customer_id, OPERATOR, InvestigationStatus.RUNNING)
    own_evidence = add_evidence(session_factory, own, customer_id, at(2))
    not_found = (404, {"detail": "Investigation not found."})

    # Ownership alone: the operator may access the customer, but did not start the investigation.
    assert _probe(api, own, own_evidence)[0] == 200
    assert _probe(api, others, others_evidence) == not_found
    assert _probe(api, uuid.uuid4(), own_evidence) == not_found

    revoke_customer_access(session_factory, OPERATOR, customer_id)
    assert _probe(api, own, own_evidence) == not_found
