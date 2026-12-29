import threading
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api.main import app
from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.demo.data_origin import (
    DEMO_OIDC_ISSUER,
    synthetic_customer_id,
)
from agentic_technical_intelligence.identity.models import Engineer
from agentic_technical_intelligence.investigations.feedback import save_feedback
from agentic_technical_intelligence.investigations.models import (
    FeedbackRating,
    FeedbackRecord,
    Investigation,
    InvestigationStatus,
)

from .access_helpers import grant_customer_access, revoke_customer_access
from .api_helpers import ApiClient, add_investigation

pytestmark = pytest.mark.integration

ALICE = uuid.UUID("00000000-0000-0000-0000-00000000f001")
BEN = uuid.UUID("00000000-0000-0000-0000-00000000f002")


@pytest.fixture
def api(session_factory: sessionmaker[Session]) -> Iterator[ApiClient]:
    try:
        yield ApiClient(session_factory)
    finally:
        app.dependency_overrides.clear()


def _completed(
    session_factory: sessionmaker[Session],
    customer_reference: str = "CUST-1001",
    status: InvestigationStatus = InvestigationStatus.COMPLETED,
) -> uuid.UUID:
    customer_id = grant_customer_access(session_factory, ALICE, customer_reference)
    return add_investigation(
        session_factory, customer_id, ALICE, status, customer_reference=customer_reference
    )


def _url(investigation_id: uuid.UUID) -> str:
    return f"/investigations/{investigation_id}/feedback"


def _stored(session_factory: sessionmaker[Session]) -> list[FeedbackRecord]:
    with session_factory() as session:
        return list(session.scalars(select(FeedbackRecord)).all())


def test_feedback_is_null_until_the_engineer_rates_the_investigation(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)

    response = api.client.get(_url(investigation_id))

    assert response.status_code == 200
    assert response.json() is None


def test_rating_saves_feedback_and_reads_it_back(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)

    saved = api.client.put(_url(investigation_id), json={"rating": "correct"})

    assert saved.status_code == 200
    body = saved.json()
    assert set(body) == {"rating", "created_at", "updated_at"}
    assert body["rating"] == "correct"
    assert api.client.get(_url(investigation_id)).json() == body
    [stored] = _stored(session_factory)
    assert (stored.investigation_id, stored.engineer_id) == (investigation_id, ALICE)
    assert stored.data_origin == "unknown"


def test_changing_the_rating_updates_the_one_record(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)
    first = api.client.put(_url(investigation_id), json={"rating": "incorrect"}).json()

    updated = api.client.put(_url(investigation_id), json={"rating": "partially_correct"}).json()

    assert updated["rating"] == "partially_correct"
    assert api.client.get(_url(investigation_id)).json() == updated
    assert updated["created_at"] == first["created_at"]
    assert updated["updated_at"] >= first["updated_at"]
    assert len(_stored(session_factory)) == 1


def test_engineers_keep_separate_feedback_on_the_same_investigation(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _completed(session_factory)
    grant_customer_access(session_factory, BEN, "CUST-1001")
    api.act_as(ALICE)
    api.client.put(_url(investigation_id), json={"rating": "correct"})
    api.act_as(BEN)

    assert api.client.get(_url(investigation_id)).json() is None
    api.client.put(_url(investigation_id), json={"rating": "incorrect"})

    ratings = {record.engineer_id: record.rating for record in _stored(session_factory)}
    assert ratings == {ALICE: "correct", BEN: "incorrect"}
    api.act_as(ALICE)
    assert api.client.get(_url(investigation_id)).json()["rating"] == "correct"


@pytest.mark.parametrize(
    "status", [InvestigationStatus.PENDING, InvestigationStatus.RUNNING, InvestigationStatus.FAILED]
)
def test_feedback_requires_a_completed_investigation(
    api: ApiClient, session_factory: sessionmaker[Session], status: InvestigationStatus
) -> None:
    investigation_id = _completed(session_factory, status=status)
    api.act_as(ALICE)

    read = api.client.get(_url(investigation_id))
    saved = api.client.put(_url(investigation_id), json={"rating": "correct"})

    assert (read.status_code, saved.status_code) == (409, 409)
    assert saved.json()["detail"] == "Investigation is not completed."
    assert _stored(session_factory) == []


def test_engineer_without_customer_access_cannot_read_or_save_feedback(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)
    api.client.put(_url(investigation_id), json={"rating": "correct"})
    # Ben may access another customer only.
    grant_customer_access(session_factory, BEN, "CUST-2002")
    api.act_as(BEN)

    read = api.client.get(_url(investigation_id))
    saved = api.client.put(_url(investigation_id), json={"rating": "incorrect"})

    assert (read.status_code, saved.status_code) == (404, 404)
    assert read.json()["detail"] == "Investigation not found."
    [stored] = _stored(session_factory)
    assert (stored.engineer_id, stored.rating) == (ALICE, "correct")


def test_revoked_customer_access_hides_the_engineers_own_feedback(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)
    api.client.put(_url(investigation_id), json={"rating": "correct"})
    with session_factory() as session:
        customer_id = session.scalars(
            select(Customer.id).where(Customer.reference == "CUST-1001")
        ).one()
    revoke_customer_access(session_factory, ALICE, customer_id)

    assert api.client.get(_url(investigation_id)).status_code == 404
    assert api.client.put(_url(investigation_id), json={"rating": "incorrect"}).status_code == 404
    [stored] = _stored(session_factory)
    assert stored.rating == "correct"


def test_unknown_investigation_returns_not_found(api: ApiClient) -> None:
    api.act_as(ALICE)

    response = api.client.put(_url(uuid.uuid4()), json={"rating": "correct"})

    assert response.status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"rating": "mostly_correct"},
        {"rating": None},
        {"rating": 1},
        {"rating": "correct", "engineer_id": str(BEN)},
        # Feedback is a rating only; free text is never accepted.
        {"rating": "correct", "comment": "Looks right."},
        {"rating": "correct", "corrected_diagnosis": "The API key expired."},
    ],
)
def test_invalid_feedback_is_rejected(
    api: ApiClient, session_factory: sessionmaker[Session], body: dict[str, object]
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)

    response = api.client.put(_url(investigation_id), json=body)

    assert response.status_code == 422
    assert _stored(session_factory) == []


def test_feedback_on_a_synthetic_customer_is_marked_synthetic(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    reference = "CUST-2001"
    with session_factory.begin() as session:
        session.add(Customer(id=synthetic_customer_id(reference), reference=reference, name="S"))
    investigation_id = _completed(session_factory, reference)
    api.act_as(ALICE)

    api.client.put(_url(investigation_id), json={"rating": "correct"})

    [stored] = _stored(session_factory)
    assert stored.data_origin == "synthetic"


def test_feedback_from_a_demo_engineer_is_marked_demo(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory.begin() as session:
        session.add(Engineer(id=BEN, oidc_issuer=DEMO_OIDC_ISSUER, oidc_subject="ben"))
    investigation_id = _completed(session_factory)
    grant_customer_access(session_factory, BEN, "CUST-1001")
    api.act_as(BEN)

    api.client.put(_url(investigation_id), json={"rating": "correct"})

    [stored] = _stored(session_factory)
    assert stored.data_origin == "demo"


def test_feedback_keeps_the_investigations_customer(
    api: ApiClient, session_factory: sessionmaker[Session]
) -> None:
    investigation_id = _completed(session_factory)
    api.act_as(ALICE)

    api.client.put(_url(investigation_id), json={"rating": "correct"})

    [stored] = _stored(session_factory)
    with session_factory() as session:
        customer_id = session.scalars(
            select(Customer.id).where(Customer.reference == "CUST-1001")
        ).one()
    assert stored.customer_id == customer_id


def test_concurrent_rating_changes_keep_one_record_with_the_later_rating(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id = _completed(session_factory)
    second_done = threading.Event()
    errors: list[BaseException] = []

    def save(session: Session, rating: FeedbackRating) -> None:
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None
        save_feedback(session, investigation, ALICE, rating)

    def save_second() -> None:
        try:
            with session_factory.begin() as session:
                save(session, FeedbackRating.INCORRECT)
        except BaseException as exc:
            errors.append(exc)
        finally:
            second_done.set()

    with session_factory.begin() as first:
        save(first, FeedbackRating.CORRECT)
        # The second save inserts the same engineer's feedback while the first is uncommitted.
        second = threading.Thread(target=save_second)
        second.start()
        assert not second_done.wait(0.5), "The second save must wait for the first to commit."
    second.join(timeout=10)

    assert errors == []
    [stored] = _stored(session_factory)
    assert stored.rating == "incorrect"
