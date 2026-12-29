import uuid

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.audit.authentication_events import (
    record_authentication_event,
    record_authentication_event_best_effort,
)
from agentic_technical_intelligence.audit.models import (
    EVENT_TYPES_WITHOUT_SUCCESS,
    FAILURE_REASONS_BY_EVENT_TYPE,
    AuthenticationEventType,
    AuthenticationFailureReason,
)
from agentic_technical_intelligence.identity.models import Engineer

pytestmark = pytest.mark.integration

INSERT_EVENT = (
    "INSERT INTO audit.authentication_events (id, event_type, outcome, reason, engineer_id) "
    "VALUES (gen_random_uuid(), :event_type, :outcome, :reason, :engineer_id)"
)


def _events(engine: Engine) -> list[tuple]:
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT event_type, outcome, reason, engineer_id, session_id, "
                "occurred_at IS NOT NULL FROM audit.authentication_events ORDER BY occurred_at"
            )
        )
        return [tuple(row) for row in rows]


def _insert(engine: Engine, **values: object) -> None:
    params: dict[str, object] = {
        "event_type": "login",
        "outcome": "success",
        "reason": None,
        "engineer_id": uuid.uuid4(),
        **values,
    }
    with engine.begin() as connection:
        connection.execute(text(INSERT_EVENT), params)


def test_recorded_events_are_durable_and_queryable(
    session_factory: sessionmaker[Session], engine: Engine
) -> None:
    engineer_id, session_id = uuid.uuid4(), uuid.uuid4()
    with session_factory() as session:
        record_authentication_event(
            session, AuthenticationEventType.LOGIN, engineer_id=engineer_id, session_id=session_id
        )
        record_authentication_event(
            session,
            AuthenticationEventType.LOGIN,
            reason=AuthenticationFailureReason.STATE_MISMATCH,
        )
        session.commit()

    assert sorted(_events(engine), key=lambda row: row[1]) == [
        ("login", "failure", "state_mismatch", None, None, True),
        ("login", "success", None, engineer_id, session_id, True),
    ]


def test_recorded_event_is_discarded_with_its_transaction(
    session_factory: sessionmaker[Session], engine: Engine
) -> None:
    with session_factory() as session:
        record_authentication_event(
            session, AuthenticationEventType.LOGOUT, engineer_id=uuid.uuid4()
        )
        session.rollback()

    assert _events(engine) == []


def test_events_outlive_engineers_and_sessions_they_reference(engine: Engine) -> None:
    # No foreign keys: IDs of engineers or sessions that no longer exist are kept.
    _insert(engine, engineer_id=uuid.uuid4())

    assert len(_events(engine)) == 1


@pytest.mark.parametrize(
    ("values", "constraint"),
    [
        ({"event_type": "token_refresh"}, "ck_authentication_events_event_type"),
        ({"outcome": "unknown"}, "ck_authentication_events_outcome"),
        (
            # Rejected both as an unknown reason and as no reason a login can fail for.
            {"outcome": "failure", "reason": "ya29.provider-token"},
            "ck_authentication_events_(event_)?reason",
        ),
        ({"outcome": "failure", "reason": None}, "ck_authentication_events_failure_reason"),
        ({"reason": "state_mismatch"}, "ck_authentication_events_failure_reason"),
        ({"engineer_id": None}, "ck_authentication_events_success_actor"),
    ],
)
def test_database_rejects_values_outside_the_fixed_codes(
    engine: Engine, values: dict[str, object], constraint: str
) -> None:
    with pytest.raises(IntegrityError, match=constraint):
        _insert(engine, **values)

    assert _events(engine) == []


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE audit.authentication_events SET outcome = 'failure', reason = 'provider_error'",
        "DELETE FROM audit.authentication_events",
        "TRUNCATE audit.authentication_events",
    ],
)
def test_events_cannot_be_changed_or_removed(engine: Engine, statement: str) -> None:
    _insert(engine)
    before = _events(engine)

    with (
        pytest.raises(ProgrammingError, match="Audit records are append-only"),
        engine.begin() as connection,
    ):
        connection.execute(text(statement))

    assert _events(engine) == before


def _block_audit_inserts(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "ALTER TABLE audit.authentication_events "
                "ADD CONSTRAINT ck_test_block CHECK (false) NOT VALID"
            )
        )


def _engineer_count(engine: Engine) -> int:
    with engine.connect() as connection:
        return connection.execute(text("SELECT count(*) FROM identity.engineers")).scalar_one()


@pytest.mark.parametrize("audit_fails", [False, True], ids=["audit-recorded", "audit-rejected"])
def test_best_effort_event_leaves_caller_pending_work_intact(
    session_factory: sessionmaker[Session], engine: Engine, audit_fails: bool
) -> None:
    if audit_fails:
        _block_audit_inserts(engine)
    with session_factory() as session:
        session.add(Engineer(oidc_issuer="https://idp.example.test", oidc_subject="pending"))
        session.flush()

        record_authentication_event_best_effort(
            session,
            AuthenticationEventType.LOGIN,
            reason=AuthenticationFailureReason.STATE_MISMATCH,
        )
        session.commit()

    assert _engineer_count(engine) == 1
    expected = [] if audit_fails else [("login", "failure", "state_mismatch", None, None, True)]
    assert _events(engine) == expected


def test_best_effort_event_is_kept_when_caller_rolls_back(
    session_factory: sessionmaker[Session], engine: Engine
) -> None:
    with session_factory() as session:
        session.add(Engineer(oidc_issuer="https://idp.example.test", oidc_subject="pending"))
        session.flush()
        record_authentication_event_best_effort(
            session,
            AuthenticationEventType.CSRF_VALIDATION,
            reason=AuthenticationFailureReason.CSRF_TOKEN_INVALID,
            engineer_id=uuid.uuid4(),
        )
        session.rollback()

    assert _engineer_count(engine) == 0
    assert len(_events(engine)) == 1


def _combinations() -> list[tuple[str, str | None, bool]]:
    combinations: list[tuple[str, str | None, bool]] = []
    for event_type in AuthenticationEventType:
        allowed = FAILURE_REASONS_BY_EVENT_TYPE[event_type]
        combinations.append((event_type.value, None, event_type not in EVENT_TYPES_WITHOUT_SUCCESS))
        combinations.extend(
            (event_type.value, reason.value, reason in allowed)
            for reason in AuthenticationFailureReason
        )
    return combinations


@pytest.mark.parametrize(("event_type", "reason", "allowed"), _combinations())
def test_database_accepts_only_compatible_event_and_reason(
    engine: Engine, event_type: str, reason: str | None, allowed: bool
) -> None:
    values = {
        "event_type": event_type,
        "outcome": "success" if reason is None else "failure",
        "reason": reason,
    }
    if allowed:
        _insert(engine, **values)
        assert len(_events(engine)) == 1
    else:
        with pytest.raises(IntegrityError, match="ck_authentication_events_event_reason"):
            _insert(engine, **values)
