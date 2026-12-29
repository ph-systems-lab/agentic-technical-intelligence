import uuid
from unittest.mock import MagicMock

import pytest

from agentic_technical_intelligence.audit.authentication_events import (
    record_authentication_event,
    record_authentication_event_best_effort,
)
from agentic_technical_intelligence.audit.models import (
    AuthenticationEventType,
    AuthenticationFailureReason,
)


def test_successful_event_without_engineer_is_rejected() -> None:
    session = MagicMock()

    with pytest.raises(ValueError, match="must identify its engineer"):
        record_authentication_event(session, AuthenticationEventType.LOGIN)

    session.add.assert_not_called()


@pytest.mark.parametrize(
    ("event_type", "reason"),
    [
        (AuthenticationEventType.LOGOUT, AuthenticationFailureReason.CSRF_TOKEN_INVALID),
        (AuthenticationEventType.CSRF_VALIDATION, AuthenticationFailureReason.PROVIDER_ERROR),
        (AuthenticationEventType.CSRF_VALIDATION, None),
    ],
)
def test_incompatible_event_and_reason_are_rejected(
    event_type: AuthenticationEventType, reason: AuthenticationFailureReason | None
) -> None:
    session = MagicMock()

    for record in (record_authentication_event, record_authentication_event_best_effort):
        with pytest.raises(ValueError, match=f"A {event_type} event"):
            record(session, event_type, reason=reason, engineer_id=uuid.uuid4())

    session.add.assert_not_called()
    session.get_bind.assert_not_called()
