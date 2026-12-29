import pytest

from agentic_technical_intelligence.investigations.activity import new_activity
from agentic_technical_intelligence.investigations.workflow import ActivityKind


def test_new_activity_has_a_unique_id_and_a_plain_string_kind() -> None:
    first, second = new_activity(ActivityKind.REVIEW_STARTED), new_activity("review_started")

    assert first["id"] != second["id"]
    # Checkpoints hold the kind as a plain string, never a reference to an enum class.
    assert type(first["kind"]) is str
    assert first["kind"] == second["kind"] == "review_started"


@pytest.mark.parametrize(
    "kind", ["", "Review", "review started", "1st_review", "review-started", "a" * 65]
)
def test_activity_kind_must_be_a_short_lowercase_identifier(kind: str) -> None:
    with pytest.raises(ValueError, match="Invalid activity kind"):
        new_activity(kind)
