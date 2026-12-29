from datetime import timedelta

import pytest
from seed_records import (
    check_fields,
    duration,
    optional_duration,
    record_name,
    strings,
    value,
)


def test_value_returns_values_of_the_expected_type() -> None:
    record = {"name": "Nightly ETL", "count": 3, "flag": False, "slug": None}

    assert value(record, "name", str, "record") == "Nightly ETL"
    assert value(record, "count", int, "record") == 3
    assert value(record, "flag", bool, "record") is False
    assert value(record, "slug", str, "record", nullable=True) is None
    assert value(record, "missing", str, "record", nullable=True) is None


@pytest.mark.parametrize(
    ("field_value", "kind", "message"),
    [
        ("false", bool, "must be bool, not str"),
        (0, bool, "must be bool, not int"),
        (True, int, "must be int, not bool"),
        ("48210", int, "must be int, not str"),
        (None, str, "must be str, not null"),
        ("reports:read", list, "must be list, not str"),
    ],
)
def test_value_rejects_values_of_the_wrong_type(
    field_value: object, kind: type, message: str
) -> None:
    with pytest.raises(ValueError, match=f"Field 'field' in record 'x' {message}"):
        value({"field": field_value}, "field", kind, "record 'x'")


def test_value_rejects_a_missing_required_field() -> None:
    with pytest.raises(ValueError, match="Missing field 'slug' in record 'x'"):
        value({}, "slug", str, "record 'x'")


def test_check_fields_rejects_a_record_that_is_not_an_object() -> None:
    with pytest.raises(ValueError, match="API key at index 1 must be an object, not str"):
        check_fields("reporting", {"slug"}, record_name("reporting", "API key", "slug", 1))


def test_record_name_uses_the_identifier_when_it_is_a_string() -> None:
    assert record_name({"slug": "reporting"}, "API key", "slug", 0) == "API key 'reporting'"
    assert record_name({"slug": 7}, "API key", "slug", 0) == "API key at index 0"


def test_strings_rejects_a_string_or_non_string_items() -> None:
    assert strings({"scopes": ["a", "b"]}, "scopes", "key") == ("a", "b")
    with pytest.raises(ValueError, match="must be list, not str"):
        strings({"scopes": "reports:read"}, "scopes", "key")
    with pytest.raises(ValueError, match="must list strings, not int"):
        strings({"scopes": ["reports:read", 1]}, "scopes", "key")


def test_duration_reads_timedelta_keyword_arguments() -> None:
    record = {"ago": {"days": 3, "hours": 1.5}, "none": None}

    assert duration(record, "ago", "record") == timedelta(days=3, hours=1.5)
    assert optional_duration(record, "none", "record") is None
    assert optional_duration(record, "missing", "record") is None


@pytest.mark.parametrize(
    ("units", "message"),
    [
        ("2 days", "Field 'ago' in record must be dict, not str"),
        ({"dayz": 2}, "Unexpected fields in duration 'ago' of record: \\['dayz'\\]"),
        ({"days": "2"}, "Field 'days' in duration 'ago' of record must be int or float, not str"),
        ({"days": True}, "must be int or float, not bool"),
        ({}, "duration 'ago' of record must have at least one unit"),
    ],
)
def test_duration_rejects_malformed_durations(units: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        duration({"ago": units}, "ago", "record")
