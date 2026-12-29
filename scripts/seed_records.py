"""Read and check records from the JSON seed files in ``data/seeds/``.

Development only. These helpers are shared by the ``seed_*.py`` scripts so a
malformed seed file fails with a ``ValueError`` naming the record, instead of
silently changing the seeded data. Each record may have a ``note`` field that
describes its scenario; it is never read.
"""

from datetime import timedelta
from typing import Any

# The ``timedelta`` keyword arguments a duration may use, such as ``{"days": 3, "hours": 1.5}``.
DURATION_UNITS = frozenset({"days", "hours", "minutes", "seconds"})


def _type_name(value: object) -> str:
    return "null" if value is None else type(value).__name__


def _matches(value: object, kind: type | tuple[type, ...]) -> bool:
    # JSON true and false are Python bools, which are also ints.
    if isinstance(value, bool):
        return kind is bool
    return isinstance(value, kind)


def record_name(record: object, kind: str, key: str, index: int) -> str:
    """Return how error messages name a record: by its ``key`` field, or else by its position.

    For example, ``API key 'reporting'``, or ``API key at index 2`` if the
    record is not an object or its ``key`` is not a string.
    """
    identifier = record.get(key) if isinstance(record, dict) else None
    return f"{kind} {identifier!r}" if isinstance(identifier, str) else f"{kind} at index {index}"


def check_fields(record: object, expected: set[str], record_name: str) -> dict[str, Any]:
    """Return a record after checking it is an object with only the expected fields.

    Args:
        record: The decoded JSON value.
        expected: The fields the record may have besides ``note``.
        record_name: Identifies the record in error messages.

    Returns:
        The record.

    Raises:
        ValueError: If the record is not an object or has an unexpected field.
    """
    if not isinstance(record, dict):
        raise ValueError(f"{record_name} must be an object, not {_type_name(record)}")
    unexpected = record.keys() - expected - {"note"}
    if unexpected:
        raise ValueError(f"Unexpected fields in {record_name}: {sorted(unexpected)}")
    return record


def value(
    record: dict[str, Any],
    name: str,
    kind: type | tuple[type, ...],
    record_name: str,
    *,
    nullable: bool = False,
) -> Any:
    """Return a field's value after checking its JSON type.

    Args:
        record: The record.
        name: The field.
        kind: The type or types the value must have; ``bool`` never matches ``int``.
        record_name: Identifies the record in error messages.
        nullable: Whether the field may be ``null`` or omitted, which both give ``None``.

    Returns:
        The value, or ``None`` for a nullable field that is ``null`` or omitted.

    Raises:
        ValueError: If a required field is missing or the value has the wrong type.
    """
    if record.get(name) is None:
        if nullable:
            return None
        if name not in record:
            raise ValueError(f"Missing field {name!r} in {record_name}")
    field_value = record[name]
    if not _matches(field_value, kind):
        expected = (
            kind.__name__ if isinstance(kind, type) else " or ".join(k.__name__ for k in kind)
        )
        raise ValueError(
            f"Field {name!r} in {record_name} must be {expected}, not {_type_name(field_value)}"
        )
    return field_value


def strings(record: dict[str, Any], name: str, record_name: str) -> tuple[str, ...]:
    """Return a field's list of strings as a tuple.

    Raises:
        ValueError: If the field is missing, not a list, or has a value that is not a string.
    """
    items = value(record, name, list, record_name)
    for item in items:
        if not isinstance(item, str):
            raise ValueError(
                f"Field {name!r} in {record_name} must list strings, not {_type_name(item)}"
            )
    return tuple(items)


def duration(record: dict[str, Any], name: str, record_name: str) -> timedelta:
    """Return a duration written as ``timedelta`` keyword arguments, such as ``{"days": 2}``.

    Raises:
        ValueError: If the field is missing, is not an object of numbers, or
            uses a unit other than days, hours, minutes, or seconds.
    """
    duration_name = f"duration {name!r} of {record_name}"
    units = check_fields(value(record, name, dict, record_name), set(DURATION_UNITS), duration_name)
    if not units:
        raise ValueError(f"{duration_name} must have at least one unit")
    for unit in units:
        value(units, unit, (int, float), duration_name)
    return timedelta(**units)


def optional_duration(record: dict[str, Any], name: str, record_name: str) -> timedelta | None:
    """Return a duration that may be ``null`` or omitted, or ``None`` if it is.

    Raises:
        ValueError: If the field is present but not a valid duration.
    """
    return None if record.get(name) is None else duration(record, name, record_name)
