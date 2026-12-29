import math
import sys
from typing import cast

import pytest
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.investigations.diagnosis import InvestigationOutcome
from agentic_technical_intelligence.investigations.job_queue import (
    LEASE_DURATION_SECONDS,
    MAX_LEASE_DURATION_SECONDS,
    MIN_LEASE_DURATION_SECONDS,
    POSTGRESQL_MAX_TIMEOUT_MS,
    LeaseConfigurationError,
    lease_timings,
)
from agentic_technical_intelligence.investigations.processing import process_next_job


def test_default_lease_keeps_its_timeouts() -> None:
    timings = lease_timings(LEASE_DURATION_SECONDS)

    assert LEASE_DURATION_SECONDS == 30
    assert timings.heartbeat_interval_seconds == 10
    assert timings.heartbeat_timeout_ms == 10_000
    assert timings.checkpoint_transaction_timeout_ms == 5_000


def test_minimum_lease_is_supported_with_ordered_timeouts() -> None:
    timings = lease_timings(MIN_LEASE_DURATION_SECONDS)

    assert MIN_LEASE_DURATION_SECONDS == 1.0
    assert timings.heartbeat_timeout_ms == 333
    assert timings.checkpoint_transaction_timeout_ms == 166


def test_maximum_lease_uses_postgresqls_largest_timeout() -> None:
    timings = lease_timings(MAX_LEASE_DURATION_SECONDS)

    assert MAX_LEASE_DURATION_SECONDS == 6_442_450.943
    assert timings.heartbeat_timeout_ms == POSTGRESQL_MAX_TIMEOUT_MS == 2_147_483_647
    assert timings.checkpoint_transaction_timeout_ms == 1_073_741_823


def test_lease_just_below_the_maximum_is_supported() -> None:
    timings = lease_timings(MAX_LEASE_DURATION_SECONDS - 0.001)

    assert timings.heartbeat_timeout_ms <= POSTGRESQL_MAX_TIMEOUT_MS


@pytest.mark.parametrize(
    "lease_seconds",
    [
        0.999,
        0.6,
        0.003,
        0.0,
        -30.0,
        math.nan,
        math.inf,
        -math.inf,
        MAX_LEASE_DURATION_SECONDS + 0.001,
        10_000_000,
        1e300,
        1.7e308,
        sys.float_info.max,
    ],
    ids=[
        "just-below-minimum",
        "sub-second",
        "milliseconds",
        "zero",
        "negative",
        "nan",
        "inf",
        "negative-inf",
        "just-above-maximum",
        "ten-million-seconds",
        "1e300",
        "1.7e308",
        "largest-float",
    ],
)
def test_unsupported_lease_is_rejected(lease_seconds: float) -> None:
    with pytest.raises(LeaseConfigurationError, match="from 1.0 to 6442450.943 seconds"):
        lease_timings(lease_seconds)


@pytest.mark.parametrize("value", ["30", None, b"30"], ids=["str", "none", "bytes"])
def test_non_numeric_lease_is_rejected_as_configuration_error(value: object) -> None:
    with pytest.raises(LeaseConfigurationError):
        lease_timings(value)  # pyrefly: ignore[bad-argument-type]


def test_integer_lease_is_supported() -> None:
    assert lease_timings(30) == lease_timings(30.0)


@pytest.mark.parametrize(
    "lease_seconds", [1.0, 1.001, 1.7, 2.9, 7.3, 30.0, 3600.0, MAX_LEASE_DURATION_SECONDS]
)
def test_rounded_timeouts_keep_their_ordering(lease_seconds: float) -> None:
    timings = lease_timings(lease_seconds)
    lease_ms = int(lease_seconds * 1000)

    # A checkpoint transaction ends within half a heartbeat timeout, so a renewal blocked by
    # it still succeeds; three renewal attempts fit in one lease; PostgreSQL accepts both.
    assert 0 < 2 * timings.checkpoint_transaction_timeout_ms <= timings.heartbeat_timeout_ms
    assert timings.heartbeat_timeout_ms <= POSTGRESQL_MAX_TIMEOUT_MS
    assert 3 * timings.heartbeat_timeout_ms <= lease_ms
    assert timings.heartbeat_timeout_ms == pytest.approx(
        timings.heartbeat_interval_seconds * 1000, abs=1
    )


class _UnusedSessionFactory:
    def __call__(self) -> Session:
        raise AssertionError("The database was used unexpectedly.")

    def begin(self) -> Session:
        raise AssertionError("The database was used unexpectedly.")


def test_unsupported_lease_is_rejected_before_any_job_is_claimed() -> None:
    session_factory = cast(sessionmaker[Session], _UnusedSessionFactory())

    for lease_seconds in (0.003, 10_000_000, 1.7e308):
        with pytest.raises(LeaseConfigurationError):
            process_next_job(
                session_factory,
                lambda job_id, investigation_id, cancellation: InvestigationOutcome(""),
                lease_seconds,
            )
        with pytest.raises(LeaseConfigurationError):
            process_next_job(session_factory, lease_seconds=lease_seconds)


def test_unsupported_lease_error_is_a_configuration_value_error() -> None:
    assert issubclass(LeaseConfigurationError, ValueError)
