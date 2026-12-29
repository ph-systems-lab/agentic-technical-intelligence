import sys
from collections.abc import Callable, Iterator
from types import ModuleType, SimpleNamespace

import debug_investigation
import pytest
import seed_api_authentication
import seed_demo_engineers
import seed_import_diagnostics
import seed_service_incidents
import seed_synthetic
from local_database import (
    LocalDatabaseRefusedError,
    require_local_checkpoint_destinations,
    require_local_destinations,
    require_local_target,
)
from local_database import _check_new_connection as check_new_connection
from sqlalchemy import create_engine

from agentic_technical_intelligence.database import get_engine

URL = "postgresql+psycopg://ati:pw@localhost:5432/ati"
DESTINATION_VARIABLES = ("PGHOST", "PGHOSTADDR", "PGSERVICE")
# The pooled connections' parameters, as SQLAlchemy passes them to the driver,
# and the checkpoint connection's, as libpq reads its connection string.
CHECKS = pytest.mark.parametrize(
    "check",
    [require_local_destinations, require_local_checkpoint_destinations],
    ids=["pooled", "checkpoint"],
)


@pytest.fixture(autouse=True)
def _no_environment_destinations(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in DESTINATION_VARIABLES:
        monkeypatch.delenv(variable, raising=False)


# Candidate destinations


@pytest.mark.parametrize(
    "url",
    [
        # A failover list whose first host is local.
        f"{URL}?host=localhost,db.example.invalid",
        "postgresql+psycopg://ati:pw@localhost,db.example.invalid:5432/ati",
        # A localhost URL whose query parameters connect somewhere else.
        f"{URL}?host=192.0.2.10",
        f"{URL}?hostaddr=203.0.113.7",
        # A local host name with a nonlocal address that libpq connects to instead.
        f"{URL}?hostaddr=127.0.0.1,203.0.113.7",
        f"{URL}?service=production",
    ],
)
@CHECKS
def test_every_candidate_destination_must_be_local(url: str, check: Callable) -> None:
    with pytest.raises(LocalDatabaseRefusedError, match="Refusing"):
        check(create_engine(url))


@CHECKS
@pytest.mark.parametrize("variable", DESTINATION_VARIABLES)
def test_environment_destinations_count_when_the_url_names_none(
    monkeypatch: pytest.MonkeyPatch, variable: str, check: Callable
) -> None:
    monkeypatch.setenv(variable, "203.0.113.7")

    with pytest.raises(LocalDatabaseRefusedError, match="Refusing"):
        check(create_engine("postgresql+psycopg://ati:pw@/ati"))


@CHECKS
def test_pghostaddr_counts_when_the_url_names_a_local_host_but_no_address(
    monkeypatch: pytest.MonkeyPatch, check: Callable
) -> None:
    # libpq connects to PGHOSTADDR, not to localhost, when the URL names no hostaddr.
    monkeypatch.setenv("PGHOSTADDR", "203.0.113.7")

    with pytest.raises(LocalDatabaseRefusedError, match="203.0.113.7"):
        check(create_engine(URL))


@CHECKS
def test_pghost_does_not_count_when_the_url_names_a_host(
    monkeypatch: pytest.MonkeyPatch, check: Callable
) -> None:
    monkeypatch.setenv("PGHOST", "db.example.invalid")

    check(create_engine(URL))


@pytest.mark.parametrize(
    "url",
    [
        URL,
        "postgresql+psycopg://ati:pw@127.0.0.1:5432/ati",
        "postgresql+psycopg://ati:pw@[::1]:5432/ati",
        f"{URL}?host=127.0.0.1,::1",
        f"{URL}?hostaddr=127.0.0.1",
        f"{URL}?host=/run/postgresql",
        "postgresql+psycopg://ati:pw@/ati",
    ],
)
@CHECKS
def test_loopback_and_unix_socket_destinations_are_local(url: str, check: Callable) -> None:
    check(create_engine(url))


@CHECKS
def test_local_environment_destinations_are_local(
    monkeypatch: pytest.MonkeyPatch, check: Callable
) -> None:
    monkeypatch.setenv("PGHOST", "localhost")
    monkeypatch.setenv("PGHOSTADDR", "127.0.0.1")

    check(create_engine("postgresql+psycopg://ati:pw@/ati"))


ALL_LOCAL_FAILOVER = "postgresql+psycopg://ati:pw@/ati?host=localhost:5432&host=127.0.0.1:5432"


def test_an_all_local_failover_list_with_ports_is_local_for_pooled_connections() -> None:
    # SQLAlchemy passes host=localhost,127.0.0.1 and port=5432,5432 to the driver.
    require_local_destinations(create_engine(ALL_LOCAL_FAILOVER))


def test_an_all_local_failover_list_with_ports_is_refused_for_checkpoint_connections() -> None:
    # libpq reads the rendered string's last host, "127.0.0.1:5432", as a host name.
    with pytest.raises(LocalDatabaseRefusedError, match="127.0.0.1:5432"):
        require_local_checkpoint_destinations(create_engine(ALL_LOCAL_FAILOVER))


# Actual connection targets


@pytest.mark.parametrize(
    ("host", "hostaddr"),
    [("db.example.invalid", "203.0.113.7"), ("localhost", "203.0.113.7"), ("10.0.0.5", "")],
)
def test_a_connection_to_another_machine_is_refused(host: str, hostaddr: str) -> None:
    with pytest.raises(LocalDatabaseRefusedError, match="Refusing"):
        require_local_target(SimpleNamespace(host=host, hostaddr=hostaddr))


@pytest.mark.parametrize(
    ("host", "hostaddr"),
    [("localhost", "127.0.0.1"), ("127.0.0.1", "127.0.0.1"), ("::1", "::1"), ("/run/pg", "")],
)
def test_loopback_and_unix_socket_connections_are_local(host: str, hostaddr: str) -> None:
    require_local_target(SimpleNamespace(host=host, hostaddr=hostaddr))


def test_a_new_pooled_connection_to_another_machine_is_closed_and_refused() -> None:
    closed: list[bool] = []
    connection = SimpleNamespace(
        info=SimpleNamespace(host="db.example.invalid", hostaddr="203.0.113.7"),
        close=lambda: closed.append(True),
    )

    with pytest.raises(LocalDatabaseRefusedError):
        check_new_connection(connection, None)

    assert closed == [True]


# Debug and seed scripts


@pytest.fixture
def fresh_engine() -> Iterator[None]:
    """Create the process-wide engine from this test's ``DATABASE_URL``."""
    get_engine.cache_clear()
    yield
    get_engine.cache_clear()


# Each script's entry point, and the function through which it writes.
SCRIPTS = [
    (debug_investigation, "queue_debug_investigation"),
    (seed_api_authentication, "seed_api_authentication_data"),
    (seed_demo_engineers, "seed_demo_engineers"),
    (seed_import_diagnostics, "seed_import_diagnostics_data"),
    (seed_service_incidents, "seed_service_incident_data"),
    (seed_synthetic, "seed_synthetic_data"),
]


@pytest.mark.usefixtures("fresh_engine")
@pytest.mark.parametrize(("script", "writer"), SCRIPTS, ids=lambda v: getattr(v, "__name__", v))
@pytest.mark.parametrize(
    ("url", "environment"),
    [
        (f"{URL}?host=db.example.invalid", {}),
        (f"{URL}?hostaddr=203.0.113.7", {}),
        ("postgresql+psycopg://ati:pw@localhost,db.example.invalid:5432/ati", {}),
        ("postgresql+psycopg://ati:pw@/ati", {"PGHOST": "db.example.invalid"}),
        ("postgresql+psycopg://ati:pw@/ati", {"PGSERVICE": "production"}),
        (URL, {"PGHOSTADDR": "203.0.113.7"}),
    ],
    ids=["host-override", "hostaddr-override", "failover", "pghost", "pgservice", "pghostaddr"],
)
def test_scripts_refuse_nonlocal_destinations_before_writing(
    monkeypatch: pytest.MonkeyPatch,
    script: ModuleType,
    writer: str,
    url: str,
    environment: dict[str, str],
) -> None:
    def unexpected(*_args: object) -> None:
        raise AssertionError("The script used the database despite a nonlocal destination.")

    monkeypatch.setenv("DATABASE_URL", url)
    for variable, value in environment.items():
        monkeypatch.setenv(variable, value)
    monkeypatch.setattr(sys, "argv", [f"{script.__name__}.py"])
    monkeypatch.setattr(script, "get_session_factory", unexpected)
    monkeypatch.setattr(script, writer, unexpected)

    with pytest.raises(LocalDatabaseRefusedError, match="Refusing"):
        script.main()
