"""Restrict development scripts to databases on this machine.

Development only. The debug, seed, and evaluation scripts write development
data, so every database connection they open must reach this machine. Every
candidate destination is checked before connecting, and every new connection's
actual target is checked before it is used.
"""

import ipaddress
import os
from collections.abc import Mapping
from typing import Any

from psycopg.conninfo import conninfo_to_dict
from sqlalchemy import Engine, event


class LocalDatabaseRefusedError(Exception):
    """Raised when a database destination is not on this machine."""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_local_host(host: str) -> bool:
    """Return whether a libpq host is this machine: loopback, or a Unix socket directory.

    An empty entry is libpq's default, the local Unix socket.
    """
    return not host or host.startswith("/") or _is_loopback(host)


def _nonlocal(hosts: str | None, addresses: str | None) -> list[str]:
    """Return the entries of libpq's comma-separated host and address lists that are not local."""
    bad = [h for h in (hosts or "").split(",") if not _is_local_host(h.strip())]
    return bad + [
        a for a in (addresses or "").split(",") if a.strip() and not _is_loopback(a.strip())
    ]


def checkpoint_conninfo(engine: Engine) -> str:
    """Return the libpq connection string the checkpoint connection uses for ``engine``."""
    return engine.url.set(drivername="postgresql").render_as_string(hide_password=False)


def _require_local_parameters(parameters: Mapping[str, Any]) -> None:
    """Refuse libpq connection parameters that name a destination other than this machine.

    libpq tries every host and address of a comma-separated list in turn, so
    every candidate must be local. ``PGHOST`` supplies the hosts when the
    parameters name none, and ``PGHOSTADDR`` supplies the addresses when they
    name none, even if they name a local host. A connection service, whose
    destinations are defined elsewhere, is refused.
    """
    if parameters.get("service") or os.environ.get("PGSERVICE"):
        raise LocalDatabaseRefusedError(
            "Refusing a database connection service; name a local host in DATABASE_URL."
        )
    hosts = str(parameters.get("host") or os.environ.get("PGHOST") or "")
    addresses = str(parameters.get("hostaddr") or os.environ.get("PGHOSTADDR") or "")
    bad = _nonlocal(hosts, addresses)
    if bad:
        raise LocalDatabaseRefusedError(
            f"Refusing database destinations {bad}; development scripts write to local "
            "development databases only."
        )


def require_local_destinations(engine: Engine) -> None:
    """Refuse an engine whose pooled connections could reach another machine.

    Checks the connection parameters SQLAlchemy passes to the driver.

    Args:
        engine: The engine whose configuration to check.

    Raises:
        LocalDatabaseRefusedError: If a candidate destination is not local.
    """
    _require_local_parameters(engine.dialect.create_connect_args(engine.url)[1])


def require_local_checkpoint_destinations(engine: Engine) -> None:
    """Refuse a checkpoint connection for ``engine`` that could reach another machine.

    The checkpoint connection does not go through SQLAlchemy: libpq reads
    ``checkpoint_conninfo(engine)`` itself, so its destinations are checked
    as libpq reads them. Call this before opening a checkpoint connection.

    Args:
        engine: The engine whose database stores the checkpoints.

    Raises:
        LocalDatabaseRefusedError: If a candidate destination is not local.
    """
    _require_local_parameters(conninfo_to_dict(checkpoint_conninfo(engine)))


def require_local_target(info: Any) -> None:
    """Refuse an open connection whose actual host or address is not this machine.

    Args:
        info: The psycopg connection's ``info``.

    Raises:
        LocalDatabaseRefusedError: If the connection's host or address is not local.
    """
    if _nonlocal(info.host, info.hostaddr):
        raise LocalDatabaseRefusedError(
            f"Refusing a database connection to host {info.host!r} (address "
            f"{info.hostaddr!r}); development scripts write to local development databases only."
        )


def _check_new_connection(dbapi_connection: Any, _record: Any) -> None:
    try:
        require_local_target(dbapi_connection.info)
    except LocalDatabaseRefusedError:
        dbapi_connection.close()
        raise


def enforce_local_database(engine: Engine) -> None:
    """Allow ``engine`` to connect only to this machine, for every connection it opens.

    Every candidate destination is checked before connecting, and every new
    pooled connection is checked against its actual target before it is
    used, so a failover to another host cannot slip through after a local
    first connection. A checkpoint connection, which the engine does not
    pool, must be checked with ``require_local_checkpoint_destinations``
    before it opens and with ``require_local_target`` when it opens.

    Args:
        engine: The engine the script uses for every pooled connection.

    Raises:
        LocalDatabaseRefusedError: If a destination is not local.
    """
    require_local_destinations(engine)
    if not event.contains(engine, "connect", _check_new_connection):
        event.listen(engine, "connect", _check_new_connection)
    with engine.connect():
        pass
