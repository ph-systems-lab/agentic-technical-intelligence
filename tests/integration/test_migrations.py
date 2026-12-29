import io
import re
import uuid
from pathlib import Path
from unittest.mock import ANY

import psycopg
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres import PostgresSaver
from model_fakes import GROUNDED_RESULT
from sqlalchemy import URL, create_engine, pool, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management import models as _api_management_models  # noqa: F401
from agentic_technical_intelligence.audit import models as _audit_models  # noqa: F401
from agentic_technical_intelligence.database import Base
from agentic_technical_intelligence.incidents import models as _incident_models  # noqa: F401
from agentic_technical_intelligence.investigations import models as _investigation_models  # noqa: F401
from agentic_technical_intelligence.investigations.checkpoints import (
    CHECKPOINT_SCHEMA,
    CHECKPOINT_TABLES,
    connect_checkpoint_database,
)
from agentic_technical_intelligence.investigations.job_queue import claim_next_job
from agentic_technical_intelligence.investigations.processing import (
    process_next_job,
)

from .access_helpers import authorized_investigation_fields

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"

# Domain schemas required by ARCHITECTURE.md (Data architecture) and ADR-005.
EXPECTED_SCHEMAS = {
    "customers",
    "api_management",
    "documentation",
    "incidents",
    "investigations",
    "identity",
    "audit",
}


def _run(database_url: URL, action: str, revision: str) -> None:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        # Alembic owns the transaction, as in migrations/env.py, so revisions can use
        # autocommit blocks.
        with engine.connect() as connection:
            config = Config(str(ALEMBIC_INI))
            config.attributes["connection"] = connection
            getattr(command, action)(config, revision)
    finally:
        engine.dispose()


def _schemas(database_url: URL) -> set[str]:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            rows = connection.execute(text("SELECT schema_name FROM information_schema.schemata"))
            return set(rows.scalars())
    finally:
        engine.dispose()


def _current_revisions(database_url: URL) -> list[str]:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            rows = connection.execute(text("SELECT version_num FROM alembic_version"))
            return list(rows.scalars())
    finally:
        engine.dispose()


def _table_exists(database_url: URL, qualified_name: str) -> bool:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            query = text("SELECT to_regclass(:name) IS NOT NULL")
            return connection.execute(query, {"name": qualified_name}).scalar_one()
    finally:
        engine.dispose()


def _head_revision() -> str:
    head = ScriptDirectory.from_config(Config(str(ALEMBIC_INI))).get_current_head()
    assert head is not None
    return head


def test_upgrade_creates_domain_schemas_on_fresh_database(fresh_database_url: URL) -> None:
    assert not EXPECTED_SCHEMAS & _schemas(fresh_database_url)

    _run(fresh_database_url, "upgrade", "head")

    assert _schemas(fresh_database_url) >= EXPECTED_SCHEMAS
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_upgrade_again_succeeds_without_changes(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "upgrade", "head")

    assert _schemas(fresh_database_url) >= EXPECTED_SCHEMAS
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_downgrade_to_base_removes_domain_schemas(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "downgrade", "base")

    assert not EXPECTED_SCHEMAS & _schemas(fresh_database_url)
    assert _current_revisions(fresh_database_url) == []


def test_upgrade_creates_investigations_table_on_fresh_database(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")

    assert _table_exists(fresh_database_url, "investigations.investigations")


def test_upgrade_existing_database_adds_investigations_table(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "0001")
    assert not _table_exists(fresh_database_url, "investigations.investigations")

    _run(fresh_database_url, "upgrade", "head")

    assert _table_exists(fresh_database_url, "investigations.investigations")
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_downgrade_removes_investigations_table(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "downgrade", "0001")

    assert not _table_exists(fresh_database_url, "investigations.investigations")
    assert _schemas(fresh_database_url) >= EXPECTED_SCHEMAS


def _execute(database_url: URL, statement: str) -> None:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(text(statement))
    finally:
        engine.dispose()


INSERT_PENDING_INVESTIGATION = (
    "INSERT INTO investigations.investigations "
    "(id, customer_reference, problem_description, status) "
    "VALUES ('00000000-0000-0000-0000-000000000001', 'CUST-1001', 'Imports fail.', 'pending')"
)
MARK_INVESTIGATION_RUNNING = (
    "UPDATE investigations.investigations SET status = 'running' "
    "WHERE id = '00000000-0000-0000-0000-000000000001'"
)


def test_upgrade_creates_jobs_table_on_fresh_database(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")

    assert _table_exists(fresh_database_url, "investigations.jobs")


def test_upgrade_existing_database_keeps_investigations_and_adds_jobs(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0002")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)

    _run(fresh_database_url, "upgrade", "head")

    assert _table_exists(fresh_database_url, "investigations.jobs")
    _execute(fresh_database_url, MARK_INVESTIGATION_RUNNING)
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_downgrade_removes_jobs_table_and_running_status(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "downgrade", "0002")

    assert not _table_exists(fresh_database_url, "investigations.jobs")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)
    with pytest.raises(IntegrityError, match="ck_investigations_status"):
        _execute(fresh_database_url, MARK_INVESTIGATION_RUNNING)


def _columns(database_url: URL, table: str) -> set[str]:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'investigations' AND table_name = :table"
                ),
                {"table": table},
            )
            return set(rows.scalars())
    finally:
        engine.dispose()


def test_upgrade_gives_running_jobs_from_before_leases_an_expired_lease(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0003")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)
    _execute(fresh_database_url, MARK_INVESTIGATION_RUNNING)
    _execute(
        fresh_database_url,
        "INSERT INTO investigations.jobs (investigation_id, status, started_at) "
        "VALUES ('00000000-0000-0000-0000-000000000001', 'running', now())",
    )

    _run(fresh_database_url, "upgrade", "head")

    engine = create_engine(fresh_database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            lease_token, expired, attempts = connection.execute(
                text(
                    "SELECT lease_token, lease_expires_at <= now(), attempts "
                    "FROM investigations.jobs"
                )
            ).one()
        with Session(engine) as session, session.begin():
            recovered = claim_next_job(session)
            assert recovered is not None
            assert recovered.attempts == 2
    finally:
        engine.dispose()
    assert lease_token is not None
    assert expired is True
    assert attempts == 1


def test_downgrade_removes_job_lease_columns(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")
    assert {"lease_token", "lease_expires_at", "attempts"} <= _columns(fresh_database_url, "jobs")

    _run(fresh_database_url, "downgrade", "0003")

    assert not {"lease_token", "lease_expires_at", "attempts"} & _columns(
        fresh_database_url, "jobs"
    )


COMPLETE_INVESTIGATION = (
    "UPDATE investigations.investigations SET status = 'completed', result = 'Done.' "
    "WHERE id = '00000000-0000-0000-0000-000000000001'"
)


def test_upgrade_existing_database_allows_completed_investigations_with_results(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0004")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)
    _execute(fresh_database_url, MARK_INVESTIGATION_RUNNING)

    _run(fresh_database_url, "upgrade", "head")

    assert "result" in _columns(fresh_database_url, "investigations")
    _execute(fresh_database_url, COMPLETE_INVESTIGATION)
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_downgrade_removes_investigation_results_and_completed_status(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "downgrade", "0004")

    assert "result" not in _columns(fresh_database_url, "investigations")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)
    with pytest.raises(IntegrityError, match="ck_investigations_status"):
        _execute(
            fresh_database_url,
            "UPDATE investigations.investigations SET status = 'completed' "
            "WHERE id = '00000000-0000-0000-0000-000000000001'",
        )


def _legacy_investigation(label: str, status: str, created_at: str = "now()") -> str:
    return (
        "INSERT INTO investigations.investigations "
        "(id, customer_reference, problem_description, status, created_at) "
        f"VALUES ('{label}', 'CUST-1001', 'Imports fail.', '{status}', {created_at})"
    )


def _legacy_job(investigation_id: str, status: str, lease: str = "NULL, NULL") -> str:
    completed_at = "now()" if status == "completed" else "NULL"
    attempts = 0 if status == "queued" else 1
    started_at = "NULL" if status == "queued" else "now()"
    return (
        "INSERT INTO investigations.jobs (investigation_id, status, started_at, completed_at, "
        f"lease_token, lease_expires_at, attempts) VALUES ('{investigation_id}', '{status}', "
        f"{started_at}, {completed_at}, {lease}, {attempts})"
    )


def _authorize_all_investigations(session_factory: sessionmaker[Session]) -> None:
    """Give every investigation an authorized initiating engineer, as an operator could.

    Investigations from before customer access are never executed without one, so
    this lets the recovery tests below observe execution.
    """
    authorization = authorized_investigation_fields(session_factory)
    with session_factory.begin() as session:
        session.execute(
            text(
                "UPDATE investigations.investigations SET customer_id = :customer_id, "
                "created_by_engineer_id = :created_by_engineer_id"
            ),
            authorization,
        )


def test_upgrade_reopens_running_investigations_whose_jobs_all_completed(
    fresh_database_url: URL,
) -> None:
    stranded = "00000000-0000-0000-0000-00000000000a"
    stranded_with_two_jobs = "00000000-0000-0000-0000-00000000000b"
    actively_running = "00000000-0000-0000-0000-00000000000c"
    pending = "00000000-0000-0000-0000-00000000000d"
    _run(fresh_database_url, "upgrade", "0004")
    for statement in [
        # Jobs completed by early versions never completed their investigations.
        _legacy_investigation(stranded, "running"),
        _legacy_job(stranded, "completed"),
        _legacy_investigation(stranded_with_two_jobs, "running"),
        _legacy_job(stranded_with_two_jobs, "completed"),
        _legacy_job(stranded_with_two_jobs, "completed"),
        # Must be left alone: a job that still holds an active lease, and a queued job.
        _legacy_investigation(actively_running, "running"),
        _legacy_job(actively_running, "running", "gen_random_uuid(), now() + interval '1 hour'"),
        _legacy_investigation(pending, "pending"),
        _legacy_job(pending, "queued"),
    ]:
        _execute(fresh_database_url, statement)

    _run(fresh_database_url, "upgrade", "head")

    engine = create_engine(fresh_database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            jobs = {
                row.id: row
                for row in connection.execute(
                    text(
                        "SELECT id, investigation_id::text AS investigation_id, status, "
                        "lease_token IS NOT NULL AS leased, lease_expires_at <= now() AS expired, "
                        "completed_at IS NULL AS not_completed, attempts "
                        "FROM investigations.jobs ORDER BY id"
                    )
                )
            }
        assert [(job.investigation_id, job.status) for job in jobs.values()] == [
            (stranded, "running"),
            (stranded_with_two_jobs, "completed"),
            (stranded_with_two_jobs, "running"),
            (actively_running, "running"),
            (pending, "queued"),
        ]
        for reopened in (jobs[1], jobs[3]):
            assert reopened.leased and reopened.expired and reopened.not_completed
            assert reopened.attempts == 1
        assert jobs[4].expired is False

        # The existing recovery path completes the stranded investigations with real results.
        session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        _authorize_all_investigations(session_factory)
        while process_next_job(session_factory):
            pass
        with engine.connect() as connection:
            investigations = {
                row.id: row
                for row in connection.execute(
                    text("SELECT id::text AS id, status, result FROM investigations.investigations")
                )
            }
            job_count = connection.execute(
                text("SELECT count(*) FROM investigations.jobs")
            ).scalar_one()
    finally:
        engine.dispose()

    for investigation_id in (stranded, stranded_with_two_jobs, pending):
        investigation = investigations[investigation_id]
        assert investigation.status == "completed"
        assert investigation.result == GROUNDED_RESULT
    assert investigations[actively_running].status == "running"
    assert investigations[actively_running].result is None
    assert job_count == 5, "Reconciliation must not create jobs."


def _jobs_by_investigation(database_url: URL) -> list[tuple[str, int, str, bool, int]]:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT investigation_id::text, id, status, lease_token IS NULL, attempts "
                    "FROM investigations.jobs ORDER BY id"
                )
            )
            return [tuple(row) for row in rows]
    finally:
        engine.dispose()


def test_upgrade_enqueues_one_job_for_each_pending_investigation_without_jobs(
    fresh_database_url: URL,
) -> None:
    oldest = "00000000-0000-0000-0000-0000000000a1"
    middle = "00000000-0000-0000-0000-0000000000a2"
    newest = "00000000-0000-0000-0000-0000000000a3"
    pending_with_job = "00000000-0000-0000-0000-0000000000b1"
    actively_running = "00000000-0000-0000-0000-0000000000c1"
    _run(fresh_database_url, "upgrade", "0004")
    for statement in [
        # Created by an early version, before jobs were enqueued on creation; inserted out of order.
        _legacy_investigation(newest, "pending", "now() - interval '1 minute'"),
        _legacy_investigation(oldest, "pending", "now() - interval '3 minutes'"),
        _legacy_investigation(middle, "pending", "now() - interval '2 minutes'"),
        # Must keep their existing jobs.
        _legacy_investigation(pending_with_job, "pending"),
        _legacy_job(pending_with_job, "queued"),
        _legacy_investigation(actively_running, "running"),
        _legacy_job(actively_running, "running", "gen_random_uuid(), now() + interval '1 hour'"),
    ]:
        _execute(fresh_database_url, statement)
    existing_jobs = _jobs_by_investigation(fresh_database_url)

    _run(fresh_database_url, "upgrade", "head")

    jobs = _jobs_by_investigation(fresh_database_url)
    assert jobs[:2] == existing_jobs, "Existing jobs must be preserved."
    new_jobs = jobs[2:]
    # One queued job each, without a lease or attempts, in investigation creation order.
    assert [(job[0], job[2], job[3], job[4]) for job in new_jobs] == [
        (oldest, "queued", True, 0),
        (middle, "queued", True, 0),
        (newest, "queued", True, 0),
    ]

    # Repeating the upgrade, including rerunning this revision's SQL, creates no duplicates.
    _run(fresh_database_url, "upgrade", "head")
    assert _jobs_by_investigation(fresh_database_url) == jobs
    _run(fresh_database_url, "downgrade", "0004")
    _run(fresh_database_url, "upgrade", "head")
    assert _jobs_by_investigation(fresh_database_url) == jobs

    engine = create_engine(fresh_database_url, poolclass=pool.NullPool)
    try:
        session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        _authorize_all_investigations(session_factory)
        while process_next_job(session_factory):
            pass
        with engine.connect() as connection:
            rows = connection.execute(
                text("SELECT id::text AS id, status FROM investigations.investigations")
            )
            statuses = {row.id: row.status for row in rows}
    finally:
        engine.dispose()
    assert statuses == {
        oldest: "completed",
        middle: "completed",
        newest: "completed",
        pending_with_job: "completed",
        actively_running: "running",
    }
    assert len(_jobs_by_investigation(fresh_database_url)) == len(jobs)


def _job_rows(database_url: URL) -> dict[int, tuple[object, ...]]:
    """Return every job's full state, keyed by job ID."""
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT id, investigation_id::text, status, lease_token::text, "
                    "lease_expires_at, started_at, completed_at, attempts "
                    "FROM investigations.jobs ORDER BY id"
                )
            )
            return {row[0]: tuple(row) for row in rows}
    finally:
        engine.dispose()


def test_upgrade_recovers_running_investigations_with_queued_sibling_jobs(
    fresh_database_url: URL,
) -> None:
    mixed = "00000000-0000-0000-0000-0000000000d1"
    with_active_lease = "00000000-0000-0000-0000-0000000000d2"
    with_expired_lease = "00000000-0000-0000-0000-0000000000d3"
    _run(fresh_database_url, "upgrade", "0004")
    for statement in [
        # A completed job, plus queued siblings that can never be claimed while it is running.
        _legacy_investigation(mixed, "running"),
        _legacy_job(mixed, "completed"),
        _legacy_job(mixed, "queued"),
        _legacy_job(mixed, "queued"),
        # A running job with an active lease: the migration must not touch it.
        _legacy_investigation(with_active_lease, "running"),
        _legacy_job(with_active_lease, "completed"),
        _legacy_job(with_active_lease, "running", "gen_random_uuid(), now() + interval '1 hour'"),
        # A running job with an expired lease is left to normal lease recovery.
        _legacy_investigation(with_expired_lease, "running"),
        _legacy_job(with_expired_lease, "completed"),
        _legacy_job(with_expired_lease, "running", "gen_random_uuid(), now() - interval '1 hour'"),
        _legacy_job(with_expired_lease, "queued"),
    ]:
        _execute(fresh_database_url, statement)
    before = _job_rows(fresh_database_url)
    completed_job, *queued_siblings = [job_id for job_id, row in before.items() if row[1] == mixed]

    _run(fresh_database_url, "upgrade", "head")

    after = _job_rows(fresh_database_url)
    changed = {job_id for job_id in before if after[job_id] != before[job_id]}
    assert changed == {completed_job}, "Only the completed job may be reopened."
    _, _, status, lease_token, lease_expires_at, _, completed_at, attempts = after[completed_job]
    assert status == "running"
    assert lease_token is not None and completed_at is None and attempts == 1
    assert len(after) == len(before), "Reconciliation must not create jobs."

    engine = create_engine(fresh_database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            assert connection.execute(
                text("SELECT lease_expires_at <= now() FROM investigations.jobs WHERE id = :id"),
                {"id": completed_job},
            ).scalar_one()
        session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        _authorize_all_investigations(session_factory)
        while process_next_job(session_factory):
            pass
        with engine.connect() as connection:
            rows = connection.execute(
                text("SELECT id::text AS id, status, result FROM investigations.investigations")
            )
            investigations = {row.id: row for row in rows}
    finally:
        engine.dispose()

    assert investigations[mixed].status == "completed"
    assert investigations[mixed].result == GROUNDED_RESULT
    assert investigations[with_expired_lease].status == "completed"
    assert investigations[with_active_lease].status == "running"
    final = _job_rows(fresh_database_url)
    for sibling in queued_siblings:
        assert final[sibling] == before[sibling], "Queued siblings must not be modified."
    active_jobs = [job_id for job_id, row in before.items() if row[1] == with_active_lease]
    assert [final[job_id] for job_id in active_jobs] == [before[job_id] for job_id in active_jobs]
    assert len(final) == len(before)


def _query(database_url: URL, statement: str) -> list[tuple]:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            return [tuple(row) for row in connection.execute(text(statement))]
    finally:
        engine.dispose()


CUSTOMER_ACCESS_TABLES = (
    "customers.customers",
    "identity.engineer_roles",
    "identity.customer_access_assignments",
)
INSERT_ENGINEER = (
    "INSERT INTO identity.engineers (id, oidc_issuer, oidc_subject) "
    "VALUES ('00000000-0000-0000-0000-00000000e001', 'https://idp.example.test', 'ada')"
)


def test_upgrade_creates_customer_access_tables_on_fresh_database(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "head")

    assert all(_table_exists(fresh_database_url, table) for table in CUSTOMER_ACCESS_TABLES)


def test_upgrade_existing_database_grants_no_customer_access(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "0006")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)
    _execute(fresh_database_url, INSERT_ENGINEER)

    _run(fresh_database_url, "upgrade", "head")

    assert _query(
        fresh_database_url,
        "SELECT customer_reference, customer_id, created_by_engineer_id "
        "FROM investigations.investigations",
    ) == [("CUST-1001", None, None)]
    assert _query(fresh_database_url, "SELECT count(*) FROM identity.engineer_roles") == [(0,)]
    assert _query(
        fresh_database_url, "SELECT count(*) FROM identity.customer_access_assignments"
    ) == [(0,)]
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_downgrade_removes_customer_access_and_keeps_investigations(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "head")
    _execute(fresh_database_url, INSERT_ENGINEER)
    _execute(
        fresh_database_url,
        "INSERT INTO customers.customers (id, reference, name) "
        "VALUES ('00000000-0000-0000-0000-00000000c001', 'CUST-1001', 'Example Corp')",
    )
    _execute(
        fresh_database_url,
        "INSERT INTO identity.customer_access_assignments (engineer_id, customer_id) "
        "VALUES ('00000000-0000-0000-0000-00000000e001', '00000000-0000-0000-0000-00000000c001')",
    )
    _execute(
        fresh_database_url,
        "INSERT INTO investigations.investigations "
        "(id, customer_id, customer_reference, problem_description, status) "
        "VALUES ('00000000-0000-0000-0000-000000000001', "
        "'00000000-0000-0000-0000-00000000c001', 'CUST-1001', 'Imports fail.', 'pending')",
    )

    _run(fresh_database_url, "downgrade", "0006")

    assert not any(_table_exists(fresh_database_url, table) for table in CUSTOMER_ACCESS_TABLES)
    assert _query(
        fresh_database_url, "SELECT customer_reference FROM investigations.investigations"
    ) == [("CUST-1001",)]
    assert _table_exists(fresh_database_url, "identity.engineers")


def _checkpoint_tables(database_url: URL) -> set[str]:
    """Return the schema-qualified names of the official checkpoint saver's tables."""
    rows = _query(
        database_url,
        "SELECT schemaname || '.' || tablename FROM pg_tables WHERE tablename LIKE 'checkpoint%'",
    )
    return {row[0] for row in rows}


OFFICIAL_CHECKPOINT_TABLES = {f"{CHECKPOINT_SCHEMA}.{table}" for table in CHECKPOINT_TABLES}


def test_upgrade_creates_official_checkpoint_tables_in_investigations_schema(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "head")

    assert _checkpoint_tables(fresh_database_url) == OFFICIAL_CHECKPOINT_TABLES


def test_upgrade_existing_database_adds_checkpoint_tables_and_keeps_data(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0007")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)
    assert _checkpoint_tables(fresh_database_url) == set()

    _run(fresh_database_url, "upgrade", "head")

    assert _checkpoint_tables(fresh_database_url) == OFFICIAL_CHECKPOINT_TABLES
    assert _query(fresh_database_url, "SELECT status FROM investigations.investigations") == [
        ("pending",)
    ]
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_migrated_checkpoint_schema_is_current_for_the_installed_saver(
    migrated_database_url: URL,
) -> None:
    # A newer library version with schema changes needs a new revision that runs setup() again.
    [(version,)] = _query(
        migrated_database_url, "SELECT max(v) FROM investigations.checkpoint_migrations"
    )

    assert version == len(PostgresSaver.MIGRATIONS) - 1


def test_downgrade_removes_checkpoints_keeps_investigations_and_upgrades_again(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "head")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)
    engine = create_engine(fresh_database_url, poolclass=pool.NullPool)
    try:
        with connect_checkpoint_database(engine) as connection:
            PostgresSaver(connection).put(
                {"configurable": {"thread_id": "investigation", "checkpoint_ns": ""}},
                empty_checkpoint(),
                {},
                {},
            )
    finally:
        engine.dispose()

    _run(fresh_database_url, "downgrade", "0007")

    assert _checkpoint_tables(fresh_database_url) == set()
    assert _query(fresh_database_url, "SELECT count(*) FROM investigations.investigations") == [
        (1,)
    ]
    _run(fresh_database_url, "upgrade", "head")
    assert _checkpoint_tables(fresh_database_url) == OFFICIAL_CHECKPOINT_TABLES
    assert _query(fresh_database_url, "SELECT count(*) FROM investigations.checkpoints") == [(0,)]


def _offline_sql(monkeypatch: pytest.MonkeyPatch, database_url: URL) -> str:
    """Return the SQL that ``alembic upgrade head --sql`` generates."""
    monkeypatch.setenv("DATABASE_URL", database_url.render_as_string(hide_password=False))
    output = io.StringIO()
    command.upgrade(Config(str(ALEMBIC_INI), output_buffer=output), "head", sql=True)
    return output.getvalue()


def _apply_sql_script(database_url: URL, script: str) -> None:
    """Run a generated script statement by statement, as psql would in autocommit mode."""
    conninfo = database_url.set(drivername="postgresql").render_as_string(hide_password=False)
    with psycopg.connect(conninfo, autocommit=True) as connection:
        for chunk in re.split(r";\s*\n\s*\n", script):
            statement = "\n".join(
                line for line in chunk.splitlines() if not line.startswith("--")
            ).strip()
            if statement and statement.upper() not in {"BEGIN", "COMMIT"}:
                # Executing the generated script's text is the point of this helper.
                connection.execute(statement)  # pyrefly: ignore[no-matching-overload]


def test_offline_sql_creates_the_same_checkpoint_schema_as_online_migration(
    fresh_database_url: URL, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _offline_sql(monkeypatch, fresh_database_url)
    for statement in PostgresSaver.MIGRATIONS:
        assert statement.strip().removesuffix(";") in script

    _apply_sql_script(fresh_database_url, script)

    assert _checkpoint_tables(fresh_database_url) == OFFICIAL_CHECKPOINT_TABLES
    assert _query(
        fresh_database_url, "SELECT max(v) FROM investigations.checkpoint_migrations"
    ) == [(len(PostgresSaver.MIGRATIONS) - 1,)]
    assert _current_revisions(fresh_database_url) == [_head_revision()]
    # The official saver recognizes the schema as current and changes nothing.
    engine = create_engine(fresh_database_url, poolclass=pool.NullPool)
    try:
        with connect_checkpoint_database(engine) as connection:
            PostgresSaver(connection).setup()
    finally:
        engine.dispose()
    assert _query(
        fresh_database_url, "SELECT count(*) FROM investigations.checkpoint_migrations"
    ) == [(len(PostgresSaver.MIGRATIONS),)]


def test_downgrade_removes_evidence_table(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")
    assert _table_exists(fresh_database_url, "investigations.evidence")

    _run(fresh_database_url, "downgrade", "0008")

    assert not _table_exists(fresh_database_url, "investigations.evidence")
    assert _table_exists(fresh_database_url, "investigations.checkpoints")


def test_downgrade_removes_diagnoses_table_and_keeps_evidence(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")
    assert _table_exists(fresh_database_url, "investigations.diagnoses")

    _run(fresh_database_url, "downgrade", "0009")

    assert not _table_exists(fresh_database_url, "investigations.diagnoses")
    assert _table_exists(fresh_database_url, "investigations.evidence")
    _run(fresh_database_url, "upgrade", "head")
    assert _table_exists(fresh_database_url, "investigations.diagnoses")


API_AUTHENTICATION_TABLES = (
    "api_management.api_keys",
    "api_management.authentication_failures",
)


def test_upgrade_existing_database_adds_empty_api_authentication_tables(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0010")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)

    _run(fresh_database_url, "upgrade", "head")

    for table in API_AUTHENTICATION_TABLES:
        assert _query(fresh_database_url, f"SELECT count(*) FROM {table}") == [(0,)]
    assert _query(fresh_database_url, "SELECT count(*) FROM investigations.investigations") == [
        (1,)
    ]
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_downgrade_removes_api_authentication_tables_and_upgrades_again(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "downgrade", "0010")

    for table in API_AUTHENTICATION_TABLES:
        assert not _table_exists(fresh_database_url, table)
    assert _table_exists(fresh_database_url, "investigations.diagnoses")
    _run(fresh_database_url, "upgrade", "head")
    for table in API_AUTHENTICATION_TABLES:
        assert _table_exists(fresh_database_url, table)


IMPORT_TABLES = ("api_management.integrations", "api_management.import_jobs")


def test_upgrade_existing_database_adds_empty_import_tables(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "0011")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)

    _run(fresh_database_url, "upgrade", "head")

    for table in IMPORT_TABLES:
        assert _query(fresh_database_url, f"SELECT count(*) FROM {table}") == [(0,)]
    assert _query(fresh_database_url, "SELECT count(*) FROM investigations.investigations") == [
        (1,)
    ]
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_downgrade_removes_import_tables_and_upgrades_again(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "downgrade", "0011")

    for table in IMPORT_TABLES:
        assert not _table_exists(fresh_database_url, table)
    for table in API_AUTHENTICATION_TABLES:
        assert _table_exists(fresh_database_url, table)
    _run(fresh_database_url, "upgrade", "head")
    for table in IMPORT_TABLES:
        assert _table_exists(fresh_database_url, table)


INCIDENT_TABLES = (
    "incidents.incidents",
    "incidents.incident_services",
    "incidents.incident_customers",
    "incidents.incident_updates",
)


def test_upgrade_existing_database_adds_empty_incident_tables(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "0012")
    _execute(fresh_database_url, INSERT_PENDING_INVESTIGATION)

    _run(fresh_database_url, "upgrade", "head")

    for table in INCIDENT_TABLES:
        assert _query(fresh_database_url, f"SELECT count(*) FROM {table}") == [(0,)]
    assert _query(fresh_database_url, "SELECT count(*) FROM investigations.investigations") == [
        (1,)
    ]
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_downgrade_removes_incident_tables_and_upgrades_again(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "downgrade", "0012")

    for table in INCIDENT_TABLES:
        assert not _table_exists(fresh_database_url, table)
    for table in IMPORT_TABLES:
        assert _table_exists(fresh_database_url, table)
    _run(fresh_database_url, "upgrade", "head")
    for table in INCIDENT_TABLES:
        assert _table_exists(fresh_database_url, table)


def _grant_role(role: str) -> str:
    return (
        "INSERT INTO identity.engineer_roles (engineer_id, role) "
        f"VALUES ('00000000-0000-0000-0000-00000000e001', '{role}')"
    )


def test_upgrade_allows_demo_operator_role_without_granting_it(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "0013")
    _execute(fresh_database_url, INSERT_ENGINEER)
    _execute(fresh_database_url, _grant_role("support_engineer"))
    with pytest.raises(IntegrityError, match="ck_engineer_roles_role"):
        _execute(fresh_database_url, _grant_role("demo_operator"))

    _run(fresh_database_url, "upgrade", "head")

    assert _query(fresh_database_url, "SELECT role FROM identity.engineer_roles") == [
        ("support_engineer",)
    ]
    _execute(fresh_database_url, _grant_role("demo_operator"))
    assert _current_revisions(fresh_database_url) == [_head_revision()]


def test_downgrade_revokes_demo_operator_role_and_keeps_other_roles(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "head")
    _execute(fresh_database_url, INSERT_ENGINEER)
    _execute(fresh_database_url, _grant_role("support_engineer"))
    _execute(fresh_database_url, _grant_role("demo_operator"))

    _run(fresh_database_url, "downgrade", "0013")

    assert _query(fresh_database_url, "SELECT role FROM identity.engineer_roles") == [
        ("support_engineer",)
    ]
    with pytest.raises(IntegrityError, match="ck_engineer_roles_role"):
        _execute(fresh_database_url, _grant_role("demo_operator"))


def test_models_match_migrated_schema(migrated_database_url: URL) -> None:
    engine = create_engine(migrated_database_url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(
                connection,
                opts={
                    "include_schemas": True,
                    "include_name": lambda name, type_, parent: (
                        (type_ != "schema" or name in EXPECTED_SCHEMAS | {"demo"})
                        # The official checkpoint saver owns these tables; see revision 0008.
                        and not (
                            type_ == "table"
                            and name in CHECKPOINT_TABLES
                            and parent.get("schema_name") == CHECKPOINT_SCHEMA
                        )
                    ),
                },
            )
            differences = compare_metadata(context, Base.metadata)
    finally:
        engine.dispose()

    assert differences == []


def test_upgrade_creates_empty_demo_worker_interruptions_table(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "0014")
    assert "demo" not in _schemas(fresh_database_url)

    _run(fresh_database_url, "upgrade", "head")

    assert _query(fresh_database_url, "SELECT * FROM demo.worker_interruptions") == []


def test_downgrade_removes_demo_schema_and_upgrades_again(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "downgrade", "0014")

    assert "demo" not in _schemas(fresh_database_url)
    assert _schemas(fresh_database_url) >= EXPECTED_SCHEMAS
    _run(fresh_database_url, "upgrade", "head")
    assert _table_exists(fresh_database_url, "demo.worker_interruptions")


INSERT_COMPLETED_INVESTIGATION_WITH_DIAGNOSIS = (
    "INSERT INTO investigations.investigations "
    "(id, customer_reference, problem_description, status, result) "
    "VALUES ('00000000-0000-0000-0000-000000000001', 'CUST-1001', 'Imports fail.',"
    " 'completed', 'Done.');"
    "INSERT INTO investigations.diagnoses (investigation_id, confidence, content) "
    "VALUES ('00000000-0000-0000-0000-000000000001', 'low', '{}')"
)
DIAGNOSIS_RUN_COLUMNS = (
    "trace_id, span_id, workflow_version, application_version,"
    " configured_inference_provider, configured_inference_model"
)


def test_upgrade_keeps_diagnoses_without_inventing_their_run_metadata(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0015")
    _execute(fresh_database_url, INSERT_COMPLETED_INVESTIGATION_WITH_DIAGNOSIS)

    _run(fresh_database_url, "upgrade", "head")

    assert _query(
        fresh_database_url,
        f"SELECT confidence, {DIAGNOSIS_RUN_COLUMNS} FROM investigations.diagnoses",
    ) == [("low", None, None, None, None, None, None)]
    assert _query(fresh_database_url, "SELECT * FROM investigations.feedback") == []


def test_downgrade_removes_feedback_and_run_metadata_and_keeps_diagnoses(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "head")
    _execute(fresh_database_url, INSERT_COMPLETED_INVESTIGATION_WITH_DIAGNOSIS)

    _run(fresh_database_url, "downgrade", "0015")

    assert not _table_exists(fresh_database_url, "investigations.feedback")
    assert _query(fresh_database_url, "SELECT * FROM investigations.diagnoses") == [
        (uuid.UUID("00000000-0000-0000-0000-000000000001"), "low", {}, ANY)
    ]
    _run(fresh_database_url, "upgrade", "head")
    assert _table_exists(fresh_database_url, "investigations.feedback")


INSERT_FEEDBACK = (
    "INSERT INTO customers.customers (id, reference, name)"
    " VALUES ('00000000-0000-0000-0000-0000000000c1', 'CUST-1001', 'Customer');"
    "INSERT INTO identity.engineers (id, oidc_issuer, oidc_subject)"
    " VALUES ('00000000-0000-0000-0000-0000000000e1', 'https://idp.test', 'e1');"
    "UPDATE investigations.investigations"
    " SET customer_id = '00000000-0000-0000-0000-0000000000c1';"
    "INSERT INTO investigations.feedback"
    " (id, investigation_id, customer_id, engineer_id, rating, data_origin)"
    " VALUES ('00000000-0000-0000-0000-0000000000f1', '00000000-0000-0000-0000-000000000001',"
    " '00000000-0000-0000-0000-0000000000c1', '00000000-0000-0000-0000-0000000000e1',"
    " 'correct', 'unknown')"
)
PUBLICATION_COLUMNS = "publication_status, publication_error, published_rating, published_at"


def test_upgrade_keeps_feedback_as_never_published(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "0016")
    _execute(fresh_database_url, INSERT_COMPLETED_INVESTIGATION_WITH_DIAGNOSIS)
    _execute(fresh_database_url, INSERT_FEEDBACK)

    _run(fresh_database_url, "upgrade", "head")

    assert _query(
        fresh_database_url, f"SELECT rating, {PUBLICATION_COLUMNS} FROM investigations.feedback"
    ) == [("correct", None, None, None, None)]
    with pytest.raises(IntegrityError, match="ck_feedback_publication_status"):
        _execute(
            fresh_database_url, "UPDATE investigations.feedback SET publication_status = 'sent'"
        )


def test_downgrade_removes_publication_status_and_keeps_ratings(fresh_database_url: URL) -> None:
    _run(fresh_database_url, "upgrade", "head")
    _execute(fresh_database_url, INSERT_COMPLETED_INVESTIGATION_WITH_DIAGNOSIS)
    _execute(fresh_database_url, INSERT_FEEDBACK)

    _run(fresh_database_url, "downgrade", "0016")

    assert _query(fresh_database_url, "SELECT rating FROM investigations.feedback") == [
        ("correct",)
    ]
    _run(fresh_database_url, "upgrade", "head")
    assert _query(
        fresh_database_url, f"SELECT {PUBLICATION_COLUMNS} FROM investigations.feedback"
    ) == [(None, None, None, None)]


def test_upgrade_existing_database_adds_empty_authentication_events_table(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0017")

    _run(fresh_database_url, "upgrade", "head")

    assert _query(fresh_database_url, "SELECT * FROM audit.authentication_events") == []


def test_downgrade_removes_authentication_events_and_upgrades_again(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "head")

    _run(fresh_database_url, "downgrade", "0017")

    assert not _table_exists(fresh_database_url, "audit.authentication_events")
    assert _query(fresh_database_url, "SELECT 1 FROM pg_proc WHERE proname = 'reject_change'") == []
    assert "audit" in _schemas(fresh_database_url)
    _run(fresh_database_url, "upgrade", "head")
    assert _table_exists(fresh_database_url, "audit.authentication_events")


def test_customer_access_verification_is_unknown_for_existing_investigations(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0018")
    _execute(fresh_database_url, INSERT_COMPLETED_INVESTIGATION_WITH_DIAGNOSIS)
    verification = "SELECT customer_access_verified_at FROM investigations.investigations"

    _run(fresh_database_url, "upgrade", "head")
    assert _query(fresh_database_url, verification) == [(None,)]

    _run(fresh_database_url, "downgrade", "0018")
    assert _query(fresh_database_url, "SELECT status FROM investigations.investigations") == [
        ("completed",)
    ]
    _run(fresh_database_url, "upgrade", "head")
    assert _query(fresh_database_url, verification) == [(None,)]


def test_validation_outcome_is_unknown_for_existing_investigations(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0019")
    _execute(fresh_database_url, INSERT_COMPLETED_INVESTIGATION_WITH_DIAGNOSIS)
    validation_outcome = "SELECT validation_outcome FROM investigations.investigations"

    _run(fresh_database_url, "upgrade", "head")
    assert _query(fresh_database_url, validation_outcome) == [(None,)]
    # The new check applies to existing rows: a completed investigation can be accepted, never
    # unsuccessful.
    with pytest.raises(IntegrityError, match="ck_investigations_validation_outcome"):
        _execute(
            fresh_database_url,
            "UPDATE investigations.investigations SET validation_outcome = 'unsuccessful'",
        )
    _execute(
        fresh_database_url,
        "UPDATE investigations.investigations SET validation_outcome = 'accepted'",
    )

    _run(fresh_database_url, "downgrade", "0019")
    assert _query(
        fresh_database_url, "SELECT status, result FROM investigations.investigations"
    ) == [("completed", "Done.")]
    assert _query(fresh_database_url, "SELECT count(*) FROM investigations.diagnoses") == [(1,)]
    _run(fresh_database_url, "upgrade", "head")
    assert _query(fresh_database_url, validation_outcome) == [(None,)]


def test_validation_outcome_check_has_its_exact_name(migrated_database_url: URL) -> None:
    constraints = _query(
        migrated_database_url,
        "SELECT conname FROM pg_constraint"
        " WHERE conrelid = 'investigations.investigations'::regclass AND contype = 'c'"
        " ORDER BY conname",
    )

    assert ("ck_investigations_validation_outcome",) in constraints
    assert [name for (name,) in constraints if "validation_outcome" in name] == [
        "ck_investigations_validation_outcome"
    ]


ASSIGN_INVESTIGATION_CUSTOMER = (
    "INSERT INTO customers.customers (id, reference, name)"
    " VALUES ('00000000-0000-0000-0000-00000000c001', 'CUST-1001', 'Acme');"
    "UPDATE investigations.investigations"
    " SET customer_id = '00000000-0000-0000-0000-00000000c001'"
)
ACTIVITY_INSERT = (
    "INSERT INTO investigations.activity_events (id, investigation_id, customer_id, kind)"
    " VALUES (gen_random_uuid(), '00000000-0000-0000-0000-000000000001',"
    " '00000000-0000-0000-0000-00000000c001', '{kind}')"
)


def test_upgrade_adds_an_empty_activity_table_and_downgrade_removes_it(
    fresh_database_url: URL,
) -> None:
    _run(fresh_database_url, "upgrade", "0020")
    _execute(fresh_database_url, INSERT_COMPLETED_INVESTIGATION_WITH_DIAGNOSIS)

    _run(fresh_database_url, "upgrade", "head")
    # Nothing is reconstructed for existing investigations.
    assert _query(fresh_database_url, "SELECT count(*) FROM investigations.activity_events") == [
        (0,)
    ]
    _execute(fresh_database_url, ASSIGN_INVESTIGATION_CUSTOMER)
    _execute(
        fresh_database_url,
        ACTIVITY_INSERT.format(kind="review_started")
        + ";"
        + ACTIVITY_INSERT.format(kind="revision_started"),
    )
    # Events stored in one transaction keep the order they were stored in.
    assert _query(
        fresh_database_url,
        "SELECT kind FROM investigations.activity_events ORDER BY created_at, sequence_number",
    ) == [("review_started",), ("revision_started",)]

    _run(fresh_database_url, "downgrade", "0020")
    assert not _table_exists(fresh_database_url, "investigations.activity_events")
    assert _query(
        fresh_database_url, "SELECT status, result FROM investigations.investigations"
    ) == [("completed", "Done.")]
    _run(fresh_database_url, "upgrade", "head")
    assert _table_exists(fresh_database_url, "investigations.activity_events")


@pytest.mark.parametrize("kind", ["", "Review started", "review-started", "1_review"])
def test_activity_kind_must_be_an_identifier(fresh_database_url: URL, kind: str) -> None:
    _run(fresh_database_url, "upgrade", "0020")
    _execute(fresh_database_url, INSERT_COMPLETED_INVESTIGATION_WITH_DIAGNOSIS)
    _run(fresh_database_url, "upgrade", "head")
    _execute(fresh_database_url, ASSIGN_INVESTIGATION_CUSTOMER)

    with pytest.raises(IntegrityError, match="ck_activity_events_kind"):
        _execute(fresh_database_url, ACTIVITY_INSERT.format(kind=kind))
