"""Queue an investigation for local worker debugging, without signing in through OIDC.

Development only. This script lives outside the application package and is
never part of a deployment. It refuses to run unless every database destination is
on this machine; see ``local_database.py``.

It creates a local debug engineer, assigned to a debug customer with the
``support_engineer`` role, and queues an investigation started by that engineer,
using the same authorization check and job queue as the API. The worker then
authorizes and executes it exactly like any other investigation. The engineer's
OIDC issuer is not an HTTPS URL, so no sign-in can ever authenticate as it.

Usage::

    uv run --env-file .env python scripts/debug_investigation.py [--problem TEXT]
    uv run --env-file .env python scripts/debug_investigation.py --cleanup
"""

import argparse
import logging
import sys
import uuid
from collections.abc import Sequence

from langgraph.checkpoint.postgres import PostgresSaver
from local_database import (
    enforce_local_database,
    require_local_checkpoint_destinations,
    require_local_target,
)
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.models import (
    ApiKey,
    AuthenticationFailure,
    ImportJob,
    Integration,
)
from agentic_technical_intelligence.customers.accounts import find_customer_id
from agentic_technical_intelligence.customers.models import Customer
from agentic_technical_intelligence.database import get_engine, get_session_factory
from agentic_technical_intelligence.identity.authorization import require_customer_access
from agentic_technical_intelligence.identity.models import (
    CustomerAccessAssignment,
    Engineer,
    EngineerRole,
    Role,
)
from agentic_technical_intelligence.incidents.models import IncidentCustomer
from agentic_technical_intelligence.investigations.checkpoints import connect_checkpoint_database
from agentic_technical_intelligence.investigations.job_queue import enqueue_job
from agentic_technical_intelligence.investigations.models import (
    ActivityRecord,
    DiagnosisRecord,
    EvidenceRecord,
    Investigation,
    Job,
)
from agentic_technical_intelligence.logging_config import configure_logging

logger = logging.getLogger("agentic_technical_intelligence.debug_investigation")

# Not an HTTPS URL, so the API's OIDC configuration can never produce this issuer.
DEBUG_ISSUER = "urn:ati:local-debug"
DEBUG_ENGINEER_ID = uuid.UUID("00000000-0000-0000-0000-00000000deb9")
DEBUG_CUSTOMER_REFERENCE = "DEBUG-1001"
DEFAULT_PROBLEM = "Nightly CSV import fails for this customer."


class DebugCleanupRefusedError(Exception):
    """Raised when the debug customer has data that cleanup must not delete."""


def _ensure_debug_access(session: Session) -> uuid.UUID:
    session.execute(
        insert(Customer)
        .values(id=uuid.uuid4(), reference=DEBUG_CUSTOMER_REFERENCE, name="Local Debug Customer")
        .on_conflict_do_nothing(index_elements=[Customer.reference])
    )
    customer_id = find_customer_id(session, DEBUG_CUSTOMER_REFERENCE)
    if customer_id is None:
        raise RuntimeError(f"Customer {DEBUG_CUSTOMER_REFERENCE} could not be created.")
    session.execute(
        insert(Engineer)
        .values(
            id=DEBUG_ENGINEER_ID,
            oidc_issuer=DEBUG_ISSUER,
            oidc_subject="local-debug",
            display_name="Local Debug Engineer",
        )
        .on_conflict_do_nothing()
    )
    session.execute(
        insert(EngineerRole)
        .values(engineer_id=DEBUG_ENGINEER_ID, role=Role.SUPPORT_ENGINEER)
        .on_conflict_do_nothing()
    )
    session.execute(
        insert(CustomerAccessAssignment)
        .values(engineer_id=DEBUG_ENGINEER_ID, customer_id=customer_id)
        .on_conflict_do_nothing()
    )
    return customer_id


def queue_debug_investigation(
    session_factory: sessionmaker[Session], problem_description: str = DEFAULT_PROBLEM
) -> tuple[uuid.UUID, int]:
    """Create a pending investigation for the debug customer and queue its job.

    Args:
        session_factory: Creates the session for the single transaction.
        problem_description: The investigation's problem description.

    Returns:
        The investigation's ID and its job's ID.

    Raises:
        CustomerAccessDeniedError: If the debug engineer may not access the
            debug customer, which the API would also reject.
    """
    with session_factory.begin() as session:
        customer_id = _ensure_debug_access(session)
        require_customer_access(session, DEBUG_ENGINEER_ID, customer_id)
        investigation = Investigation(
            customer_id=customer_id,
            customer_reference=DEBUG_CUSTOMER_REFERENCE,
            created_by_engineer_id=DEBUG_ENGINEER_ID,
            problem_description=problem_description,
        )
        session.add(investigation)
        session.flush()
        job = enqueue_job(session, investigation.id)
        return investigation.id, job.id


def _count_unseeded(
    session: Session,
    model: type[ApiKey] | type[AuthenticationFailure] | type[Integration] | type[ImportJob],
    customer_id: uuid.UUID,
    seeded_ids: set[uuid.UUID],
) -> int:
    """Count a customer's records of ``model`` whose IDs are not seeded IDs."""
    statement = (
        select(func.count())
        .select_from(model)
        .where(model.customer_id == customer_id, model.id.not_in(seeded_ids))
    )
    return session.execute(statement).scalar_one()


def _delete_seeded_api_authentication_data(session: Session, customer_id: uuid.UUID) -> None:
    """Delete the debug customer's API keys and failures written by the seed script.

    Seeded records are recognized by their fixed IDs. Any other record, such as
    one created by hand, is kept, and cleanup is refused because it would
    prevent deleting the customer.

    Raises:
        DebugCleanupRefusedError: If the customer has API keys or
            authentication failures that the seed script did not write.
    """
    # Imported here because the seed script imports this module.
    from seed_api_authentication import seeded_record_ids

    key_ids, failure_ids = seeded_record_ids(customer_id)
    other_keys = _count_unseeded(session, ApiKey, customer_id, key_ids)
    other_failures = _count_unseeded(session, AuthenticationFailure, customer_id, failure_ids)
    if other_keys or other_failures:
        raise DebugCleanupRefusedError(
            f"Refusing to delete customer {DEBUG_CUSTOMER_REFERENCE}: it has {other_keys} API "
            f"key(s) and {other_failures} authentication failure(s) that "
            "seed_api_authentication.py did not create. Nothing was deleted. Delete those "
            "records yourself, then run --cleanup again."
        )
    # Seeded failures go first, since they reference seeded keys.
    session.execute(delete(AuthenticationFailure).where(AuthenticationFailure.id.in_(failure_ids)))
    session.execute(delete(ApiKey).where(ApiKey.id.in_(key_ids)))


def _delete_seeded_import_data(session: Session, customer_id: uuid.UUID) -> None:
    """Delete the debug customer's integrations and imports written by the seed script.

    Seeded records are recognized by their fixed IDs. Any other record, such as
    one created by hand, is kept, and cleanup is refused because it would
    prevent deleting the customer.

    Raises:
        DebugCleanupRefusedError: If the customer has integrations or import
            jobs that the seed script did not write.
    """
    # Imported here because the seed script imports this module.
    from seed_import_diagnostics import seeded_record_ids

    integration_ids, import_ids = seeded_record_ids(customer_id)
    other_integrations = _count_unseeded(session, Integration, customer_id, integration_ids)
    other_imports = _count_unseeded(session, ImportJob, customer_id, import_ids)
    if other_integrations or other_imports:
        raise DebugCleanupRefusedError(
            f"Refusing to delete customer {DEBUG_CUSTOMER_REFERENCE}: it has "
            f"{other_integrations} integration(s) and {other_imports} import job(s) that "
            "seed_import_diagnostics.py did not create. Nothing was deleted. Delete those "
            "records yourself, then run --cleanup again."
        )
    # Seeded imports go first, since they reference seeded integrations.
    session.execute(delete(ImportJob).where(ImportJob.id.in_(import_ids)))
    session.execute(delete(Integration).where(Integration.id.in_(integration_ids)))


def _delete_seeded_incident_links(session: Session, customer_id: uuid.UUID) -> None:
    """Delete the debug customer's links to incidents written by the seed script.

    The seeded incidents themselves are not the customer's and are kept. Links
    to other incidents, such as ones created by hand, are kept, and cleanup is
    refused because they would prevent deleting the customer.

    Raises:
        DebugCleanupRefusedError: If the customer is linked to incidents that
            the seed script did not write.
    """
    # Imported here because the seed script imports this module.
    from seed_service_incidents import seeded_incident_ids

    incident_ids = seeded_incident_ids()
    links = IncidentCustomer.customer_id == customer_id
    other_links = session.execute(
        select(func.count())
        .select_from(IncidentCustomer)
        .where(links, IncidentCustomer.incident_id.not_in(incident_ids))
    ).scalar_one()
    if other_links:
        raise DebugCleanupRefusedError(
            f"Refusing to delete customer {DEBUG_CUSTOMER_REFERENCE}: it is affected by "
            f"{other_links} incident(s) that seed_service_incidents.py did not create. Nothing "
            "was deleted. Delete those incident links yourself, then run --cleanup again."
        )
    session.execute(delete(IncidentCustomer).where(links))


def delete_debug_data(session_factory: sessionmaker[Session]) -> int:
    """Delete the debug engineer, customer, investigations and their data, and checkpoints.

    An investigation's data is its diagnosis, evidence, and jobs. The debug
    customer's API keys and authentication failures written by
    ``seed_api_authentication.py``, and its integrations and import jobs written
    by ``seed_import_diagnostics.py``, are deleted with the customer, as are its
    links to incidents written by ``seed_service_incidents.py``; the incidents
    themselves are kept. Cleanup is refused, deleting nothing, if the customer
    has other such records, such as ones created by hand.

    Stop the worker first, so it is not executing a debug investigation.

    Args:
        session_factory: Creates the session; its engine's database also
            stores the checkpoints.

    Returns:
        The number of investigations deleted.

    Raises:
        DebugCleanupRefusedError: If the debug customer has API keys,
            authentication failures, integrations, import jobs, or incident
            links that the seed scripts did not write.
        LocalDatabaseRefusedError: If the checkpoint connection could reach
            or reaches another machine; nothing is deleted.
    """
    engine = session_factory.kw["bind"]
    require_local_checkpoint_destinations(engine)
    with connect_checkpoint_database(engine) as connection:
        # Not pooled by the engine, so not checked by enforce_local_database's hook.
        require_local_target(connection.info)
        investigation_ids = _delete_debug_records(session_factory)
        saver = PostgresSaver(connection)
        for investigation_id in investigation_ids:
            saver.delete_thread(str(investigation_id))
    return len(investigation_ids)


def _delete_debug_records(session_factory: sessionmaker[Session]) -> Sequence[uuid.UUID]:
    with session_factory.begin() as session:
        customer_id = find_customer_id(session, DEBUG_CUSTOMER_REFERENCE)
        if customer_id is not None:
            _delete_seeded_api_authentication_data(session, customer_id)
            _delete_seeded_import_data(session, customer_id)
            _delete_seeded_incident_links(session, customer_id)
        investigation_ids = session.scalars(
            select(Investigation.id).where(
                Investigation.created_by_engineer_id == DEBUG_ENGINEER_ID
            )
        ).all()
        session.execute(
            delete(DiagnosisRecord).where(DiagnosisRecord.investigation_id.in_(investigation_ids))
        )
        session.execute(
            delete(EvidenceRecord).where(EvidenceRecord.investigation_id.in_(investigation_ids))
        )
        session.execute(
            delete(ActivityRecord).where(ActivityRecord.investigation_id.in_(investigation_ids))
        )
        session.execute(delete(Job).where(Job.investigation_id.in_(investigation_ids)))
        session.execute(delete(Investigation).where(Investigation.id.in_(investigation_ids)))
        # Roles, assignments, and sessions are deleted with the engineer.
        session.execute(delete(Engineer).where(Engineer.id == DEBUG_ENGINEER_ID))
        session.execute(delete(Customer).where(Customer.reference == DEBUG_CUSTOMER_REFERENCE))
    return investigation_ids


def main() -> int:
    """Queue a debug investigation, or delete all debug data with ``--cleanup``.

    Returns:
        The exit code: ``1`` if cleanup was refused, otherwise ``0``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--problem", default=DEFAULT_PROBLEM, help="The problem description.")
    parser.add_argument("--cleanup", action="store_true", help="Delete all debug data instead.")
    args = parser.parse_args()

    configure_logging()
    enforce_local_database(get_engine())
    session_factory = get_session_factory()
    if args.cleanup:
        try:
            count = delete_debug_data(session_factory)
        except DebugCleanupRefusedError as exc:
            logger.error("Debug cleanup refused: %s", exc)
            return 1
        logger.info("Debug data deleted: investigations=%d", count)
        return 0
    investigation_id, job_id = queue_debug_investigation(session_factory, args.problem)
    logger.info(
        "Debug investigation queued: investigation_id=%s job_id=%s customer_reference=%s",
        investigation_id,
        job_id,
        DEBUG_CUSTOMER_REFERENCE,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
