"""End-to-end tests of MCP tool execution by investigation workflows against PostgreSQL.

The worker executes investigations with ``process_next_job`` and calls the MCP
server, running as a separate process, with deterministically selected tools.
"""

import json
import logging
import socket
import time
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from debug_investigation import DEBUG_CUSTOMER_REFERENCE
from langgraph.runtime import Runtime
from model_fakes import (
    FINISH,
    GROUNDED_RESULT,
    INSUFFICIENT_RESULT,
    NEGATIVE_LOOKUP_FACT,
    ScriptedModel,
    negative_lookup_diagnosis,
)
from seed_api_authentication import seed_api_authentication_data
from seed_import_diagnostics import (
    seed_import_diagnostics_data,
    seeded_import_id,
    seeded_integration_id,
)
from seed_service_incidents import seed_service_incident_data
from sqlalchemy import URL, Engine, func, text, update
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management.models import ImportJob
from agentic_technical_intelligence.investigations import processing, tool_execution, workflow
from agentic_technical_intelligence.investigations.checkpoints import (
    LeaseFencedCheckpointSaver,
    connect_checkpoint_database,
)
from agentic_technical_intelligence.investigations.job_queue import (
    claim_next_job,
    holds_active_lease,
    renew_lease,
)
from agentic_technical_intelligence.investigations.models import (
    Investigation,
    InvestigationStatus,
    Job,
    JobStatus,
)
from agentic_technical_intelligence.investigations.processing import process_next_job
from agentic_technical_intelligence.investigations.tool_execution import (
    CustomerArguments,
    McpToolTransport,
)
from agentic_technical_intelligence.investigations.workflow import (
    InvestigationState,
    WorkflowContext,
)

from .access_helpers import INITIATING_ENGINEER_ID, add_customer, revoke_customer_access
from .job_helpers import enqueue_investigations, get_job, reclaim
from .mcp_helpers import RunningServer, free_port, running_mcp_server

pytestmark = pytest.mark.integration

APP_LOGGER = "agentic_technical_intelligence"


@pytest.fixture
def mcp_transport() -> None:
    """Use the real MCP transport instead of the integration tests' fake."""


@pytest.fixture
def mcp_server(
    migrated_database_url: URL, monkeypatch: pytest.MonkeyPatch
) -> Iterator[RunningServer]:
    with running_mcp_server(migrated_database_url) as server:
        monkeypatch.setenv("MCP_SERVER_URL", server.url)
        yield server


@pytest.fixture
def lease_tokens(monkeypatch: pytest.MonkeyPatch) -> list[uuid.UUID]:
    """Record the lease tokens the workflow's MCP transports are created with."""
    tokens: list[uuid.UUID] = []

    class RecordingTransport(McpToolTransport):
        def __init__(self, url: str, lease_token: uuid.UUID, **options: Any) -> None:
            tokens.append(lease_token)
            super().__init__(url, lease_token, **options)

    monkeypatch.setattr(workflow, "McpToolTransport", RecordingTransport)
    return tokens


def _investigation(
    session_factory: sessionmaker[Session], investigation_id: uuid.UUID
) -> Investigation:
    with session_factory() as session:
        investigation = session.get(Investigation, investigation_id)
        assert investigation is not None
        return investigation


def _state(engine: Engine, investigation_id: uuid.UUID) -> dict[str, Any]:
    """Return the investigation's latest workflow state; reading needs no lease."""
    with connect_checkpoint_database(engine) as connection:
        saver = LeaseFencedCheckpointSaver(
            connection, investigation_id=investigation_id, job_id=0, lease_token=uuid.uuid4()
        )
        config = {"configurable": {"thread_id": str(investigation_id), "checkpoint_ns": ""}}
        return workflow.build_workflow(saver).get_state(config).values  # pyrefly: ignore


def _checkpoints_contain(engine: Engine, value: str) -> bool:
    with engine.connect() as connection:
        return connection.execute(
            text(
                "SELECT EXISTS (SELECT FROM investigations.checkpoints"
                "  WHERE checkpoint::text LIKE :pattern OR metadata::text LIKE :pattern)"
                " OR EXISTS (SELECT FROM investigations.checkpoint_blobs"
                "  WHERE position(convert_to(:value, 'UTF8') IN blob) > 0)"
                " OR EXISTS (SELECT FROM investigations.checkpoint_writes"
                "  WHERE position(convert_to(:value, 'UTF8') IN blob) > 0)"
            ),
            {"pattern": f"%{value}%", "value": value},
        ).scalar_one()


def _enqueue(session_factory: sessionmaker[Session]) -> tuple[int, uuid.UUID]:
    [job_id] = enqueue_investigations(session_factory, 1)
    return job_id, get_job(session_factory, job_id).investigation_id


def _model(monkeypatch: pytest.MonkeyPatch, *responses: str) -> None:
    """Make the workflow's model answer with ``responses``, in order."""
    model = ScriptedModel(*responses)
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: model)


def _tool_call(tool: str) -> str:
    return json.dumps({"action": "call_tool", "tool": tool, "arguments": {}})


def test_investigation_calls_mcp_tool_and_persists_its_result_as_evidence(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    lease_tokens: list[uuid.UUID],
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_id, investigation_id = _enqueue(session_factory)

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    investigation = _investigation(session_factory, investigation_id)
    assert investigation.status == InvestigationStatus.COMPLETED
    assert investigation.result == GROUNDED_RESULT
    [evidence] = _state(engine, investigation_id)["evidence"]
    assert evidence["source"] == "mcp:get_customer"
    assert evidence["outcome"] == "observed"
    assert evidence["observed_at"]
    # The verified customer's account, retrieved under the initiating engineer's access.
    assert evidence["data"]["customer_id"] == str(investigation.customer_id)
    assert evidence["data"]["reference"] == "CUST-1001"
    assert evidence["data"]["name"] == "Customer CUST-1001"
    trace = f"investigation_id={investigation_id} job_id={job_id} tool='get_customer'"
    assert f"Tool call started: {trace}" in caplog.text
    assert f"Tool call completed: {trace}" in caplog.text
    # The credential stays out of logs, workflow state, and the server's logs.
    [lease_token] = lease_tokens
    assert str(lease_token) not in caplog.text
    assert not _checkpoints_contain(engine, str(lease_token))
    assert str(lease_token) not in mcp_server.stop()
    assert "Customer CUST-1001" not in caplog.text


def test_investigation_selects_api_authentication_diagnostics_and_persists_them_as_evidence(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
    lease_tokens: list[uuid.UUID],
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_id, investigation_id = _enqueue(session_factory)
    assert seed_api_authentication_data(session_factory) == ["CUST-1001"]
    model = ScriptedModel(_tool_call("get_api_authentication_diagnostics"), FINISH)
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: model)

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    # The model chose the tool from the catalog, without naming the customer.
    assert "- get_api_authentication_diagnostics: " in model.requests[0][0].content
    investigation = _investigation(session_factory, investigation_id)
    assert investigation.status == InvestigationStatus.COMPLETED
    assert investigation.result == GROUNDED_RESULT
    [evidence] = _state(engine, investigation_id)["evidence"]
    assert evidence["source"] == "mcp:get_api_authentication_diagnostics"
    assert evidence["outcome"] == "observed"
    data = evidence["data"]
    # Diagnostics of the verified customer, retrieved under the initiating engineer's access.
    assert data["customer_id"] == str(investigation.customer_id)
    assert {key["name"]: key["status"] for key in data["api_keys"]}["Nightly ETL"] == "revoked"
    assert data["failure_summary"][0]["reason"] == "revoked_key"
    trace = (
        f"investigation_id={investigation_id} job_id={job_id} "
        "tool='get_api_authentication_diagnostics'"
    )
    assert f"Tool call completed: {trace}" in caplog.text
    [lease_token] = lease_tokens
    assert str(lease_token) not in caplog.text
    assert not _checkpoints_contain(engine, str(lease_token))
    assert str(lease_token) not in mcp_server.stop()


def test_investigation_filters_import_diagnostics_and_persists_them_as_evidence(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, investigation_id = _enqueue(session_factory)
    assert seed_import_diagnostics_data(session_factory) == ["CUST-1001"]
    investigation = _investigation(session_factory, investigation_id)
    assert investigation.customer_id is not None
    sftp_id = str(seeded_integration_id(investigation.customer_id, "sftp-orders"))
    call = json.dumps(
        {
            "action": "call_tool",
            "tool": "get_import_diagnostics",
            "arguments": {"integration_id": sftp_id},
        }
    )
    model = ScriptedModel(call, FINISH)
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: model)

    assert process_next_job(session_factory) is True

    assert "- get_import_diagnostics: " in model.requests[0][0].content
    assert _investigation(session_factory, investigation_id).status == (
        InvestigationStatus.COMPLETED
    )
    [evidence] = _state(engine, investigation_id)["evidence"]
    assert evidence["source"] == "mcp:get_import_diagnostics"
    assert evidence["outcome"] == "observed"
    data = evidence["data"]
    assert data["customer_id"] == str(investigation.customer_id)
    assert data["integration_id"] == sftp_id
    assert [i["name"] for i in data["integrations"]] == ["Nightly orders SFTP"]
    assert {job["failure_reason"] for job in data["import_jobs"]} == {"schema_mismatch"}


def test_investigation_filters_service_incidents_and_persists_them_as_evidence(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, investigation_id = _enqueue(session_factory)
    assert seed_service_incident_data(session_factory) == ["CUST-1001"]
    investigation = _investigation(session_factory, investigation_id)
    call = json.dumps(
        {
            "action": "call_tool",
            "tool": "get_service_incidents",
            "arguments": {"service": "dashboards"},
        }
    )
    model = ScriptedModel(call, FINISH)
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: model)

    assert process_next_job(session_factory) is True

    assert "- get_service_incidents: " in model.requests[0][0].content
    assert _investigation(session_factory, investigation_id).status == (
        InvestigationStatus.COMPLETED
    )
    [evidence] = _state(engine, investigation_id)["evidence"]
    assert evidence["source"] == "mcp:get_service_incidents"
    assert evidence["outcome"] == "observed"
    data = evidence["data"]
    assert data["customer_id"] == str(investigation.customer_id)
    assert data["service"] == "dashboards"
    [incident] = data["incidents"]
    assert (incident["reference"], incident["status"]) == ("INC-9001", "identified")


def _call_import_diagnostics(**arguments: str) -> str:
    return json.dumps(
        {"action": "call_tool", "tool": "get_import_diagnostics", "arguments": arguments}
    )


def test_missing_and_other_customers_imports_are_the_same_negative_finding(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, investigation_id = _enqueue(session_factory)
    other_customer_id = add_customer(session_factory, DEBUG_CUSTOMER_REFERENCE)
    assert seed_import_diagnostics_data(session_factory) == ["CUST-1001", DEBUG_CUSTOMER_REFERENCE]
    other_import_id = str(seeded_import_id(other_customer_id, "orders-0"))
    model = ScriptedModel(
        _call_import_diagnostics(import_job_id=str(uuid.uuid4())),
        _call_import_diagnostics(import_job_id=other_import_id),
        FINISH,
        diagnose=negative_lookup_diagnosis,
    )
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: model)

    assert process_next_job(session_factory) is True

    state = _state(engine, investigation_id)
    missing, other = state["evidence"]
    # Nothing tells the agent that the other customer's import exists.
    for evidence in (missing, other):
        assert evidence["outcome"] == "observed"
        assert evidence["data"] == {"code": "not_found"}
    assert missing["summary"] == other["summary"]
    assert "no matching record was found within this customer's" in missing["summary"]
    # The agent saw exactly that summary in its next decision.
    assert any(missing["summary"] in message.content for message in model.requests[1])
    assert other_import_id not in str(state)
    # Regression: citing the negative finding does not fail the diagnosis.
    investigation = _investigation(session_factory, investigation_id)
    assert investigation.status == InvestigationStatus.COMPLETED
    assert len(model.diagnosis_requests) == 1
    [fact] = state["diagnosis"]["verified_facts"]
    assert fact["statement"] == NEGATIVE_LOOKUP_FACT
    assert set(fact["evidence_ids"]) == {missing["id"], other["id"]}


def test_secrets_in_error_summaries_never_reach_the_model_or_stored_evidence(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, investigation_id = _enqueue(session_factory)
    investigation = _investigation(session_factory, investigation_id)
    secret = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJldGwifQ.c2VjcmV0c2lnbmF0dXJl"
    with session_factory.begin() as session:
        session.add(
            ImportJob(
                customer_id=investigation.customer_id,
                source="Account",
                status="failed",
                failure_reason="source_authentication_failed",
                error_summary=f"CRM returned 401 for Authorization: Bearer {secret}; reconnect.",
                finished_at=func.now(),
            )
        )
    model = ScriptedModel(_call_import_diagnostics(), FINISH)
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: model)

    with caplog.at_level(logging.DEBUG, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    [evidence] = _state(engine, investigation_id)["evidence"]
    [failed] = evidence["data"]["import_jobs"]
    assert failed["error_summary"] == "CRM returned 401 for Authorization: [redacted]; reconnect."
    with engine.connect() as connection:
        stored = connection.execute(text("SELECT data::text FROM investigations.evidence")).all()
    contexts = [message.content for request in model.requests for message in request]
    contexts += [message.content for request in model.diagnosis_requests for message in request]
    for place in (str(stored), str(contexts), caplog.text, mcp_server.stop()):
        assert secret not in place
    assert not _checkpoints_contain(engine, secret)


def test_revoking_access_rejects_the_next_tool_call_and_fails_the_investigation(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_id, investigation_id = _enqueue(session_factory)
    customer_id = _investigation(session_factory, investigation_id).customer_id
    assert customer_id is not None
    decide = workflow.decide

    def revoke_then_decide(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        # Access is revoked after the worker's authorization check, before any tool call.
        revoke_customer_access(session_factory, INITIATING_ENGINEER_ID, customer_id)
        return decide(state, runtime)

    monkeypatch.setattr(workflow, "decide", revoke_then_decide)

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    investigation = _investigation(session_factory, investigation_id)
    assert (investigation.status, investigation.result) == (InvestigationStatus.FAILED, None)
    job = get_job(session_factory, job_id)
    assert (job.status, job.lease_token) == (JobStatus.FAILED, None)
    # The worker had verified the engineer's access; no customer data was retrieved.
    assert investigation.customer_access_verified_at is not None
    state = _state(engine, investigation_id)
    assert state["status"] == "tool_selected"
    assert state["evidence"] == []
    assert f"Tool call rejected: investigation_id={investigation_id} job_id={job_id}" in (
        caplog.text
    )
    assert f"A tool call was rejected: investigation_id={investigation_id}" in caplog.text
    assert f"Investigation failed: investigation_id={investigation_id}" in caplog.text
    assert "Customer access denied" in mcp_server.stop()


def test_stale_worker_credential_is_rejected_after_the_job_is_reclaimed(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_id, investigation_id = _enqueue(session_factory)
    reclaimed: list[Job] = []
    collect_evidence = workflow.collect_evidence

    def collect_evidence_after_losing_lease(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        # The worker stalls; its lease expires and another worker reclaims the job.
        with session_factory.begin() as session:
            session.execute(
                update(Job)
                .where(Job.id == job_id)
                .values(lease_expires_at=text("now() - interval '1 second'"))
            )
        reclaimed.append(reclaim(session_factory))
        return collect_evidence(state, runtime)

    monkeypatch.setattr(workflow, "collect_evidence", collect_evidence_after_losing_lease)

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    [owner] = reclaimed
    assert "reason=credential not accepted" in caplog.text
    assert "MCP server rejected the credential of a lost lease" in caplog.text
    assert "Job execution stopped; another worker owns the job" in caplog.text
    assert "retrying" not in caplog.text
    assert "Investigation failed" not in caplog.text
    # The job is left to its current owner; the stale worker recorded nothing.
    job = get_job(session_factory, job_id)
    assert (job.status, job.lease_token) == (JobStatus.RUNNING, owner.lease_token)
    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.RUNNING
    assert _state(engine, investigation_id)["status"] == "tool_selected"


def test_credential_rejected_while_lease_is_held_fails_the_investigation(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A misconfigured MCP server rejects a valid lease; retrying would never succeed."""
    job_id, investigation_id = _enqueue(session_factory)
    executions: list[uuid.UUID] = []

    class MisconfiguredTransport(McpToolTransport):
        def __init__(self, url: str, lease_token: uuid.UUID, **options: Any) -> None:
            # Stands in for a server that cannot recognize the worker's credential,
            # for example because it uses another database.
            executions.append(lease_token)
            super().__init__(url, uuid.uuid4())

    monkeypatch.setattr(workflow, "McpToolTransport", MisconfiguredTransport)

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    investigation = _investigation(session_factory, investigation_id)
    assert (investigation.status, investigation.result) == (InvestigationStatus.FAILED, None)
    job = get_job(session_factory, job_id)
    assert (job.status, job.lease_token) == (JobStatus.FAILED, None)
    assert _state(engine, investigation_id)["status"] == "tool_selected"
    # Retried a bounded number of times, then failed instead of retrying indefinitely.
    assert len(executions) == processing.CREDENTIAL_REJECTION_ATTEMPTS
    assert caplog.text.count("rejected the credential of an active lease; retrying") == (
        processing.CREDENTIAL_REJECTION_ATTEMPTS - 1
    )
    assert (
        "MCP server repeatedly rejected the credential of a job this worker owns; check the"
        f" MCP server configuration: investigation_id={investigation_id} job_id={job_id}"
    ) in caplog.text
    assert f"Investigation failed: investigation_id={investigation_id}" in caplog.text


def test_credential_rejected_before_heartbeat_renewal_is_retried_and_completes(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The server rejects an expired lease, and the heartbeat renews it before the check."""
    job_id, investigation_id = _enqueue(session_factory)
    collect_evidence = workflow.collect_evidence
    expired: list[bool] = []

    def collect_evidence_with_lease_expired_once(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        if not expired:
            # The heartbeat is late: the lease expires, and no worker reclaims the job.
            expired.append(True)
            with session_factory.begin() as session:
                session.execute(
                    update(Job)
                    .where(Job.id == job_id)
                    .values(lease_expires_at=text("now() - interval '1 second'"))
                )
        return collect_evidence(state, runtime)

    def renew_then_check(session: Session, job: int, lease_token: uuid.UUID) -> bool:
        # The late heartbeat renews the lease after the rejection, before the check.
        with session_factory.begin() as renewal:
            assert renew_lease(renewal, job, lease_token) is True
        return holds_active_lease(session, job, lease_token)

    monkeypatch.setattr(workflow, "collect_evidence", collect_evidence_with_lease_expired_once)
    monkeypatch.setattr(processing, "holds_active_lease", renew_then_check)

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    assert "reason=credential not accepted" in caplog.text
    assert "rejected the credential of an active lease; retrying" in caplog.text
    investigation = _investigation(session_factory, investigation_id)
    assert investigation.status == InvestigationStatus.COMPLETED
    assert get_job(session_factory, job_id).status == JobStatus.COMPLETED
    [evidence] = _state(engine, investigation_id)["evidence"]
    assert (evidence["outcome"], evidence["data"]["reference"]) == ("observed", "CUST-1001")


def test_credential_rejected_after_lease_expired_leaves_job_to_recovery(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_id, investigation_id = _enqueue(session_factory)
    collect_evidence = workflow.collect_evidence

    def collect_evidence_after_lease_expired(
        state: InvestigationState, runtime: Runtime[WorkflowContext]
    ) -> dict[str, object]:
        # The lease expires, but no other worker has reclaimed the job yet.
        with session_factory.begin() as session:
            session.execute(
                update(Job)
                .where(Job.id == job_id)
                .values(lease_expires_at=text("now() - interval '1 second'"))
            )
        return collect_evidence(state, runtime)

    monkeypatch.setattr(workflow, "collect_evidence", collect_evidence_after_lease_expired)

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    assert "MCP server rejected the credential of a lost lease" in caplog.text
    # Not failed: the job is recovered once a worker reclaims it.
    assert get_job(session_factory, job_id).status == JobStatus.RUNNING
    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.RUNNING
    with session_factory.begin() as session:
        assert claim_next_job(session) is not None


def test_unpermitted_tool_call_is_rejected_before_reaching_the_server(
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_id, investigation_id = _enqueue(session_factory)
    _model(monkeypatch, _tool_call("delete_customer"))

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.FAILED
    assert get_job(session_factory, job_id).status == JobStatus.FAILED
    assert "reason=invalid_input: the requested tool is not available" in caplog.text
    assert "stop_reason=rejected_decisions" in caplog.text
    assert "Tool call started" not in caplog.text
    assert "delete_customer" not in mcp_server.stop()


def test_unreachable_mcp_server_is_recorded_as_a_limitation(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("MCP_SERVER_URL", f"http://127.0.0.1:{free_port()}/mcp")
    job_id, investigation_id = _enqueue(session_factory)

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        assert process_next_job(session_factory) is True

    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.COMPLETED
    [evidence] = _state(engine, investigation_id)["evidence"]
    assert evidence["outcome"] == "unavailable"
    assert "data" not in evidence
    assert "not a negative finding" in evidence["summary"]
    assert (
        f"Tool call failed: investigation_id={investigation_id} job_id={job_id} "
        "tool='get_customer' code=temporarily_unavailable reason=connection failed"
    ) in caplog.text


def test_deadline_during_an_active_mcp_call_stops_the_investigation(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("INVESTIGATION_MAX_DURATION_SECONDS", "1.5")
    job_id, investigation_id = _enqueue(session_factory)
    with socket.socket() as listener:
        # An MCP server that accepts connections but never answers.
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        monkeypatch.setenv("MCP_SERVER_URL", f"http://127.0.0.1:{listener.getsockname()[1]}/mcp")
        started = time.monotonic()

        with caplog.at_level(logging.INFO, logger=APP_LOGGER):
            assert process_next_job(session_factory) is True

    # Well before the tool call's own 30-second timeout.
    assert time.monotonic() - started < 10
    investigation = _investigation(session_factory, investigation_id)
    assert investigation.status == InvestigationStatus.COMPLETED
    assert investigation.result == INSUFFICIENT_RESULT
    state = _state(engine, investigation_id)
    assert state["stop_reason"] == "time_limit"
    assert state["evidence"] == []
    assert get_job(session_factory, job_id).status == JobStatus.COMPLETED
    assert "stop_reason=time_limit" in caplog.text


def test_tool_not_offered_by_the_server_is_recorded_as_a_limitation(
    engine: Engine,
    session_factory: sessionmaker[Session],
    mcp_server: RunningServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, investigation_id = _enqueue(session_factory)
    monkeypatch.setitem(tool_execution.PERMITTED_TOOLS, "get_api_key_status", CustomerArguments)
    _model(monkeypatch, _tool_call("get_api_key_status"), FINISH)

    assert process_next_job(session_factory) is True

    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.COMPLETED
    [evidence] = _state(engine, investigation_id)["evidence"]
    assert evidence["outcome"] == "unavailable"
    assert "not offered by the MCP server" in evidence["summary"]


@pytest.mark.parametrize(
    "path",
    ["/mcp", "/mcp/"],
    ids=["direct", "same-origin-redirect"],
)
def test_worker_reaches_mcp_server_by_trusted_service_name(
    engine: Engine,
    session_factory: sessionmaker[Session],
    migrated_database_url: URL,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    """As over Docker Compose: plain HTTP to an allowlisted name on the private network.

    The server redirects ``/mcp/`` to the absolute URL ``http://mcp-server:<port>/mcp``.
    """
    resolved: list[str] = []

    async def resolve(host: str, port: int) -> list[str]:
        # The service name resolves to the server's address on the internal network.
        resolved.append(host)
        return ["127.0.0.1"]

    monkeypatch.setattr(tool_execution, "_resolve", resolve)
    with running_mcp_server(migrated_database_url, allowed_hosts="mcp-server:*") as server:
        port = server.url.rsplit(":", 1)[1].split("/")[0]
        monkeypatch.setenv("MCP_SERVER_ALLOWED_HOSTS", "mcp-server:*")
        monkeypatch.setenv("MCP_SERVER_URL", f"http://mcp-server:{port}{path}")
        _, investigation_id = _enqueue(session_factory)

        assert process_next_job(session_factory) is True

    assert set(resolved) == {"mcp-server"}
    assert _investigation(session_factory, investigation_id).status == InvestigationStatus.COMPLETED
    [evidence] = _state(engine, investigation_id)["evidence"]
    assert (evidence["outcome"], evidence["data"]["reference"]) == ("observed", "CUST-1001")


def test_trusted_service_name_resolving_outside_private_network_is_refused(
    engine: Engine,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def resolve(host: str, port: int) -> list[str]:
        return ["8.8.8.8"]

    monkeypatch.setattr(tool_execution, "_resolve", resolve)
    monkeypatch.setenv("MCP_SERVER_ALLOWED_HOSTS", "mcp-server:8001")
    monkeypatch.setenv("MCP_SERVER_URL", "http://mcp-server:8001/mcp")
    _, investigation_id = _enqueue(session_factory)

    assert process_next_job(session_factory) is True

    [evidence] = _state(engine, investigation_id)["evidence"]
    assert evidence["outcome"] == "unavailable"
    assert "untrusted destination" in evidence["summary"]
