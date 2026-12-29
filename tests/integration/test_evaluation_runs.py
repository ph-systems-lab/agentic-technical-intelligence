"""PostgreSQL tests of queueing evaluation cases and collecting what their investigations recorded.

The workflow runs with the deterministic model and MCP transport of the
integration fixtures: it calls ``get_customer`` once, finishes, and is diagnosed.
"""

import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import evaluation_runs
import httpx
import local_database
import pytest
from evaluation_datasets import load_ground_truth
from evaluation_runs import (
    EVALUATION_ENGINEER_ID,
    CaseQueue,
    EvaluationRefusedError,
    RunSettings,
    collect_run_record,
    ensure_evaluation_engineer,
    evaluation_lock,
    peak_running_investigations,
    queue_case,
    require_no_unfinished_cases,
    run_experiment,
    wait_for_case,
)
from evaluation_scores import experiment_anchor
from local_database import LocalDatabaseRefusedError, enforce_local_database
from model_fakes import ACCEPT, HangingModel, InvestigatingModel, ScriptedValidator
from sqlalchemy import Engine, func, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.identity.authorization import CustomerAccessDeniedError
from agentic_technical_intelligence.identity.models import (
    CustomerAccessAssignment,
    Engineer,
    EngineerRole,
)
from agentic_technical_intelligence.inference.config import (
    GenerationParameters,
    InferenceSettings,
    ValidatorSettings,
)
from agentic_technical_intelligence.inference.provider import ChatMessage, InferenceResult
from agentic_technical_intelligence.investigations import workflow
from agentic_technical_intelligence.investigations.diagnosis import DiagnosisRejectedError
from agentic_technical_intelligence.investigations.job_queue import claim_next_job
from agentic_technical_intelligence.investigations.limits import InvestigationLimits
from agentic_technical_intelligence.investigations.models import Investigation, Job
from agentic_technical_intelligence.investigations.processing import process_next_job
from agentic_technical_intelligence.investigations.semantic_validation import (
    ValidationVerdict,
    Verdict,
)
from agentic_technical_intelligence.investigations.validator import FailureKind, ValidationFailure

from .access_helpers import add_customer

pytestmark = pytest.mark.integration


class FakeClock:
    """Advances by the time each sleep would have waited."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _queue(session_factory: sessionmaker[Session], reference: str = "CUST-1001") -> uuid.UUID:
    add_customer(session_factory, reference)
    ensure_evaluation_engineer(session_factory, [reference])
    return queue_case(session_factory, reference, "Nightly CSV import fails.")


def test_the_evaluation_engineer_cannot_sign_in_and_is_created_once(
    session_factory: sessionmaker[Session],
) -> None:
    add_customer(session_factory)
    ensure_evaluation_engineer(session_factory, ["CUST-1001"])
    ensure_evaluation_engineer(session_factory, ["CUST-1001"])

    with session_factory() as session:
        engineer = session.get(Engineer, EVALUATION_ENGINEER_ID)
    assert engineer is not None
    assert not engineer.oidc_issuer.startswith("https://")


def test_a_case_needs_the_engineers_access_to_its_customer(
    session_factory: sessionmaker[Session],
) -> None:
    add_customer(session_factory, "CUST-1001")
    add_customer(session_factory, "CUST-1002")
    ensure_evaluation_engineer(session_factory, ["CUST-1001"])

    with pytest.raises(CustomerAccessDeniedError):
        queue_case(session_factory, "CUST-1002", "Exports fail.")


def test_an_unknown_customer_is_refused(session_factory: sessionmaker[Session]) -> None:
    with pytest.raises(RuntimeError, match="CUST-9999"):
        ensure_evaluation_engineer(session_factory, ["CUST-9999"])


def test_a_finished_case_records_its_investigation_workflow_and_evidence(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id = _queue(session_factory)
    assert process_next_job(session_factory) is True

    assert wait_for_case(session_factory, investigation_id, RunSettings()) == "finished"
    record = collect_run_record(session_factory, investigation_id)

    assert record["investigation"]["status"] == "completed"
    assert record["job"]["status"] == "completed"
    assert record["job"]["attempts"] == 1
    assert record["diagnosis"]["confidence"] == "moderate"
    workflow = record["workflow"]
    assert workflow["stop_reason"] == "model_finished"
    assert workflow["steps"] == 2
    assert workflow["tool_calls"] == 1
    assert workflow["rejected_decisions"] == 0
    (call,) = workflow["tool_call_history"]
    assert call["name"] == "get_customer"
    assert call["arguments"] == {"customer_id": record["customer_id"]}
    assert call["outcome"] == "observed"
    evidence = {item["id"]: item for item in record["evidence"]}
    assert evidence[call["evidence_id"]]["source"] == "mcp:get_customer"
    assert {item["customer_id"] for item in record["evidence"]} == {record["customer_id"]}
    assert [item["source"] for item in record["evidence"]] == ["mcp:get_customer"]
    assert record["investigation"]["validation_outcome"] == "accepted"
    assert workflow["validation"] == {
        "outcome": "accepted",
        "rejected": False,
        "semantic_revisions": 0,
        "validations": [{"verdict": "accept", "evidence_ids": []}],
    }


# Untrusted model output, which the run record must not hold.
FEEDBACK = "The cited evidence does not show the claimed failure."
REVISE = ValidationVerdict(Verdict.REVISE_ASSESSMENT, FEEDBACK, [])
TIMEOUT = ValidationFailure(FailureKind.TIMEOUT, "the request timed out")


@pytest.mark.parametrize(
    ("outcomes", "status", "stop_reason", "validation"),
    [
        pytest.param(
            [REVISE, ACCEPT],
            "completed",
            "model_finished",
            {
                "outcome": "accepted",
                "rejected": True,
                "semantic_revisions": 1,
                "validations": [
                    {"verdict": "revise_assessment", "evidence_ids": []},
                    {"verdict": "accept", "evidence_ids": []},
                ],
            },
            id="revised-then-accepted",
        ),
        pytest.param(
            [REVISE, REVISE],
            "failed",
            "validation_unsuccessful",
            {
                "outcome": "unsuccessful",
                "rejected": True,
                "semantic_revisions": 1,
                "validations": [
                    {"verdict": "revise_assessment", "evidence_ids": []},
                    {"verdict": "revise_assessment", "evidence_ids": []},
                ],
            },
            id="unsuccessful",
        ),
        pytest.param(
            [TIMEOUT],
            "completed",
            "model_finished",
            {
                "outcome": "unavailable",
                "rejected": False,
                "semantic_revisions": 0,
                "validations": [{"failure": "timeout", "reason": "the request timed out"}],
            },
            id="validator-unavailable",
        ),
        pytest.param(
            [DiagnosisRejectedError("the evidence does not match")],
            "failed",
            "diagnosis_failed",
            {
                "outcome": None,
                "rejected": False,
                "semantic_revisions": 0,
                "validations": [{"failure": "candidate_rejected", "reason": None}],
            },
            id="candidate-rejected",
        ),
    ],
)
def test_every_semantic_validation_is_recorded_without_its_feedback(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[Any],
    status: str,
    stop_reason: str,
    validation: dict[str, Any],
) -> None:
    scripted = ScriptedValidator(*outcomes)
    monkeypatch.setattr(workflow, "_default_validator", lambda: scripted)
    investigation_id = _queue(session_factory)
    assert process_next_job(session_factory) is True

    record = collect_run_record(session_factory, investigation_id)

    assert record["investigation"]["status"] == status
    assert record["investigation"]["validation_outcome"] == validation["outcome"]
    assert record["workflow"]["stop_reason"] == stop_reason
    assert record["workflow"]["validation"] == validation
    assert FEEDBACK not in json.dumps(record)


def test_an_unexecuted_case_has_no_workflow_record(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id = _queue(session_factory)

    record = collect_run_record(session_factory, investigation_id)

    assert record["investigation"]["status"] == "pending"
    assert record["investigation"]["validation_outcome"] is None
    assert record["job"]["attempts"] == 0
    assert record["workflow"] is None
    assert record["diagnosis"] is None
    assert record["evidence"] == []


def test_an_unclaimed_case_is_reported_after_the_claim_timeout(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id = _queue(session_factory)
    clock = FakeClock()
    settings = RunSettings(case_timeout_seconds=600, claim_timeout_seconds=10)

    outcome = wait_for_case(session_factory, investigation_id, settings, clock, clock.sleep)

    assert outcome == "not_claimed"
    assert 10 <= clock.now < 13


def test_a_claimed_case_that_does_not_finish_times_out(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id = _queue(session_factory)
    with session_factory.begin() as session:
        assert claim_next_job(session) is not None
    clock = FakeClock()
    settings = RunSettings(case_timeout_seconds=20, claim_timeout_seconds=10)

    outcome = wait_for_case(session_factory, investigation_id, settings, clock, clock.sleep)

    assert outcome == "timed_out"
    assert 20 <= clock.now < 23


# Safety and lifecycle


def _refuse_every_target(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_info: object) -> None:
        raise LocalDatabaseRefusedError("Refusing a database connection to host 'elsewhere'.")

    monkeypatch.setattr(local_database, "require_local_target", refuse)
    monkeypatch.setattr(evaluation_runs, "require_local_target", refuse)


def test_every_new_pooled_connection_is_checked_not_only_the_first(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    enforce_local_database(engine)
    enforce_local_database(engine)  # Installing the check twice is harmless.
    # From now on every target is "elsewhere", as after a failover to another host.
    _refuse_every_target(monkeypatch)
    engine.dispose()

    with pytest.raises(LocalDatabaseRefusedError, match="elsewhere"), engine.connect():
        pass


def test_the_checkpoint_connection_is_checked_too(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    investigation_id = _queue(session_factory)
    _refuse_every_target(monkeypatch)

    with pytest.raises(LocalDatabaseRefusedError, match="elsewhere"):
        collect_run_record(session_factory, investigation_id)


def test_a_reserved_id_with_another_identity_is_granted_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    add_customer(session_factory)
    with session_factory.begin() as session:
        session.add(
            Engineer(id=EVALUATION_ENGINEER_ID, oidc_issuer="https://idp.example", oidc_subject="x")
        )

    with pytest.raises(EvaluationRefusedError, match="not the local evaluation engineer"):
        ensure_evaluation_engineer(session_factory, ["CUST-1001"])

    with session_factory() as session:
        for model in (EngineerRole, CustomerAccessAssignment):
            granted = session.scalar(
                select(func.count()).where(model.engineer_id == EVALUATION_ENGINEER_ID)
            )
            assert granted == 0


def test_only_one_experiment_holds_the_evaluation_lock(engine: Engine) -> None:
    with (
        evaluation_lock(engine),
        pytest.raises(EvaluationRefusedError, match="Another evaluation"),
        evaluation_lock(engine),
    ):
        pass
    # Released when the first experiment ends.
    with evaluation_lock(engine):
        pass


def test_an_experiment_does_not_start_while_an_evaluation_case_is_unfinished(
    session_factory: sessionmaker[Session],
) -> None:
    investigation_id = _queue(session_factory)

    with pytest.raises(EvaluationRefusedError, match=str(investigation_id)):
        require_no_unfinished_cases(session_factory)
    assert process_next_job(session_factory) is True
    require_no_unfinished_cases(session_factory)


# Checkpoint accounting with the real workflow


class InvalidModel:
    """Answers every decision with text that is not a decision."""

    async def generate(self, messages: Sequence[ChatMessage]) -> InferenceResult:
        return InferenceResult(content="I am not sure.", model="test-model", finish_reason="stop")


def test_every_rejected_decision_is_counted_including_the_terminal_one(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workflow, "_default_inference_provider", InvalidModel)
    investigation_id = _queue(session_factory)
    assert process_next_job(session_factory) is True

    record = collect_run_record(session_factory, investigation_id)

    assert record["investigation"]["status"] == "failed"
    assert record["workflow"]["stop_reason"] == "rejected_decisions"
    assert record["workflow"]["rejected_decisions"] == 2
    assert record["workflow"]["tool_call_history"] == []


def test_a_call_selected_when_the_deadline_passes_is_not_counted_as_executed(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    elapsed = iter([0.0])
    # The decision sees time left; collect_evidence then finds the deadline passed.
    monkeypatch.setattr(workflow, "_elapsed_seconds", lambda _state: next(elapsed, 1e9))
    investigation_id = _queue(session_factory)
    assert process_next_job(session_factory) is True

    record = collect_run_record(session_factory, investigation_id)

    assert record["workflow"]["stop_reason"] == "time_limit"
    assert record["workflow"]["tool_calls"] == 0
    assert record["workflow"]["tool_call_history"] == []
    assert record["evidence"] == []


def test_a_recovered_investigation_is_recorded_once_across_its_attempts(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    investigation_id = _queue(session_factory)
    hanging = HangingModel()
    monkeypatch.setattr(workflow, "_default_inference_provider", lambda: hanging)
    # The first attempt is interrupted while the model is generating its first decision.
    assert process_next_job(session_factory, shutdown_requested=hanging.started.is_set)
    with session_factory.begin() as session:
        session.execute(
            update(Job)
            .where(Job.investigation_id == investigation_id)
            .values(lease_expires_at=text("now() - interval '1 second'"))
        )
    monkeypatch.setattr(workflow, "_default_inference_provider", InvestigatingModel)
    assert process_next_job(session_factory) is True

    record = collect_run_record(session_factory, investigation_id)

    assert record["job"]["attempts"] == 2
    assert record["investigation"]["status"] == "completed"
    assert record["workflow"]["steps"] == 2
    assert record["workflow"]["tool_calls"] == 1
    assert [call["name"] for call in record["workflow"]["tool_call_history"]] == ["get_customer"]


def test_the_case_queue_does_not_queue_while_an_evaluation_case_is_unfinished(
    session_factory: sessionmaker[Session],
) -> None:
    # An earlier case's investigation is still queued.
    _queue(session_factory)
    queued: list[object] = []

    def run(example: Mapping[str, Any]) -> dict[str, Any]:
        queued.append(example)
        return {"run_status": "finished", "investigation_id": "i"}

    queue = CaseQueue(run, lambda: require_no_unfinished_cases(session_factory))

    with pytest.raises(EvaluationRefusedError, match="unfinished"):
        queue({"scenario_id": "SYN-AUTH-001"})

    assert queued == []


def test_the_peak_counts_this_experiments_running_investigations_only(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        since = session.execute(select(func.now())).scalar_one()
    # Seconds after ``since``: queued, claimed, and completed. The first is an earlier experiment's.
    # The others are all queued at once, but only two of them run together; the last never ran.
    times = [(-60, -50, 50), (0, 2, 20), (1, 10, 25), (1, 25, 30), (1, None, None)]
    for number, (queued, started, completed) in enumerate(times):
        investigation_id = _queue(session_factory, f"CUST-{number}")
        at = [since + timedelta(seconds=s) if s is not None else None for s in (started, completed)]
        with session_factory.begin() as session:
            session.execute(
                update(Investigation)
                .where(Investigation.id == investigation_id)
                .values(created_at=since + timedelta(seconds=queued))
            )
            session.execute(
                update(Job)
                .where(Job.investigation_id == investigation_id)
                .values(started_at=at[0], completed_at=at[1])
            )

    assert peak_running_investigations(session_factory, since) == 2


class FakeExperiments:
    """Runs an experiment's task like Phoenix's client, advancing a clock in each phase."""

    def __init__(self, clock: FakeClock, evaluation_error: Exception | None) -> None:
        self.clock = clock
        self.evaluation_error = evaluation_error
        self.runs: list[dict[str, Any]] = []
        self.evaluators: tuple[str, ...] = ()

    def run_experiment(self, *, dataset: Any, task: Any, **options: Any) -> dict[str, Any]:
        assert not options.get("evaluators")
        for example in dataset.examples:
            try:
                run = {"output": task(example["input"]), "error": None}
            except Exception as exc:
                run = {"output": None, "error": repr(exc)}
            self.runs.append({"id": example["id"], **run})
        self.clock.sleep(60)
        return {"experiment_id": "x", "task_runs": self.runs, "evaluation_runs": []}

    def evaluate_experiment(self, *, evaluators: Any, **_options: Any) -> dict[str, Any]:
        if self.evaluation_error is not None:
            raise self.evaluation_error
        self.evaluators = tuple(evaluators)
        self.clock.sleep(1000)
        return {"evaluation_runs": []}

    def get_experiment(self, **_options: Any) -> dict[str, Any]:
        return {"task_runs": self.runs, "evaluation_runs": []}


class FakeExperimentRun:
    """Runs ``run_experiment`` on three fake cases, with a fake Phoenix.

    Args:
        unfinished: The scenario whose investigation does not finish, if any.
        evaluation_error: Raised by Phoenix's client when it evaluates, if any.
        patch_status: Phoenix's response status to the metadata update.
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        monkeypatch: pytest.MonkeyPatch,
        unfinished: str | None = None,
        evaluation_error: Exception | None = None,
        patch_status: int = 200,
    ) -> None:
        self.session_factory = session_factory
        self.unfinished = unfinished
        self.patch_status = patch_status
        self.clock = FakeClock()
        self.experiments = FakeExperiments(self.clock, evaluation_error)
        # The metadata Phoenix was sent.
        self.patched: list[dict[str, Any]] = []
        examples = [
            {"id": f"run-{n}", "input": {"scenario_id": f"S{n}", "customer_reference": "CUST-2001"}}
            for n in range(3)
        ]
        info = {"name": "d", "version_id": "v", "examples": 3, "content_sha256": "h"}
        monkeypatch.setattr(
            evaluation_runs,
            "Client",
            lambda **_options: SimpleNamespace(experiments=self.experiments),
        )
        monkeypatch.setattr(
            evaluation_runs,
            "_pinned_dataset",
            lambda *_args: (SimpleNamespace(examples=examples), info),
        )
        monkeypatch.setattr(evaluation_runs, "run_case", self._run_case)

    def _run_case(self, _sessions: Any, _client: Any, example: Any, *_args: Any) -> dict[str, Any]:
        status = "timed_out" if example["scenario_id"] == self.unfinished else "finished"
        return {"run_status": status, "investigation_id": "i", **example}

    def _handle(self, request: httpx.Request) -> httpx.Response:
        assert request.method == "PATCH"
        self.patched.append(json.loads(request.content)["metadata"])
        return httpx.Response(self.patch_status)

    def run(self, concurrency: int = 1) -> dict[str, Any]:
        transport = httpx.MockTransport(self._handle)
        with httpx.Client(transport=transport, base_url="http://phoenix") as http:
            return run_experiment(
                self.session_factory,
                http,
                load_ground_truth(),
                "development",
                InferenceSettings(provider="vllm", base_url="http://127.0.0.1:8002/v1", model="m"),
                ValidatorSettings(
                    InferenceSettings(
                        provider="vllm",
                        base_url="http://127.0.0.1:8002/v1",
                        model="m",
                        generation=GenerationParameters(max_tokens=8192),
                    )
                ),
                InvestigationLimits(),
                RunSettings(concurrency=concurrency, num_workers=12),
                clock=self.clock,
            )


@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize("unfinished", [None, "S0"])
def test_the_task_phase_is_timed_before_the_evaluations(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    concurrency: int,
    unfinished: str | None,
) -> None:
    fake = FakeExperimentRun(session_factory, monkeypatch, unfinished=unfinished)

    summary = fake.run(concurrency)

    complete = unfinished is None
    assert summary["complete"] is complete
    # Every result is stored against its own example.
    for run in fake.experiments.runs:
        if run["output"] is not None:
            assert run["output"]["scenario_id"] == run["id"].replace("run-", "S")
    # All 17 evaluations are still published by a run without an evaluator model.
    assert len(fake.experiments.evaluators) == 17
    [metadata] = fake.patched
    assert metadata["execution"] == {
        "complete": complete,
        "execution_seconds": 60.0,
        "investigations_per_minute": 3.0 if complete else None,
        "peak_running_investigations": 0,
    }
    assert metadata["run"]["concurrency"] == concurrency
    assert metadata["run"]["num_workers"] == 12
    # What a deferred evaluation of the stored experiment reads.
    assert experiment_anchor(metadata)[2] == "anchor"


def test_an_evaluation_error_does_not_lose_the_execution_metrics(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeExperimentRun(
        session_factory, monkeypatch, evaluation_error=RuntimeError("evaluation failed")
    )

    with pytest.raises(RuntimeError, match="evaluation failed"):
        fake.run()

    assert len(fake.experiments.runs) == 3
    [metadata] = fake.patched
    assert metadata["execution"]["execution_seconds"] == 60.0
    assert metadata["execution"]["complete"] is True


def test_unstored_execution_metrics_fail_the_run_after_its_evaluations(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeExperimentRun(session_factory, monkeypatch, patch_status=500)

    with pytest.raises(httpx.HTTPStatusError):
        fake.run()

    assert len(fake.experiments.evaluators) == 17
