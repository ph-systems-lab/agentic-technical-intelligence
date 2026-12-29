"""Evaluate investigations against the synthetic scenarios with Phoenix Datasets and Experiments.

Development only. This script lives outside the application package and is
never part of a deployment. See ``evaluation_datasets`` and ``evaluation_runs``.

Commands:

- ``splits`` assigns a split to every scenario customer without one, stores
  the assignments, and validates the dataset.
- ``datasets`` validates the dataset and creates one Phoenix dataset per split.
- ``run --split SPLIT`` runs a split's dataset as a Phoenix Experiment through
  the running worker and MCP server, with real inference, records each case's
  results, and publishes the deterministic evaluations and, with an evaluator
  model configured through ``EVALUATOR_*``, the semantic judgments. It needs
  the local stack running, and refuses a database that is not on this machine.
- ``evaluate --experiment ID [--evaluations all|deterministic|semantic]``
  publishes the evaluations of an existing experiment again, replacing the
  earlier ones of the same names.
- ``validate-cases [--repetitions N] [--case ID ...]`` replays the semantic
  validator's regression cases against the configured validator model and
  writes each run, then a summary, as JSON lines to standard output. It needs
  only the validator's inference server; see ``evaluation_validator_cases``.

Usage::

    uv run --env-file .env python scripts/evaluate_investigations.py splits
    uv run --env-file .env python scripts/evaluate_investigations.py datasets
    uv run --env-file .env python scripts/evaluate_investigations.py run --split development
    uv run --env-file .env python scripts/evaluate_investigations.py evaluate --experiment ID
    uv run --env-file .env python scripts/evaluate_investigations.py evaluate --experiment ID \
        --evaluations semantic
    uv run --env-file .env python scripts/evaluate_investigations.py validate-cases --repetitions 3
"""

import argparse
import json
import logging
import os
import sys
from collections.abc import Callable, Sequence

import httpx
from evaluation_datasets import (
    SPLITS,
    DatasetMismatchError,
    DatasetValidationError,
    PhoenixDatasetStore,
    assign_new_customers,
    load_ground_truth,
    log_report,
    save_splits,
    upload_datasets,
    validate_ground_truth,
)
from evaluation_judgments import evaluator_settings
from evaluation_runs import (
    DEFAULT_CLAIM_TIMEOUT_SECONDS,
    SELECTIONS,
    EvaluationRefusedError,
    RunSettings,
    default_case_timeout,
    evaluate_experiment,
    run_experiment,
)
from evaluation_validator_cases import load_validator_cases, replay_cases
from local_database import LocalDatabaseRefusedError
from phoenix.client import Client
from phoenix.client.resources.datasets import DatasetUploadError
from sqlalchemy.exc import OperationalError

from agentic_technical_intelligence.database import get_session_factory
from agentic_technical_intelligence.inference.config import (
    get_inference_settings,
    get_validator_settings,
)
from agentic_technical_intelligence.inference.factory import create_inference_provider
from agentic_technical_intelligence.investigations.limits import (
    InvestigationLimits,
    get_investigation_limits,
)
from agentic_technical_intelligence.logging_config import configure_logging

logger = logging.getLogger("agentic_technical_intelligence.evaluate_investigations")

DEFAULT_PHOENIX_PORT = "6006"


class ExperimentIncompleteError(Exception):
    """Raised when an experiment lacks a result or an evaluation for some case."""


PHOENIX_TIMEOUT_SECONDS = 30


def default_phoenix_url() -> str:
    """Return the local Phoenix URL, on ``PHOENIX_PORT`` (default 6006)."""
    return f"http://127.0.0.1:{os.environ.get('PHOENIX_PORT') or DEFAULT_PHOENIX_PORT}"


def configured_workers() -> int | None:
    """Return ``NUM_WORKERS``, the worker processes the launchers start, or ``None`` if unset.

    Raises:
        ValueError: If it is not an integer.
    """
    raw = os.environ.get("NUM_WORKERS", "").strip()
    return int(raw) if raw else None


def assign_splits_command() -> None:
    """Assign and store splits for new scenario customers, then validate the dataset.

    Raises:
        DatasetValidationError: If the dataset is invalid after assignment; the
            assignments are stored anyway, for review.
    """
    ground_truth = load_ground_truth()
    splits = assign_new_customers(
        ground_truth.splits, (s["customer_reference"] for s in ground_truth.scenarios)
    )
    added = {c: s for c, s in splits.customers.items() if c not in ground_truth.splits.customers}
    if added:
        save_splits(splits)
    logger.info("Split assignments stored: added=%s", json.dumps(added, sort_keys=True))
    log_report(validate_ground_truth(load_ground_truth(splits=splits)))


def upload_datasets_command(phoenix_url: str) -> None:
    """Validate the dataset and create its Phoenix datasets."""
    with httpx.Client(base_url=phoenix_url, timeout=PHOENIX_TIMEOUT_SECONDS) as http:
        upload_datasets(PhoenixDatasetStore(http), load_ground_truth())


def run_settings(
    limits: InvestigationLimits,
    case_timeout: float | None,
    claim_timeout: float,
    concurrency: int,
) -> RunSettings:
    """Return how an experiment runs its cases.

    Without ``case_timeout``, a case waits as long as the configured limits let
    its investigation run; see ``evaluation_runs.default_case_timeout``. A
    shorter timeout is used as given, with a warning, since it can halt the
    experiment while an investigation is still within its limits.

    Raises:
        ValueError: If a setting is invalid.
    """
    budget = default_case_timeout(limits, claim_timeout)
    if case_timeout is not None and case_timeout < budget:
        logger.warning(
            "The case timeout is shorter than the investigation limits allow: "
            "case_timeout_seconds=%s limits_seconds=%s",
            case_timeout,
            budget,
        )
    return RunSettings(
        case_timeout_seconds=budget if case_timeout is None else case_timeout,
        claim_timeout_seconds=claim_timeout,
        concurrency=concurrency,
        num_workers=configured_workers(),
    )


def run_command(
    phoenix_url: str,
    split: str,
    case_timeout: float | None,
    claim_timeout: float,
    concurrency: int,
) -> None:
    """Run a split as a Phoenix Experiment of the investigation workflow.

    Raises:
        ExperimentIncompleteError: If a run is missing or a task error, or a
            case's investigation did not finish. A failed investigation is a
            result, not a failure of the experiment.
    """
    limits = get_investigation_limits()
    settings = run_settings(limits, case_timeout, claim_timeout, concurrency)
    with httpx.Client(base_url=phoenix_url, timeout=PHOENIX_TIMEOUT_SECONDS) as http:
        summary = run_experiment(
            get_session_factory(),
            http,
            load_ground_truth(),
            split,
            get_inference_settings(),
            get_validator_settings(),
            limits,
            settings,
            evaluator_settings(),
        )
    if not summary["complete"]:
        raise ExperimentIncompleteError(
            f"Experiment {summary['experiment_id']} is incomplete: "
            f"{summary['stored_runs']}/{summary['expected_runs']} runs stored, "
            f"{len(summary['task_errors'])} task errors, run statuses {summary['run_statuses']}."
        )
    _raise_if_evaluation_errors(summary)


def _raise_if_evaluation_errors(summary: dict) -> None:
    if summary["evaluation_errors"]:
        raise ExperimentIncompleteError(
            f"{len(summary['evaluation_errors'])} evaluations failed: "
            f"{'; '.join(summary['evaluation_errors'][:5])}"
        )


def evaluate_command(phoenix_url: str, experiment_id: str, selection: str) -> None:
    """Publish the evaluations of an existing experiment.

    Raises:
        ExperimentIncompleteError: If an evaluation was not published for some run.
    """
    # A deterministic-only publication needs no evaluator, nor a valid configuration of one.
    evaluator = evaluator_settings() if selection != "deterministic" else None
    with httpx.Client(base_url=phoenix_url, timeout=PHOENIX_TIMEOUT_SECONDS) as http:
        summary = evaluate_experiment(Client(http_client=http), experiment_id, evaluator, selection)
    _raise_if_evaluation_errors(summary)


def validate_cases_command(repetitions: int, selected: Sequence[str]) -> None:
    """Replay the validator's regression cases, writing each run and the summary as JSON lines.

    Raises:
        ValueError: If a selected case does not exist, the repetitions are
            below one, or the validator or limit settings are invalid.
    """
    settings = get_validator_settings()
    limits = get_investigation_limits()
    cases = load_validator_cases()
    unknown = set(selected) - {case.id for case in cases}
    if unknown:
        raise ValueError(f"Unknown validator cases: {', '.join(sorted(unknown))}.")
    if selected:
        cases = [case for case in cases if case.id in selected]
    summary = replay_cases(
        cases,
        repetitions,
        settings,
        create_inference_provider(settings.inference),
        limits.max_assessment_seconds,
        lambda run: print(json.dumps(run), flush=True),
    )
    print(json.dumps({"summary": summary}), flush=True)
    for case, result in summary.items():
        logger.info(
            "Validator case summary: case=%s runs=%d as_expected=%d verdicts=%s failures=%s "
            "max_seconds=%.1f",
            case,
            result["runs"],
            result["as_expected"],
            result["verdicts"],
            result["failures"],
            result["max_seconds"],
        )


def run_safely(command: Callable[[], None]) -> int:
    """Run a command, logging an expected failure and returning the exit code."""
    try:
        command()
    except DatasetValidationError as exc:
        for error in exc.errors:
            logger.error("Dataset invalid: %s", error)
        return 1
    except (
        DatasetMismatchError,
        DatasetUploadError,
        EvaluationRefusedError,
        ExperimentIncompleteError,
        LocalDatabaseRefusedError,
        ValueError,
        RuntimeError,
    ) as exc:
        logger.error("Command failed: %s", exc)
        return 1
    except httpx.HTTPError as exc:
        logger.error("Command failed: Phoenix request failed: error=%s", type(exc).__name__)
        return 1
    except OperationalError as exc:
        logger.error(
            "Command failed: database connection failed: error=%s", type(exc.orig).__name__
        )
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--phoenix-url", default=default_phoenix_url(), help="The Phoenix base URL."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("splits", help="Assign splits to new scenario customers.")
    commands.add_parser("datasets", help="Create the development and held-out datasets.")
    run = commands.add_parser("run", help="Run a split as a Phoenix Experiment.")
    run.add_argument("--split", required=True, choices=SPLITS, help="The split to run.")
    run.add_argument(
        "--case-timeout",
        type=float,
        default=None,
        help="Seconds to wait for each investigation to finish (default: the claim timeout plus "
        "the investigation's duration and assessment limits, plus a margin).",
    )
    run.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Cases to run at once, at most the number of running workers (default: 1).",
    )
    evaluate = commands.add_parser("evaluate", help="Evaluate an existing experiment.")
    evaluate.add_argument("--experiment", required=True, help="The Phoenix experiment ID.")
    evaluate.add_argument(
        "--evaluations", choices=SELECTIONS, default="all", help="Which evaluations to publish."
    )
    cases = commands.add_parser(
        "validate-cases", help="Replay the semantic validator's regression cases."
    )
    cases.add_argument("--repetitions", type=int, default=3, help="Runs of each case (default: 3).")
    cases.add_argument(
        "--case",
        action="append",
        default=[],
        help="Replay only this case, such as Q6; repeat for several (default: every case).",
    )
    run.add_argument(
        "--claim-timeout",
        type=float,
        default=DEFAULT_CLAIM_TIMEOUT_SECONDS,
        help="Seconds a case's job may stay unclaimed before the case is reported unclaimed.",
    )
    return parser


def main() -> int:
    """Run the selected command.

    Returns:
        The exit code: ``1`` if the dataset is invalid, a Phoenix dataset holds
        other examples, the settings, configuration, or database are refused,
        Phoenix cannot be reached or rejects an upload, or an experiment is
        incomplete; otherwise ``0``. A case whose investigation fails does not
        fail the command.
    """
    args = _parser().parse_args()
    configure_logging()
    if args.command == "splits":
        return run_safely(assign_splits_command)
    if args.command == "datasets":
        return run_safely(lambda: upload_datasets_command(args.phoenix_url))
    if args.command == "evaluate":
        return run_safely(
            lambda: evaluate_command(args.phoenix_url, args.experiment, args.evaluations)
        )
    if args.command == "validate-cases":
        return run_safely(lambda: validate_cases_command(args.repetitions, args.case))
    return run_safely(
        lambda: run_command(
            args.phoenix_url,
            args.split,
            args.case_timeout,
            args.claim_timeout,
            args.concurrency,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
