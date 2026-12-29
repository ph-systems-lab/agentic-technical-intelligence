"""PostgreSQL tests that the deterministic evaluations match records in real tool results.

The synthetic dataset is seeded, and each scenario's tool results are built by
the capability functions that the MCP tools call, as JSON, like the evidence an
investigation records.
"""

import pytest
from evaluation_datasets import dataset_examples, load_ground_truth
from evaluation_runs import seeding_anchor
from evaluation_scores import EXACT_TOLERANCE, RecordMatcher, supporting_evidence_coverage
from seed_synthetic import DATASET, seed_synthetic_data, synthetic_customer_id, synthetic_record_id
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.api_management import diagnostics, import_diagnostics
from agentic_technical_intelligence.api_management.models import ApiKey, AuthenticationFailure
from agentic_technical_intelligence.incidents import service_incidents

pytestmark = pytest.mark.integration

EXAMPLES = [
    example
    for split in ("development", "held_out")
    for example in dataset_examples(load_ground_truth(), split)
]


def _tool_results(session: Session, reference: str) -> list[dict]:
    customer_id = synthetic_customer_id(reference)
    results = {
        "get_api_authentication_diagnostics": diagnostics.get_api_authentication_diagnostics(
            session, customer_id
        ),
        "get_import_diagnostics": import_diagnostics.get_import_diagnostics(session, customer_id),
        "get_service_incidents": service_incidents.get_service_incidents(session, customer_id),
    }
    return [
        {
            "id": f"e-{tool}",
            "customer_id": str(customer_id),
            "source": f"mcp:{tool}",
            "outcome": "observed",
            "data": result.model_dump(mode="json") if result is not None else None,
        }
        for tool, result in results.items()
    ]


def test_the_seeding_anchor_recovers_every_seeded_time_exactly(
    session_factory: sessionmaker[Session],
) -> None:
    seed_synthetic_data(session_factory)

    anchor = seeding_anchor(session_factory)

    with session_factory() as session:
        for reference, key in DATASET.api_keys:
            seeded = session.get_one(ApiKey, synthetic_record_id(reference, "key", key.slug))
            assert seeded.created_at == anchor - key.created_ago
        for reference, failure in DATASET.failures:
            row = session.get_one(
                AuthenticationFailure, synthetic_record_id(reference, "failure", failure.slug)
            )
            assert row.occurred_at == anchor - failure.occurred_ago


@pytest.mark.parametrize("example", EXAMPLES, ids=[e["input"]["scenario_id"] for e in EXAMPLES])
def test_every_supporting_record_is_matched_in_the_scenarios_tool_results(
    session_factory: sessionmaker[Session], example: dict
) -> None:
    seed_synthetic_data(session_factory)
    matcher = RecordMatcher(seeding_anchor(session_factory), EXACT_TOLERANCE)
    reference = example["input"]["customer_reference"]
    with session_factory() as session:
        evidence = _tool_results(session, reference)
    output = {
        "run_status": "finished",
        "customer_id": str(synthetic_customer_id(reference)),
        "evidence": evidence,
    }

    result = supporting_evidence_coverage(output, example["output"], matcher)

    if example["output"]["supporting_records"]:
        assert (result["label"], result["score"]) == ("complete", 1), result["metadata"]
    else:
        assert result["label"] == "not_applicable"
