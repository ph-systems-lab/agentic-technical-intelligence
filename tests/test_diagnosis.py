import json
from typing import Any

import pytest

from agentic_technical_intelligence.investigations.diagnosis import (
    Confidence,
    Diagnosis,
    DiagnosisRejectedError,
    InvestigationOutcome,
    citable_evidence,
    has_observed_evidence,
    insufficient_evidence_diagnosis,
    parse_diagnosis,
    result_text,
)
from agentic_technical_intelligence.investigations.models import ValidationOutcome

CUSTOMER_ID = "00000000-0000-0000-0000-00000000c001"
OTHER_CUSTOMER_ID = "00000000-0000-0000-0000-00000000c002"
CONTEXT_ID = "00000000-0000-0000-0000-0000000000e0"
ACCOUNT_ID = "00000000-0000-0000-0000-0000000000e1"
KEYS_ID = "00000000-0000-0000-0000-0000000000e2"
UNAVAILABLE_ID = "00000000-0000-0000-0000-0000000000e3"
OTHER_CUSTOMER_EVIDENCE_ID = "00000000-0000-0000-0000-0000000000e4"
UNKNOWN_ID = "00000000-0000-0000-0000-0000000000ff"

EVIDENCE: list[dict[str, Any]] = [
    {"id": CONTEXT_ID, "source": "investigation", "summary": "Context verified."},
    {
        "id": ACCOUNT_ID,
        "source": "mcp:get_customer",
        "summary": "Result of tool get_customer.",
        "outcome": "observed",
        "data": {"customer_id": CUSTOMER_ID, "status": "active"},
    },
    {
        "id": KEYS_ID,
        "source": "mcp:get_api_key_status",
        "summary": "Result of tool get_api_key_status.",
        "outcome": "observed",
        "data": {"customer_id": CUSTOMER_ID, "key_status": "expired"},
    },
    {
        "id": UNAVAILABLE_ID,
        "source": "mcp:search_incidents",
        "summary": "Tool search_incidents was unavailable.",
        "outcome": "unavailable",
    },
    {
        "id": OTHER_CUSTOMER_EVIDENCE_ID,
        "source": "mcp:get_customer",
        "summary": "Result of tool get_customer.",
        "outcome": "observed",
        "data": {"customer_id": OTHER_CUSTOMER_ID},
    },
]
CITABLE = citable_evidence(EVIDENCE, CUSTOMER_ID)

# The handles a model context shows for EVIDENCE: its position in it. The other customer's
# evidence, E5, is excluded from the context, so it has no handle.
CONTEXT, ACCOUNT, KEYS, UNAVAILABLE, OTHER_CUSTOMER_EVIDENCE = "E1", "E2", "E3", "E4", "E5"
HANDLES = {CONTEXT: CONTEXT_ID, ACCOUNT: ACCOUNT_ID, KEYS: KEYS_ID, UNAVAILABLE: UNAVAILABLE_ID}


def _diagnosis(**overrides: Any) -> dict[str, Any]:
    diagnosis: dict[str, Any] = {
        "confidence": "moderate",
        "root_cause": {"statement": "The API key expired.", "evidence_ids": [KEYS]},
        "verified_facts": [{"statement": "The key is expired.", "evidence_ids": [KEYS]}],
        "hypotheses": [{"statement": "Rotation was missed.", "evidence_ids": []}],
        "limitations": ["Incident data was unavailable."],
        "next_steps": ["Ask the customer to rotate the key."],
        "escalation": {"recommended": False, "reason": None},
    }
    return {**diagnosis, **overrides}


def _parse(diagnosis: dict[str, Any]) -> Any:
    return parse_diagnosis(json.dumps(diagnosis), CITABLE, HANDLES)


def _rejected(diagnosis: dict[str, Any]) -> str:
    with pytest.raises(DiagnosisRejectedError) as raised:
        _parse(diagnosis)
    return raised.value.reason


def test_valid_diagnosis_is_accepted_with_facts_and_hypotheses_separate() -> None:
    content = "<think>Reasoning about the evidence.</think>" + json.dumps(_diagnosis())

    diagnosis = parse_diagnosis(content, CITABLE, HANDLES)

    assert diagnosis.confidence is Confidence.MODERATE
    assert diagnosis.root_cause is not None
    assert diagnosis.verified_facts[0].evidence_ids == [KEYS_ID]
    assert diagnosis.hypotheses[0].statement == "Rotation was missed."
    assert diagnosis.evidence_ids() == [KEYS_ID]


def test_citable_evidence_excludes_other_customers_evidence_and_customer_verification() -> None:
    assert set(CITABLE) == {ACCOUNT_ID, KEYS_ID, UNAVAILABLE_ID}


@pytest.mark.parametrize("field", ["root_cause", "verified_facts", "hypotheses"])
def test_citing_the_customer_verification_is_rejected_even_with_observed_evidence(
    field: str,
) -> None:
    finding = {"statement": "The customer is verified.", "evidence_ids": [KEYS, CONTEXT]}

    reason = _rejected(_diagnosis(**{field: finding if field == "root_cause" else [finding]}))

    assert reason == "1 evidence references do not name evidence of this investigation"


def test_handles_resolve_to_the_evidence_ids_they_stand_for() -> None:
    root_cause = {"statement": "The API key expired.", "evidence_ids": [KEYS, ACCOUNT]}
    facts = [
        {"statement": "The key is expired.", "evidence_ids": [KEYS, KEYS]},
        {"statement": "The account is active.", "evidence_ids": [ACCOUNT]},
    ]
    hypotheses = [{"statement": "An incident.", "evidence_ids": [UNAVAILABLE, ACCOUNT]}]

    diagnosis = _parse(
        _diagnosis(root_cause=root_cause, verified_facts=facts, hypotheses=hypotheses)
    )

    assert diagnosis.root_cause is not None
    assert diagnosis.root_cause.evidence_ids == [KEYS_ID, ACCOUNT_ID]
    assert [fact.evidence_ids for fact in diagnosis.verified_facts] == [
        [KEYS_ID, KEYS_ID],
        [ACCOUNT_ID],
    ]
    assert diagnosis.hypotheses[0].evidence_ids == [UNAVAILABLE_ID, ACCOUNT_ID]
    assert diagnosis.evidence_ids() == [KEYS_ID, ACCOUNT_ID, UNAVAILABLE_ID]


@pytest.mark.parametrize(
    "reference",
    ["E9", OTHER_CUSTOMER_EVIDENCE],
    ids=["unknown", "excluded-other-customer"],
)
def test_handles_not_shown_in_the_context_are_rejected(reference: str) -> None:
    hypotheses = [{"statement": "A guess.", "evidence_ids": [reference]}]

    reason = _rejected(_diagnosis(hypotheses=hypotheses))

    assert reason == "1 evidence references do not name evidence shown in the evidence list"


@pytest.mark.parametrize(
    "reference",
    [
        KEYS_ID,
        UNKNOWN_ID,
        OTHER_CUSTOMER_EVIDENCE_ID,
        KEYS_ID[:-2],
        "evidence-1",
        "e3",
        " E3",
        "E3 ",
        "E3\n",
        "E03",
        "E0",
        "E",
        "E-3",
        "E3,E2",
        "[E3]",
        "\uff253",
        "E\u0663",
        "",
    ],
    ids=[
        "evidence-id",
        "fabricated-id",
        "other-customer-id",
        "truncated-id",
        "not-a-handle",
        "lowercase",
        "leading-space",
        "trailing-space",
        "trailing-newline",
        "zero-padded",
        "zero",
        "no-number",
        "negative",
        "two-handles",
        "bracketed",
        "fullwidth-letter",
        "non-ascii-digit",
        "empty",
    ],
)
def test_malformed_references_are_rejected_without_repair(reference: str) -> None:
    hypotheses = [{"statement": "A guess.", "evidence_ids": [reference]}]

    reason = _rejected(_diagnosis(hypotheses=hypotheses))

    assert reason == "1 evidence references are not evidence handles such as E1"


def test_rejection_reasons_never_repeat_model_output() -> None:
    hypotheses = [{"statement": "A guess.", "evidence_ids": [UNKNOWN_ID, "E42"]}]

    reason = _rejected(_diagnosis(hypotheses=hypotheses))

    assert UNKNOWN_ID not in reason
    assert "E42" not in reason


def test_handle_resolving_to_evidence_that_is_not_citable_is_rejected() -> None:
    # Defense in depth: handles come from the context, but citability is checked again.
    handles = {**HANDLES, OTHER_CUSTOMER_EVIDENCE: OTHER_CUSTOMER_EVIDENCE_ID}
    hypotheses = [{"statement": "A guess.", "evidence_ids": [OTHER_CUSTOMER_EVIDENCE]}]

    with pytest.raises(DiagnosisRejectedError) as raised:
        parse_diagnosis(json.dumps(_diagnosis(hypotheses=hypotheses)), CITABLE, handles)

    assert "do not name evidence of this investigation" in raised.value.reason


def test_the_same_handle_resolves_only_within_its_own_mapping() -> None:
    # Two investigations' contexts both show E1, for different evidence.
    other_id = "00000000-0000-0000-0000-0000000000a1"
    other_evidence = citable_evidence([{**EVIDENCE[2], "id": other_id}], CUSTOMER_ID)
    root_cause = {"statement": "The API key expired.", "evidence_ids": ["E1"]}
    content = json.dumps(_diagnosis(root_cause=root_cause, verified_facts=[]))

    own = parse_diagnosis(content, other_evidence, {"E1": other_id})

    assert own.evidence_ids() == [other_id]
    with pytest.raises(DiagnosisRejectedError):
        # E1 of this context is the context marker, which is not an observed result.
        parse_diagnosis(content, CITABLE, HANDLES)
    with pytest.raises(DiagnosisRejectedError):
        # A mapping never resolves to another investigation's evidence.
        parse_diagnosis(content, CITABLE, {"E1": other_id})


@pytest.mark.parametrize(
    "references",
    [[], [UNAVAILABLE]],
    ids=["none", "unavailable"],
)
def test_verified_fact_without_an_observed_tool_result_is_rejected(references: list[str]) -> None:
    facts = [
        {"statement": "The key is expired.", "evidence_ids": [KEYS]},
        {"statement": "Incidents were checked.", "evidence_ids": references},
    ]

    reason = _rejected(_diagnosis(verified_facts=facts))

    assert reason == "every verified fact must cite an observed tool result"


@pytest.mark.parametrize(
    "references",
    [[KEYS], [UNAVAILABLE, KEYS]],
    ids=["observed", "unavailable-and-observed"],
)
def test_verified_fact_citing_an_observed_tool_result_is_accepted(references: list[str]) -> None:
    facts = [{"statement": "The key is expired.", "evidence_ids": references}]

    diagnosis = _parse(_diagnosis(verified_facts=facts))

    assert diagnosis.verified_facts[0].evidence_ids == [HANDLES[item] for item in references]


def test_unavailable_evidence_may_be_cited_by_hypotheses() -> None:
    hypotheses = [{"statement": "An incident may be ongoing.", "evidence_ids": [UNAVAILABLE]}]

    diagnosis = _parse(_diagnosis(hypotheses=hypotheses))

    assert diagnosis.hypotheses[0].evidence_ids == [UNAVAILABLE_ID]


@pytest.mark.parametrize("confidence", ["0.9", 0.9, "certain", "High"])
def test_confidence_outside_the_categories_is_rejected(confidence: object) -> None:
    assert "confidence" in _rejected(_diagnosis(confidence=confidence))


SENSITIVE_KEY = "00000000-0000-0000-0000-0000000000aa password=hunter2"


def test_extra_fields_are_rejected_without_repeating_their_names() -> None:
    reason = _rejected(_diagnosis(probability=0.9))

    assert (
        reason
        == "the diagnosis does not match the required form; unexpected fields in: the diagnosis"
    )
    assert "probability" not in reason


def test_unexpected_nested_fields_are_named_by_their_schema_location_only() -> None:
    root_cause = {"statement": "The API key expired.", "evidence_ids": [KEYS], SENSITIVE_KEY: 1}
    facts = [{"statement": "The key is expired.", "evidence_ids": [KEYS], SENSITIVE_KEY: 2}]
    escalation = {"recommended": False, "reason": None, SENSITIVE_KEY: 3}

    reason = _rejected(
        _diagnosis(
            root_cause=root_cause,
            verified_facts=facts,
            escalation=escalation,
            confidence="certain",
            **{SENSITIVE_KEY: 4},
        )
    )

    assert reason == (
        "the diagnosis does not match the required form; invalid fields: confidence; "
        "unexpected fields in: escalation, root_cause, the diagnosis, verified_facts.0"
    )
    assert "0000000000aa" not in reason
    assert "hunter2" not in reason


def test_invalid_values_are_reported_by_field_without_repeating_them() -> None:
    facts = [{"statement": "", "evidence_ids": "E3 hunter2"}]

    reason = _rejected(_diagnosis(verified_facts=facts, hypotheses="hunter2"))

    assert reason == (
        "the diagnosis does not match the required form; invalid fields: hypotheses, "
        "verified_facts.0.evidence_ids, verified_facts.0.statement"
    )


def test_insufficient_evidence_must_not_state_a_root_cause() -> None:
    reason = _rejected(_diagnosis(confidence="insufficient_evidence"))

    assert reason == "root_cause must be null when confidence is insufficient_evidence"


def test_insufficient_evidence_without_root_cause_is_accepted() -> None:
    diagnosis = _parse(_diagnosis(confidence="insufficient_evidence", root_cause=None))

    assert diagnosis.confidence is Confidence.INSUFFICIENT_EVIDENCE
    assert result_text(diagnosis) == (
        "Confidence: Insufficient evidence. A responsible diagnosis cannot be made from the "
        "evidence."
    )


def test_conclusion_without_root_cause_is_rejected() -> None:
    reason = _rejected(_diagnosis(confidence="low", root_cause=None))

    assert reason == "root_cause is required unless confidence is insufficient_evidence"


def test_root_cause_must_cite_an_observed_tool_result() -> None:
    root_cause = {"statement": "The API key expired.", "evidence_ids": [UNAVAILABLE]}

    reason = _rejected(_diagnosis(confidence="low", root_cause=root_cause))

    assert reason == "root_cause must cite at least one observed tool result"


def test_high_confidence_with_one_observed_source_is_accepted() -> None:
    # The API key result and an unavailable tool: one observed tool source in all.
    evidence = citable_evidence([EVIDENCE[2], EVIDENCE[3]], CUSTOMER_ID)
    observed = {
        record["source"] for record in evidence.values() if record.get("outcome") == "observed"
    }
    assert observed == {"mcp:get_api_key_status"}

    diagnosis = parse_diagnosis(json.dumps(_diagnosis(confidence="high")), evidence, HANDLES)

    assert diagnosis.confidence is Confidence.HIGH
    assert result_text(diagnosis) == "Confidence: High. Likely root cause: The API key expired."


def test_high_confidence_with_two_observed_sources_is_accepted() -> None:
    root_cause = {"statement": "The API key expired.", "evidence_ids": [KEYS, ACCOUNT]}

    diagnosis = _parse(_diagnosis(confidence="high", root_cause=root_cause))

    assert diagnosis.confidence is Confidence.HIGH


def test_high_confidence_without_an_observed_tool_result_is_rejected() -> None:
    root_cause = {"statement": "The API key expired.", "evidence_ids": [UNAVAILABLE]}
    # Verified facts citing an observed result do not substitute for the root cause's citation.
    reason = _rejected(_diagnosis(confidence="high", root_cause=root_cause))

    assert reason == "root_cause must cite at least one observed tool result"


def test_escalation_requires_a_reason() -> None:
    escalation = {"recommended": True, "reason": None}

    reason = _rejected(_diagnosis(escalation=escalation))

    assert reason == "an escalation recommendation must give a reason"


@pytest.mark.parametrize("content", ["The key expired.", "{not json}"])
def test_response_without_a_json_diagnosis_is_rejected(content: str) -> None:
    with pytest.raises(DiagnosisRejectedError):
        parse_diagnosis(content, CITABLE, HANDLES)


def test_insufficient_evidence_diagnosis_reports_unavailable_sources() -> None:
    evidence = citable_evidence([EVIDENCE[0], EVIDENCE[3]], CUSTOMER_ID)

    diagnosis = insufficient_evidence_diagnosis(evidence, "the step limit was reached")

    assert not has_observed_evidence(evidence)
    assert diagnosis.confidence is Confidence.INSUFFICIENT_EVIDENCE
    assert diagnosis.root_cause is None
    assert any("mcp:search_incidents" in item for item in diagnosis.limitations)
    assert diagnosis.escalation.recommended


def test_completed_outcome_cannot_have_an_unsuccessful_validation() -> None:
    with pytest.raises(ValueError, match="cannot have an unsuccessful validation"):
        InvestigationOutcome("Done.", validation_outcome=ValidationOutcome.UNSUCCESSFUL)


def test_completed_outcome_has_no_validation_outcome_by_default() -> None:
    assert InvestigationOutcome("Done.").validation_outcome is None


INSUFFICIENT = insufficient_evidence_diagnosis({}, "the model found no further evidence")


@pytest.mark.parametrize(
    "validation_outcome", [ValidationOutcome.ACCEPTED, ValidationOutcome.UNAVAILABLE]
)
def test_completed_outcome_of_a_validated_diagnosis_requires_the_diagnosis(
    validation_outcome: ValidationOutcome,
) -> None:
    with pytest.raises(ValueError, match="requires a diagnosis"):
        InvestigationOutcome("Done.", validation_outcome=validation_outcome)

    outcome = InvestigationOutcome("Done.", INSUFFICIENT, validation_outcome=validation_outcome)
    assert outcome.validation_outcome is validation_outcome


@pytest.mark.parametrize("diagnosis", [None, INSUFFICIENT], ids=["without", "with"])
def test_completed_outcome_not_requiring_validation_keeps_its_diagnosis_optional(
    diagnosis: Diagnosis | None,
) -> None:
    outcome = InvestigationOutcome(
        "Done.", diagnosis, validation_outcome=ValidationOutcome.NOT_REQUIRED
    )

    assert outcome.validation_outcome is ValidationOutcome.NOT_REQUIRED


@pytest.mark.parametrize("value", ["accepted", "unavailable", "not_required", "approved", ""])
def test_completed_outcome_rejects_raw_or_unknown_validation_outcomes(value: str) -> None:
    with pytest.raises(ValueError, match="must be a ValidationOutcome"):
        InvestigationOutcome("Done.", INSUFFICIENT, validation_outcome=value)  # type: ignore[arg-type]


def test_completed_outcome_rejects_unsuccessful_even_with_a_diagnosis() -> None:
    with pytest.raises(ValueError, match="cannot have an unsuccessful validation"):
        InvestigationOutcome(
            "Done.", INSUFFICIENT, validation_outcome=ValidationOutcome.UNSUCCESSFUL
        )
