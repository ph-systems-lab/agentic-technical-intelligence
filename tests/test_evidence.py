from agentic_technical_intelligence.investigations.evidence import new_evidence_id


def test_evidence_ids_are_unique() -> None:
    assert new_evidence_id() != new_evidence_id()
