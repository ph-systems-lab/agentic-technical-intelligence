import json

import pytest

from agentic_technical_intelligence.api_management.models import AuthenticationFailureReason
from agentic_technical_intelligence.investigations.decisions import (
    DecisionRejectedError,
    FinishDecision,
    parse_decision,
    system_prompt,
)
from agentic_technical_intelligence.investigations.tool_execution import (
    TOOL_DESCRIPTIONS,
    ToolCall,
)

CUSTOMER_ID = "00000000-0000-0000-0000-00000000c001"
GET_CUSTOMER = ToolCall("get_customer", {"customer_id": CUSTOMER_ID})
DIAGNOSTICS_TOOL = "get_api_authentication_diagnostics"
IMPORT_TOOL = "get_import_diagnostics"
INCIDENTS_TOOL = "get_service_incidents"


@pytest.mark.parametrize(
    "content",
    [
        '{"action": "call_tool", "tool": "get_customer", "arguments": {}}',
        '{"action": "call_tool", "tool": "get_customer"}',
        '<think>The account may be suspended.</think>\n{"action": "call_tool", '
        '"tool": "get_customer", "arguments": {}}',
        '```json\n{"action": "call_tool", "tool": "get_customer", "arguments": {}}\n```',
    ],
    ids=["plain", "no-arguments", "thinking", "code-fence"],
)
def test_tool_call_decision_gets_the_investigation_customer(content: str) -> None:
    assert parse_decision(content, CUSTOMER_ID) == GET_CUSTOMER


def test_model_can_select_api_authentication_diagnostics() -> None:
    content = json.dumps({"action": "call_tool", "tool": DIAGNOSTICS_TOOL, "arguments": {}})

    assert parse_decision(content, CUSTOMER_ID) == ToolCall(
        DIAGNOSTICS_TOOL, {"customer_id": CUSTOMER_ID}
    )


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"customer_id": CUSTOMER_ID}, "must not include customer_id"),
        ({"customer_id": "00000000-0000-0000-0000-00000000c002"}, "must not include customer_id"),
        ({"since_days": 30}, f"invalid arguments for tool {DIAGNOSTICS_TOOL}"),
    ],
    ids=["own-customer", "other-customer", "extra-argument"],
)
def test_api_authentication_diagnostics_arguments_from_the_model_are_rejected(
    arguments: dict[str, object], reason: str
) -> None:
    content = json.dumps({"action": "call_tool", "tool": DIAGNOSTICS_TOOL, "arguments": arguments})

    with pytest.raises(DecisionRejectedError, match=reason):
        parse_decision(content, CUSTOMER_ID)


def test_model_can_filter_import_diagnostics_by_integration() -> None:
    integration_id = "00000000-0000-0000-0000-0000000001a1"
    content = json.dumps(
        {
            "action": "call_tool",
            "tool": IMPORT_TOOL,
            "arguments": {"integration_id": integration_id},
        }
    )

    assert parse_decision(content, CUSTOMER_ID) == ToolCall(
        IMPORT_TOOL, {"integration_id": integration_id, "customer_id": CUSTOMER_ID}
    )


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"customer_id": CUSTOMER_ID}, "must not include customer_id"),
        ({"import_job_id": "latest"}, f"invalid arguments for tool {IMPORT_TOOL}"),
        ({"status": "failed"}, f"invalid arguments for tool {IMPORT_TOOL}"),
    ],
    ids=["customer", "invalid-filter", "extra-argument"],
)
def test_import_diagnostics_arguments_from_the_model_are_rejected(
    arguments: dict[str, object], reason: str
) -> None:
    content = json.dumps({"action": "call_tool", "tool": IMPORT_TOOL, "arguments": arguments})

    with pytest.raises(DecisionRejectedError, match=reason):
        parse_decision(content, CUSTOMER_ID)


def test_model_can_filter_service_incidents_by_status_and_service() -> None:
    arguments = {"status": "identified", "service": "authentication"}
    content = json.dumps({"action": "call_tool", "tool": INCIDENTS_TOOL, "arguments": arguments})

    assert parse_decision(content, CUSTOMER_ID) == ToolCall(
        INCIDENTS_TOOL, {**arguments, "customer_id": CUSTOMER_ID}
    )


@pytest.mark.parametrize(
    "arguments",
    [{"status": "open"}, {"service": "billing"}, {"incident_id": "INC-1"}],
    ids=["unknown-status", "unknown-service", "extra-argument"],
)
def test_service_incidents_arguments_from_the_model_are_rejected(
    arguments: dict[str, object],
) -> None:
    content = json.dumps({"action": "call_tool", "tool": INCIDENTS_TOOL, "arguments": arguments})

    with pytest.raises(DecisionRejectedError, match=f"invalid arguments for tool {INCIDENTS_TOOL}"):
        parse_decision(content, CUSTOMER_ID)


def test_finish_decision_is_returned() -> None:
    decision = parse_decision('{"action": "finish", "reason": "Enough evidence."}', CUSTOMER_ID)

    assert decision == FinishDecision("Enough evidence.")


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("Call get_customer.", "no JSON object"),
        ('{"action": "call_tool", "tool": ', "no JSON object"),
        ('{"action": call_tool}', "not a valid JSON object"),
        ('{"action": "escalate"}', "the response must be"),
        ('{"action": "call_tool", "tool": "get_customer", "note": "x"}', "the response must be"),
        ('{"action": "finish", "reason": "' + "x" * 1001 + '"}', "the response must be"),
        ('{"action": "call_tool", "tool": "delete_customer"}', "not available"),
        ('{"action": "call_tool", "tool": "get_health"}', "not available"),
        (
            json.dumps(
                {
                    "action": "call_tool",
                    "tool": "get_customer",
                    "arguments": {"customer_id": CUSTOMER_ID},
                }
            ),
            "must not include customer_id",
        ),
        (
            '{"action": "call_tool", "tool": "get_customer", "arguments": {"limit": 5}}',
            "invalid arguments for tool get_customer",
        ),
    ],
)
def test_invalid_decisions_are_rejected(content: str, reason: str) -> None:
    with pytest.raises(DecisionRejectedError, match=reason):
        parse_decision(content, CUSTOMER_ID)


def test_rejection_reason_never_echoes_model_output() -> None:
    with pytest.raises(DecisionRejectedError) as raised:
        parse_decision('{"action": "call_tool", "tool": "secret-tool-name"}', CUSTOMER_ID)

    assert "secret-tool-name" not in raised.value.reason


def test_system_prompt_describes_tools_without_the_customer_argument() -> None:
    prompt = system_prompt()

    assert "get_customer" in prompt
    assert f"- {DIAGNOSTICS_TOOL}: Investigate API key and permission problems" in prompt
    assert f"- {IMPORT_TOOL}: Investigate failed data imports" in prompt
    assert '"integration_id"' in prompt
    assert f"- {INCIDENTS_TOOL}: Check whether the problem is related" in prompt
    assert "customer_id" not in prompt
    assert '"properties": {}' in prompt


def test_api_authentication_diagnostics_advertise_key_status_scopes_and_failure_reasons() -> None:
    description = TOOL_DESCRIPTIONS[DIAGNOSTICS_TOOL]

    for status in ("active", "revoked", "expired"):
        assert status in description
    assert "scopes" in description
    assert "missing permissions" in description
    # Every failure reason the tool reports is advertised, including permission failures.
    for reason in AuthenticationFailureReason:
        assert reason.value in description


def test_system_prompt_lists_the_service_incident_filter_values() -> None:
    [line] = [
        line for line in system_prompt().splitlines() if line.startswith(f"- {INCIDENTS_TOOL}:")
    ]
    schema = json.loads(line.split("Arguments (JSON Schema): ", 1)[1])

    status, _ = schema["properties"]["status"]["anyOf"]
    service, _ = schema["properties"]["service"]["anyOf"]
    assert status["enum"] == ["investigating", "identified", "monitoring", "resolved"]
    assert "data_imports" in service["enum"]
    assert "$ref" not in line
