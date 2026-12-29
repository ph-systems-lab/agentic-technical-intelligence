import json
import re
from pathlib import Path

import pytest
from seed_demo_engineers import (
    CUSTOMERS,
    DEMO_ISSUER,
    ENGINEERS,
    ISOLATION_AUTHORIZED_INVESTIGATION,
    ISOLATION_RESTRICTED_INVESTIGATION,
    SEED_FILE,
    PreparedInvestigation,
    load_seed_data,
)
from seed_synthetic import DATASET

REALM_PATH = Path(__file__).parents[1] / "demo" / "keycloak" / "ati-demo-realm.json"
COMPOSE_PATH = Path(__file__).parents[1] / "compose.yaml"
SCENARIOS_PATH = Path(__file__).parents[1] / "frontend" / "src" / "demo" / "scenarios.ts"


def _realm() -> dict:
    return json.loads(REALM_PATH.read_text())


def test_engineers_match_the_demo_realm_users() -> None:
    users = {
        user["id"]: (user["username"], user["email"], f"{user['firstName']} {user['lastName']}")
        for user in _realm()["users"]
    }

    assert users == {
        engineer.subject: (engineer.username, engineer.email, engineer.display_name)
        for engineer in ENGINEERS
    }


def test_demo_issuer_is_the_realm_at_the_compose_hostname() -> None:
    assert "KC_HOSTNAME: http://localhost:8080" in COMPOSE_PATH.read_text()
    assert f"http://localhost:8080/realms/{_realm()['realm']}" == DEMO_ISSUER


def test_engineers_have_different_assignments_to_demo_customers() -> None:
    references = {customer.reference for customer in CUSTOMERS}
    assignments = [set(engineer.customer_references) for engineer in ENGINEERS]

    assert all(assigned and assigned <= references for assigned in assignments)
    assert len({frozenset(assigned) for assigned in assignments}) == len(ENGINEERS)


def test_demo_client_requires_pkce_and_only_the_code_flow() -> None:
    (client,) = _realm()["clients"]

    assert client["publicClient"] is False
    assert client["attributes"]["pkce.code.challenge.method"] == "S256"
    assert client["standardFlowEnabled"] is True
    assert not client["implicitFlowEnabled"]
    assert not client["directAccessGrantsEnabled"]
    assert client["redirectUris"] == ["http://localhost:5173/api/auth/callback"]


def test_demo_client_registers_the_example_logout_redirect() -> None:
    (client,) = _realm()["clients"]
    env_example = (Path(__file__).parents[1] / ".env.example").read_text()

    registered = client["attributes"]["post.logout.redirect.uris"]
    assert f"OIDC_POST_LOGOUT_REDIRECT_URI={registered}\n" in env_example
    assert "OIDC_REDIRECT_URI=http://localhost:5173/api/auth/callback\n" in env_example


def test_seed_file_loads_independently_of_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert load_seed_data() == (CUSTOMERS, ENGINEERS)


def test_seed_file_preserves_the_demo_assignments() -> None:
    assert {customer.reference: customer.name for customer in CUSTOMERS} == {
        "CUST-1001": "Example Analytics Ltd",
        "CUST-1002": "Brightline Retail Co.",
        "CUST-1003": "Harbor Logistics Inc.",
    }
    assert {engineer.username: engineer.customer_references for engineer in ENGINEERS} == {
        "alice": ("CUST-1001", "CUST-1002"),
        "ben": ("CUST-1003",),
    }
    assert {engineer.username: engineer.demo_operator for engineer in ENGINEERS} == {
        "alice": True,
        "ben": False,
    }


def test_load_rejects_an_assignment_to_an_unknown_customer(tmp_path: Path) -> None:
    data = json.loads(SEED_FILE.read_text())
    data["engineers"][0]["customer_references"].append("CUST-9999")
    path = tmp_path / "demo_engineers.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="CUST-9999"):
        load_seed_data(path)


@pytest.mark.parametrize(
    ("section", "message"),
    [
        (None, "seed file"),
        ("customers", "customer 'CUST-1001'"),
        ("engineers", "engineer 'alice'"),
    ],
)
def test_load_rejects_unexpected_fields(tmp_path: Path, section: str | None, message: str) -> None:
    data = json.loads(SEED_FILE.read_text())
    (data if section is None else data[section][0])["typo_field"] = "x"
    path = tmp_path / "demo_engineers.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=f"Unexpected fields in {message}.*typo_field"):
        load_seed_data(path)


def test_load_allows_notes_on_records(tmp_path: Path) -> None:
    data = json.loads(SEED_FILE.read_text())
    data["customers"][0]["note"] = "Used by the README's customer access steps."
    path = tmp_path / "demo_engineers.json"
    path.write_text(json.dumps(data))

    assert load_seed_data(path) == (CUSTOMERS, ENGINEERS)


@pytest.mark.parametrize("identity", ["subject", "username"])
def test_load_rejects_duplicate_engineer_identities(tmp_path: Path, identity: str) -> None:
    data = json.loads(SEED_FILE.read_text())
    alice, ben = data["engineers"]
    ben[identity] = alice[identity]
    path = tmp_path / "demo_engineers.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=f"Duplicate engineer {identity}: '{alice[identity]}'"):
        load_seed_data(path)


@pytest.mark.parametrize(
    ("field", "field_value", "message"),
    [
        ("customer_references", "CUST-1001", "must be list, not str"),
        ("customer_references", ["CUST-1001", 1002], "must list strings, not int"),
        ("email", None, "must be str, not null"),
        ("demo_operator", "true", "must be bool, not str"),
    ],
)
def test_load_rejects_engineer_values_of_the_wrong_type(
    tmp_path: Path, field: str, field_value: object, message: str
) -> None:
    data = json.loads(SEED_FILE.read_text())
    data["engineers"][0][field] = field_value
    path = tmp_path / "demo_engineers.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match=f"Field '{field}' in engineer 'alice' {message}"):
        load_seed_data(path)


def _customer_references(username: str) -> set[str]:
    (engineer,) = (engineer for engineer in ENGINEERS if engineer.username == username)
    synthetic = {
        reference
        for access in DATASET.engineer_access
        if access.username == username
        for reference in access.customer_references
    }
    return set(engineer.customer_references) | synthetic


def test_isolation_investigations_belong_to_an_assigned_and_an_unassigned_customer() -> None:
    (operator,) = (engineer for engineer in ENGINEERS if engineer.demo_operator)
    authorized, restricted = ISOLATION_AUTHORIZED_INVESTIGATION, ISOLATION_RESTRICTED_INVESTIGATION

    assert authorized.created_by == operator.username
    assert authorized.customer_reference in _customer_references(operator.username)
    # Neither seed script ever assigns the restricted customer to the demo operator.
    assert restricted.created_by != operator.username
    assert restricted.customer_reference not in _customer_references(operator.username)
    assert restricted.customer_reference in _customer_references(restricted.created_by)
    assert authorized.id != restricted.id


def _frontend_investigation(name: str) -> dict[str, str]:
    block = re.search(rf"\b{name}: \{{(.*?)\}}", SCENARIOS_PATH.read_text(), re.DOTALL)
    assert block is not None, f"{name} is not defined in {SCENARIOS_PATH}"
    return dict(re.findall(r'(\w+): "([^"]*)"', block.group(1)))


@pytest.mark.parametrize(
    ("name", "prepared"),
    [
        ("authorized", ISOLATION_AUTHORIZED_INVESTIGATION),
        ("restricted", ISOLATION_RESTRICTED_INVESTIGATION),
    ],
)
def test_frontend_requests_the_seeded_isolation_investigations(
    name: str, prepared: PreparedInvestigation
) -> None:
    names = {customer.reference: customer.name for customer in CUSTOMERS}

    assert _frontend_investigation(name) == {
        "id": str(prepared.id),
        "customerReference": prepared.customer_reference,
        "customerName": names[prepared.customer_reference],
    }
