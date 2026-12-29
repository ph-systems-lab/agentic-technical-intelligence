"""Checks that the shared PyCharm and VS Code debug configurations stay in step."""

import json
import shlex
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

from agentic_technical_intelligence.investigations.limits import MAX_DURATION_ENV_VAR
from agentic_technical_intelligence.worker.main import DEBUG_LEASE_ENV_VAR

ROOT = Path(__file__).resolve().parents[1]
VSCODE_LAUNCH = ROOT / ".vscode" / "launch.json"
PYCHARM_CONFIGURATIONS = ROOT / ".idea" / "runConfigurations"

# Configuration name: (module, arguments).
EXPECTED_TARGETS = {
    "Worker (debug)": ("agentic_technical_intelligence.worker", []),
    "API (debug)": (
        "uvicorn",
        ["agentic_technical_intelligence.api.main:app", "--host", "127.0.0.1", "--port", "8000"],
    ),
}


def _vscode_configurations() -> dict[str, dict]:
    launch = json.loads(VSCODE_LAUNCH.read_text())
    return {configuration["name"]: configuration for configuration in launch["configurations"]}


def _pycharm_configurations() -> dict[str, ElementTree.Element]:
    configurations = {}
    for path in PYCHARM_CONFIGURATIONS.glob("*.xml"):
        configuration = ElementTree.parse(path).getroot().find("configuration")
        assert configuration is not None, path
        configurations[configuration.get("name", "")] = configuration
    return configurations


def _pycharm_option(configuration: ElementTree.Element, name: str) -> str:
    option = configuration.find(f"option[@name='{name}']")
    assert option is not None, name
    return option.get("value", "")


def _pycharm_env(configuration: ElementTree.Element) -> dict[str, str]:
    return {env.get("name", ""): env.get("value", "") for env in configuration.iter("env")}


def test_both_ides_define_the_same_configurations() -> None:
    assert set(_vscode_configurations()) == set(EXPECTED_TARGETS)
    assert set(_pycharm_configurations()) == set(EXPECTED_TARGETS)


@pytest.mark.parametrize("name", EXPECTED_TARGETS)
def test_both_ides_launch_the_same_target_with_the_same_settings(name: str) -> None:
    module, arguments = EXPECTED_TARGETS[name]
    vscode = _vscode_configurations()[name]
    pycharm = _pycharm_configurations()[name]

    assert (vscode["module"], vscode.get("args", [])) == (module, arguments)
    assert _pycharm_option(pycharm, "MODULE_MODE") == "true"
    assert _pycharm_option(pycharm, "SCRIPT_NAME") == module
    assert shlex.split(_pycharm_option(pycharm, "PARAMETERS")) == arguments

    assert vscode["envFile"] == "${workspaceFolder}/.env"
    assert _pycharm_option(pycharm, "ENV_FILES") == "$PROJECT_DIR$/.env"
    assert vscode["env"] == _pycharm_env(pycharm)


def test_only_the_worker_uses_debug_allowances() -> None:
    worker_env = _vscode_configurations()["Worker (debug)"]["env"]
    api_env = _vscode_configurations()["API (debug)"]["env"]

    assert float(worker_env[DEBUG_LEASE_ENV_VAR]) == 1800
    assert float(worker_env[MAX_DURATION_ENV_VAR]) == 3600
    assert DEBUG_LEASE_ENV_VAR not in api_env


def test_debug_lease_is_not_in_the_environment_template() -> None:
    assert DEBUG_LEASE_ENV_VAR not in (ROOT / ".env.example").read_text()
