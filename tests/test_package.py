from importlib.metadata import version

import agentic_technical_intelligence


def test_package_is_installed_and_importable() -> None:
    assert agentic_technical_intelligence.__name__ == "agentic_technical_intelligence"
    assert version("agentic-technical-intelligence") == "0.1.0"
