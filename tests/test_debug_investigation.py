import sys

import pytest
from debug_investigation import DebugCleanupRefusedError, main


def test_refused_cleanup_exits_with_code_1(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(session_factory: object) -> int:
        raise DebugCleanupRefusedError("Refusing to delete customer.")

    monkeypatch.setattr(sys, "argv", ["debug_investigation.py", "--cleanup"])
    monkeypatch.setattr("debug_investigation.get_engine", lambda: None)
    monkeypatch.setattr("debug_investigation.enforce_local_database", lambda engine: None)
    monkeypatch.setattr("debug_investigation.get_session_factory", lambda: None)
    monkeypatch.setattr("debug_investigation.delete_debug_data", refuse)

    assert main() == 1
