import datetime
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import audit_dependencies
import pytest
from audit_dependencies import (
    NPM_ADVISORY_ID,
    NPM_AUDIT_EXCEPTIONS_PATH,
    PIP_AUDIT_EXCEPTIONS_PATH,
    PYTHON_ADVISORY_ID,
    AuditError,
    InvalidExceptionsError,
    NpmAdvisory,
    PythonFinding,
    VulnerabilityException,
    apply_exceptions,
    failing_npm_advisories,
    locked_python_packages,
    parse_exceptions,
    parse_npm_audit_report,
    parse_pip_audit_report,
    pip_audit_command,
    run_npm_audit,
    run_pip_audit,
)

TODAY = datetime.date(2026, 12, 5)
GHSA_A = "GHSA-2222-3333-4444"
GHSA_B = "GHSA-cfgh-jmpq-rvwx"
GHSA_C = "GHSA-5678-9cfg-hjmp"

# Exceptions


def test_parse_exceptions_ignores_comments_and_blank_lines() -> None:
    text = f"""
# A comment
{GHSA_A} 2027-01-31 Only reachable through an API we never call.

  PYSEC-2026-1   2026-12-05   Accepted until upstream releases a fix.
"""

    assert parse_exceptions(text, TODAY, PYTHON_ADVISORY_ID) == [
        VulnerabilityException(
            GHSA_A, datetime.date(2027, 1, 31), "Only reachable through an API we never call."
        ),
        VulnerabilityException(
            "PYSEC-2026-1", datetime.date(2026, 12, 5), "Accepted until upstream releases a fix."
        ),
    ]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (f"{GHSA_A} 2027-01-31", "expected"),
        (GHSA_A, "expected"),
        (f"{GHSA_A} 31/01/2027 Justified.", "not YYYY-MM-DD"),
        (f"{GHSA_A} 20270131 Justified.", "not YYYY-MM-DD"),
        (f"{GHSA_A} 2027-W05-1 Justified.", "not YYYY-MM-DD"),
        (f"{GHSA_A} 2027-1-31 Justified.", "not YYYY-MM-DD"),
        (f"{GHSA_A} 2027-02-30 Justified.", "not YYYY-MM-DD"),
        (f"{GHSA_A} 2026-12-04 Justified.", "expired on 2026-12-04"),
        (f"{GHSA_A} 2027-03-06 Justified.", "more than 90 days ahead"),
        ("urllib3 2027-01-31 Justified.", "not a supported advisory ID"),
        ("ghsa-2222-3333-4444 2027-01-31 Justified.", "not a supported advisory ID"),
        ("GHSA-aaaa-bbbb-cccc 2027-01-31 Justified.", "not a supported advisory ID"),
        ("CVE-2026-123 2027-01-31 Justified.", "not a supported advisory ID"),
    ],
)
def test_parse_exceptions_rejects_invalid_lines(line: str, message: str) -> None:
    with pytest.raises(InvalidExceptionsError, match=f"line 2: .*{message}"):
        parse_exceptions(f"# header\n{line}\n", TODAY, PYTHON_ADVISORY_ID)


@pytest.mark.parametrize("vulnerability_id", [GHSA_A, "PYSEC-2021-108", "CVE-2021-33503"])
def test_python_exceptions_accept_pip_audit_id_formats(vulnerability_id: str) -> None:
    [exception] = parse_exceptions(
        f"{vulnerability_id} 2027-01-31 Justified.", TODAY, PYTHON_ADVISORY_ID
    )

    assert exception.vulnerability_id == vulnerability_id


@pytest.mark.parametrize("vulnerability_id", ["PYSEC-2021-108", "CVE-2021-33503", "1096302"])
def test_npm_exceptions_accept_only_ghsa_ids(vulnerability_id: str) -> None:
    with pytest.raises(InvalidExceptionsError, match="not a supported advisory ID"):
        parse_exceptions(f"{vulnerability_id} 2027-01-31 Justified.", TODAY, NPM_ADVISORY_ID)


def test_parse_exceptions_accepts_review_date_at_limit() -> None:
    [exception] = parse_exceptions("CVE-2026-1234 2027-03-05 Justified.", TODAY, PYTHON_ADVISORY_ID)

    assert exception.review_by == datetime.date(2027, 3, 5)


def test_parse_exceptions_rejects_duplicate_ids() -> None:
    text = "CVE-2026-1234 2027-01-01 First.\nCVE-2026-1234 2027-01-02 Second.\n"

    with pytest.raises(
        InvalidExceptionsError, match="line 2: duplicate exception for CVE-2026-1234"
    ):
        parse_exceptions(text, TODAY, PYTHON_ADVISORY_ID)


@pytest.mark.parametrize(
    ("path", "id_pattern"),
    [(PIP_AUDIT_EXCEPTIONS_PATH, PYTHON_ADVISORY_ID), (NPM_AUDIT_EXCEPTIONS_PATH, NPM_ADVISORY_ID)],
)
def test_committed_exceptions_files_are_valid(path: Path, id_pattern: re.Pattern[str]) -> None:
    parse_exceptions(path.read_text(encoding="utf-8"), datetime.date.today(), id_pattern)


def test_apply_exceptions_matches_aliases_and_reports_which_exception_matched() -> None:
    covered = PythonFinding("urllib3", "1.26.4", "PYSEC-2021-108", (GHSA_A, "CVE-2021-33503"))
    other_version = PythonFinding("urllib3", "1.26.5", "PYSEC-2023-1", ())
    exception = VulnerabilityException("CVE-2021-33503", TODAY, "Justified.")

    excepted, remaining = apply_exceptions([covered, other_version], [exception])

    assert excepted == [(covered, exception)]
    assert remaining == [other_version]


def test_report_exceptions_names_package_version_advisory_and_justification(
    capsys: pytest.CaptureFixture[str],
) -> None:
    finding = PythonFinding("urllib3", "1.26.4", "PYSEC-2021-108", (GHSA_A,))
    used = VulnerabilityException(GHSA_A, TODAY, "Not reachable.")
    unused = VulnerabilityException(GHSA_B, TODAY, "Stale.")

    audit_dependencies._report_exceptions([(finding, used)], [used, unused])

    assert capsys.readouterr().out.splitlines() == [
        f"excepted: urllib3 1.26.4 PYSEC-2021-108 (aliases: {GHSA_A}), by exception {GHSA_A} "
        "until 2026-12-05: Not reachable.",
        f"note: exception {GHSA_B} matched no finding",
    ]


# Python


def test_locked_python_packages_includes_platform_specific_packages() -> None:
    lock = """
version = 1

[[package]]
name = "agentic-technical-intelligence"
version = "0.1.0"
source = { editable = "." }

[[package]]
name = "pywin32"
version = "311"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "Typing_Extensions"
version = "4.15.0"
source = { registry = "https://pypi.org/simple" }
"""

    assert locked_python_packages(lock) == {("pywin32", "311"), ("typing-extensions", "4.15.0")}


def test_locked_python_packages_rejects_packages_outside_an_index() -> None:
    lock = """
[[package]]
name = "forked"
version = "1.0.0"
source = { git = "https://example.com/forked.git" }
"""

    with pytest.raises(AuditError, match="forked comes from .* cannot be audited"):
        locked_python_packages(lock)


def test_committed_lockfile_packages_include_platform_specific_dependencies() -> None:
    packages = locked_python_packages(
        (audit_dependencies.REPOSITORY_DIR / "uv.lock").read_text(encoding="utf-8")
    )

    assert {"colorama", "pywin32", "tzdata"} <= {name for name, _ in packages}


def _pip_report(*dependencies: dict[str, Any]) -> str:
    return json.dumps({"dependencies": list(dependencies), "fixes": []})


def test_parse_pip_audit_report_returns_distinct_findings() -> None:
    vulnerability = {"id": "PYSEC-2021-108", "fix_versions": ["1.26.5"], "aliases": [GHSA_A]}
    report = _pip_report(
        {"name": "urllib3", "version": "1.26.4", "vulns": [vulnerability, vulnerability]},
        {"name": "PyWin32", "version": "311", "vulns": []},
    )

    findings = parse_pip_audit_report(report, {("urllib3", "1.26.4"), ("pywin32", "311")})

    assert findings == [PythonFinding("urllib3", "1.26.4", "PYSEC-2021-108", (GHSA_A,))]


@pytest.mark.parametrize(
    ("report", "message"),
    [
        (
            _pip_report(
                {"name": "urllib3", "version": "1.26.4", "vulns": []},
                {"name": "pywin32", "skip_reason": "marker does not match"},
            ),
            r"missing: \[\('pywin32', '311'\)\]",
        ),
        (_pip_report({"name": "urllib3", "version": "1.26.4", "vulns": []}), "missing"),
        (
            _pip_report(
                {"name": "urllib3", "version": "1.26.4", "vulns": []},
                {"name": "pywin32", "version": "311", "vulns": []},
                {"name": "requests", "version": "2.0.0", "vulns": []},
            ),
            r"unexpected: \[\('requests', '2.0.0'\)\]",
        ),
        ("not json", "invalid report"),
        (json.dumps({"fixes": []}), "invalid report"),
        (_pip_report({"name": "urllib3", "vulns": []}), "invalid report"),
    ],
)
def test_parse_pip_audit_report_rejects_incomplete_or_invalid_reports(
    report: str, message: str
) -> None:
    with pytest.raises(AuditError, match=message):
        parse_pip_audit_report(report, {("urllib3", "1.26.4"), ("pywin32", "311")})


@pytest.mark.parametrize(
    ("dependency", "message"),
    [
        ({"name": "urllib3", "version": "1.26.4"}, "invalid report"),
        ({"name": "urllib3", "version": "1.26.4", "vulns": None}, "no vulnerability list"),
        ({"name": "urllib3", "version": "1.26.4", "vulns": {}}, "no vulnerability list"),
        (
            {"name": "urllib3", "version": "1.26.4", "vulns": [{"id": "BUG-1", "aliases": []}]},
            "invalid ID 'BUG-1' for urllib3",
        ),
        (
            {"name": "urllib3", "version": "1.26.4", "vulns": [{"id": 108, "aliases": []}]},
            "invalid ID 108",
        ),
        (
            {"name": "urllib3", "version": "1.26.4", "vulns": [{"id": "PYSEC-2021-108"}]},
            "invalid report",
        ),
        (
            {
                "name": "urllib3",
                "version": "1.26.4",
                "vulns": [{"id": "PYSEC-2021-108", "aliases": "CVE-2021-33503"}],
            },
            "invalid aliases 'CVE-2021-33503'",
        ),
        (
            {
                "name": "urllib3",
                "version": "1.26.4",
                "vulns": [{"id": "PYSEC-2021-108", "aliases": [None]}],
            },
            r"invalid aliases \[None\]",
        ),
    ],
)
def test_parse_pip_audit_report_requires_valid_vulnerability_lists(
    dependency: dict[str, Any], message: str
) -> None:
    with pytest.raises(AuditError, match=message):
        parse_pip_audit_report(_pip_report(dependency), {("urllib3", "1.26.4")})


def test_pip_audit_command_audits_exact_pins_without_markers_or_ignores() -> None:
    command = pip_audit_command(Path("requirements.txt"), Path("report.json"))

    assert command == [
        "pip-audit",
        "--strict",
        "--disable-pip",
        "--no-deps",
        "--progress-spinner",
        "off",
        "--format",
        "json",
        "--output",
        "report.json",
        "--requirement",
        "requirements.txt",
    ]


def _fake_pip_audit(
    monkeypatch: pytest.MonkeyPatch, returncode: int, report: str | None
) -> list[str]:
    requirements: list[str] = []

    def run(command: list[str]) -> subprocess.CompletedProcess[str]:
        requirements.append(Path(command[-1]).read_text(encoding="utf-8"))
        if report is not None:
            Path(command[command.index("--output") + 1]).write_text(report, encoding="utf-8")
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(audit_dependencies.subprocess, "run", run)
    return requirements


def test_run_pip_audit_pins_every_package_without_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    requirements = _fake_pip_audit(
        monkeypatch, 0, _pip_report({"name": "pywin32", "version": "311", "vulns": []})
    )

    assert run_pip_audit({("pywin32", "311")}) == []
    assert requirements == ["pywin32==311\n"]


@pytest.mark.parametrize(
    ("returncode", "vulns", "message"),
    [
        (1, [], "exited with status 1 but reported 0"),
        (2, [], "exited with status 2"),
        (0, [{"id": "PYSEC-2021-108", "aliases": []}], "exited with status 0 but reported 1"),
    ],
)
def test_run_pip_audit_rejects_exit_status_that_contradicts_report(
    monkeypatch: pytest.MonkeyPatch, returncode: int, vulns: list[dict[str, Any]], message: str
) -> None:
    _fake_pip_audit(
        monkeypatch, returncode, _pip_report({"name": "pywin32", "version": "311", "vulns": vulns})
    )

    with pytest.raises(AuditError, match=message):
        run_pip_audit({("pywin32", "311")})


def test_run_pip_audit_fails_without_report(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_pip_audit(monkeypatch, 1, None)

    with pytest.raises(AuditError, match="status 1 and no report"):
        run_pip_audit({("pywin32", "311")})


# npm


def _via(package: str, advisory_id: str, severity: str) -> dict[str, object]:
    return {
        "source": 1096302,
        "name": package,
        "dependency": package,
        "title": f"{package} is vulnerable",
        "url": f"https://github.com/advisories/{advisory_id}",
        "severity": severity,
        "range": "<2.0.0",
    }


def _advisory(package: str, advisory_id: str, severity: str) -> NpmAdvisory:
    return NpmAdvisory(
        advisory_id,
        package,
        severity,
        f"{package} is vulnerable",
        f"https://github.com/advisories/{advisory_id}",
        "<2.0.0",
    )


def _entry(name: str, severity: str, via: list[Any]) -> dict[str, Any]:
    return {"name": name, "severity": severity, "via": via, "effects": [], "range": "*"}


def _npm_report(vulnerabilities: dict[str, Any], dependencies: int = 10) -> dict[str, Any]:
    counts = {severity: 0 for severity in ("info", "low", "moderate", "high", "critical")}
    for vulnerability in vulnerabilities.values():
        counts[vulnerability["severity"]] += 1
    counts["total"] = len(vulnerabilities)
    return {
        "auditReportVersion": 2,
        "vulnerabilities": vulnerabilities,
        "metadata": {"vulnerabilities": counts, "dependencies": {"total": dependencies}},
    }


VULNERABLE_REPORT = _npm_report(
    {
        "eslint": _entry("eslint", "moderate", ["minimatch"]),
        "minimatch": _entry(
            "minimatch",
            "moderate",
            [_via("minimatch", GHSA_C, "moderate"), _via("minimatch", GHSA_C, "moderate")],
        ),
        "cross-spawn": _entry(
            "cross-spawn",
            "critical",
            [_via("cross-spawn", GHSA_B, "critical"), _via("cross-spawn", GHSA_A, "low")],
        ),
    }
)


def test_parse_npm_audit_report_returns_each_advisory_once() -> None:
    assert parse_npm_audit_report(json.dumps(VULNERABLE_REPORT), 10) == [
        _advisory("cross-spawn", GHSA_A, "low"),
        _advisory("cross-spawn", GHSA_B, "critical"),
        _advisory("minimatch", GHSA_C, "moderate"),
    ]


def test_parse_npm_audit_report_accepts_clean_report() -> None:
    assert parse_npm_audit_report(json.dumps(_npm_report({})), 10) == []


def _with(report: dict[str, Any], path: tuple[str, ...], value: Any) -> str:
    copy = json.loads(json.dumps(report))
    target = copy
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return json.dumps(copy)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("npm ERR! network", "did not return JSON"),
        ('{"error": {"code": "ENOTFOUND", "summary": "offline"}}', "ENOTFOUND"),
        ('{"auditReportVersion": 1, "advisories": {}}', "unexpected npm audit report"),
        (json.dumps({"auditReportVersion": 2, "vulnerabilities": {}}), "unexpected structure"),
        (_with(VULNERABLE_REPORT, ("vulnerabilities",), []), "unexpected structure"),
        (
            _with(VULNERABLE_REPORT, ("vulnerabilities", "eslint", "via"), ["glob"]),
            "refers 'eslint' to unknown 'glob'",
        ),
        (_with(VULNERABLE_REPORT, ("vulnerabilities", "eslint", "via"), []), "no cause"),
        (_with(VULNERABLE_REPORT, ("vulnerabilities", "eslint", "via"), "minimatch"), "no cause"),
        (_with(VULNERABLE_REPORT, ("vulnerabilities", "eslint", "via"), [None]), "unknown None"),
        (_with(VULNERABLE_REPORT, ("vulnerabilities", "eslint", "name"), "x"), "invalid entry"),
        (
            _with(VULNERABLE_REPORT, ("vulnerabilities", "eslint", "severity"), "severe"),
            "invalid entry",
        ),
        (
            _with(
                VULNERABLE_REPORT,
                ("vulnerabilities", "minimatch", "via"),
                [_via("minimatch", GHSA_C, "severe")],
            ),
            "unknown npm audit severity 'severe'",
        ),
        (
            _with(
                VULNERABLE_REPORT,
                ("vulnerabilities", "minimatch", "via"),
                [{**_via("minimatch", GHSA_C, "high"), "url": "https://example.com/" + GHSA_C}],
            ),
            "no GitHub advisory URL",
        ),
        (
            _with(
                VULNERABLE_REPORT,
                ("vulnerabilities", "minimatch", "via"),
                [{**_via("minimatch", GHSA_C, "high"), "url": None}],
            ),
            "no GitHub advisory URL",
        ),
        (
            _with(
                VULNERABLE_REPORT,
                ("vulnerabilities", "minimatch", "via"),
                [
                    {
                        key: value
                        for key, value in _via("minimatch", GHSA_C, "high").items()
                        if key != "title"
                    }
                ],
            ),
            "unexpected structure",
        ),
        (_with(VULNERABLE_REPORT, ("metadata", "vulnerabilities", "critical"), 0), "do not match"),
        (_with(_npm_report({}), ("metadata", "vulnerabilities", "total"), 1), "do not match"),
        (_with(VULNERABLE_REPORT, ("metadata", "dependencies", "total"), 9), "covered 9 packages"),
    ],
)
def test_parse_npm_audit_report_rejects_invalid_reports(text: str, message: str) -> None:
    with pytest.raises(AuditError, match=message):
        parse_npm_audit_report(text, 10)


@pytest.mark.parametrize(
    ("path", "severity", "message"),
    [
        (("cross-spawn",), "high", "gives 'cross-spawn' severity 'high', but .* 'critical'"),
        (("eslint",), "high", "gives 'eslint' severity 'high', but .*'moderate'"),
        (("eslint",), "low", "gives 'eslint' severity 'low', but .*'moderate'"),
    ],
)
def test_parse_npm_audit_report_rejects_contradictory_severities(
    path: tuple[str, ...], severity: str, message: str
) -> None:
    report = _with(VULNERABLE_REPORT, ("vulnerabilities", *path, "severity"), severity)

    with pytest.raises(AuditError, match=message):
        parse_npm_audit_report(report, 10)


def test_parse_npm_audit_report_rejects_high_severity_backed_only_by_low_advisory() -> None:
    report = _npm_report({"a": _entry("a", "high", [_via("a", GHSA_A, "low")])})

    with pytest.raises(AuditError, match=r"gives 'a' severity 'high', but .* \['low'\]"):
        parse_npm_audit_report(json.dumps(report), 10)


def test_parse_npm_audit_report_accepts_parent_of_another_vulnerable_version() -> None:
    # The parent depends on a version of the child with only the low advisory; another installed
    # version of the child has the high one. npm names the child, not the version, in "via".
    report = _npm_report(
        {
            "parent": _entry("parent", "low", ["child"]),
            "child": _entry(
                "child", "high", [_via("child", GHSA_A, "low"), _via("child", GHSA_B, "high")]
            ),
        }
    )

    assert parse_npm_audit_report(json.dumps(report), 10) == [
        _advisory("child", GHSA_A, "low"),
        _advisory("child", GHSA_B, "high"),
    ]


def test_parse_npm_audit_report_rejects_chains_without_advisories() -> None:
    report = _npm_report(
        {
            "a": _entry("a", "high", ["b"]),
            "b": _entry("b", "high", ["a"]),
            "c": _entry("c", "moderate", [_via("c", GHSA_C, "moderate")]),
        }
    )

    with pytest.raises(AuditError, match="entry 'a' does not resolve to an advisory"):
        parse_npm_audit_report(json.dumps(report), 10)


def test_parse_npm_audit_report_accepts_cycles_that_reach_an_advisory() -> None:
    report = _npm_report(
        {
            "a": _entry("a", "high", ["b"]),
            "b": _entry("b", "high", ["a", "c"]),
            "c": _entry("c", "high", ["b", _via("c", GHSA_C, "high")]),
        }
    )

    assert parse_npm_audit_report(json.dumps(report), 10) == [_advisory("c", GHSA_C, "high")]


def test_failing_npm_advisories_applies_threshold() -> None:
    advisories = [
        _advisory("a", GHSA_A, "info"),
        _advisory("a", GHSA_B, "low"),
        _advisory("b", GHSA_C, "moderate"),
        _advisory("c", "GHSA-2222-2222-2222", "high"),
        _advisory("d", "GHSA-3333-3333-3333", "critical"),
    ]

    assert failing_npm_advisories(advisories) == advisories[2:]


def test_npm_exceptions_match_only_the_canonical_ghsa_id() -> None:
    advisory = _advisory("minimatch", GHSA_C, "high")
    by_source = VulnerabilityException("1096302", TODAY, "Justified.")
    by_id = VulnerabilityException(GHSA_C, TODAY, "Justified.")

    assert apply_exceptions([advisory], [by_source]) == ([], [advisory])
    assert apply_exceptions([advisory], [by_id]) == ([(advisory, by_id)], [])


ONLINE_LOG = (
    "npm http fetch POST 200 https://registry.npmjs.org/-/npm/v1/security/advisories/bulk 235ms\n"
)


def _fake_npm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, returncode: int, report: str, stderr: str
) -> list[tuple[str, ...]]:
    packages = {"": {}, **{f"node_modules/p{index}": {} for index in range(10)}}
    (tmp_path / "package-lock.json").write_text(json.dumps({"packages": packages}))
    monkeypatch.setattr(audit_dependencies, "FRONTEND_DIR", tmp_path)
    commands: list[tuple[str, ...]] = []

    def run(command: tuple[str, ...], **_: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, returncode, report, stderr)

    monkeypatch.setattr(audit_dependencies.subprocess, "run", run)
    return commands


def test_run_npm_audit_forces_online_audit_of_every_dependency_type(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands = _fake_npm(monkeypatch, tmp_path, 0, json.dumps(_npm_report({})), ONLINE_LOG)

    assert run_npm_audit() == []
    [command] = commands
    for option in (
        "--package-lock-only",
        "--offline=false",
        "--prefer-offline=false",
        "--include=prod",
        "--include=dev",
        "--include=optional",
        "--include=peer",
        "--audit-level=info",
        "--loglevel=http",
    ):
        assert option in command


def test_run_npm_audit_returns_advisories_when_npm_reports_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_npm(monkeypatch, tmp_path, 1, json.dumps(VULNERABLE_REPORT), ONLINE_LOG)

    assert len(run_npm_audit()) == 3


@pytest.mark.parametrize(
    ("returncode", "report", "stderr", "message"),
    [
        (0, json.dumps(_npm_report({})), "", "did not query"),
        (
            0,
            json.dumps(_npm_report({})),
            "npm http fetch POST 500 https://registry.npmjs.org/-/npm/v1/security/advisories/bulk",
            "did not query",
        ),
        (1, json.dumps(_npm_report({})), ONLINE_LOG, "exited with status 1 but reported 0"),
        (1, "", ONLINE_LOG, "did not return JSON"),
        (0, json.dumps(VULNERABLE_REPORT), ONLINE_LOG, "exited with status 0 but reported 3"),
        (2, json.dumps(VULNERABLE_REPORT), ONLINE_LOG, "exited with status 2"),
    ],
)
def test_run_npm_audit_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    returncode: int,
    report: str,
    stderr: str,
    message: str,
) -> None:
    _fake_npm(monkeypatch, tmp_path, returncode, report, stderr)

    with pytest.raises(AuditError, match=message):
        run_npm_audit()
