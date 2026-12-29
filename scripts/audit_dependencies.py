"""Audit the locked Python and frontend dependencies for known vulnerabilities.

``python`` audits every third-party package/version pair in ``uv.lock`` with pip-audit,
including the development and evaluation groups and packages that are only installed on other
platforms. Nothing is installed. The check fails on any known vulnerability without an approved
exception, and on any locked package that pip-audit did not audit.

``npm`` runs an online ``npm audit`` of ``frontend/package-lock.json``, covering direct and
transitive dependencies of every type, including development dependencies. Every advisory is
reported; those of ``moderate`` severity or higher fail the check unless excepted. The check also
fails if npm did not query the registry's advisory service or returned a report that does not
validate.

Each ecosystem has its own exceptions file, ``scripts/pip_audit_exceptions.txt`` and
``scripts/npm_audit_exceptions.txt``. Every finding an exception suppresses is reported with the
exception's justification; a malformed or expired exception fails the check.

Usage::

    uv run python scripts/audit_dependencies.py {python,npm}
"""

import argparse
import datetime
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).parent
REPOSITORY_DIR = SCRIPTS_DIR.parent
FRONTEND_DIR = REPOSITORY_DIR / "frontend"
PIP_AUDIT_EXCEPTIONS_PATH = SCRIPTS_DIR / "pip_audit_exceptions.txt"
NPM_AUDIT_EXCEPTIONS_PATH = SCRIPTS_DIR / "npm_audit_exceptions.txt"
MAX_REVIEW_INTERVAL = datetime.timedelta(days=90)

_GHSA_ID = r"GHSA(?:-[23456789cfghjmpqrvwx]{4}){3}"
PYTHON_ADVISORY_ID = re.compile(rf"{_GHSA_ID}|PYSEC-\d{{4}}-\d+|CVE-\d{{4}}-\d{{4,}}")
NPM_ADVISORY_ID = re.compile(_GHSA_ID)
NPM_ADVISORY_URL = re.compile(rf"https://github\.com/advisories/({_GHSA_ID})")
_REVIEW_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

# npm severities from lowest to highest; advisories at or above the threshold fail the check.
NPM_SEVERITIES = ("info", "low", "moderate", "high", "critical")
NPM_FAILURE_THRESHOLD = "moderate"

# Command-line settings override any npm configuration that would weaken the audit, such as
# offline mode or omitted dependency types. With --audit-level=info, npm exits 1 exactly when it
# reports a vulnerability. The http log level shows whether the advisory service was queried.
NPM_AUDIT_COMMAND = (
    "npm",
    "audit",
    "--json",
    "--package-lock-only",
    "--offline=false",
    "--prefer-offline=false",
    "--include=prod",
    "--include=dev",
    "--include=optional",
    "--include=peer",
    "--audit-level=info",
    "--loglevel=http",
)
_NPM_ADVISORY_QUERY = re.compile(
    r"^npm http fetch POST 200 \S+/-/npm/v1/security/advisories/bulk\b", re.MULTILINE
)


class AuditError(Exception):
    """Raised when an audit cannot be completed or its results cannot be trusted."""


class InvalidExceptionsError(ValueError):
    """Raised when the exceptions file has a malformed or expired entry."""


@dataclass(frozen=True)
class VulnerabilityException:
    """An approved, justified exception to the vulnerability check."""

    vulnerability_id: str
    review_by: datetime.date
    justification: str


@dataclass(frozen=True)
class PythonFinding:
    """A known vulnerability that pip-audit reports for one locked package version."""

    package: str
    version: str
    vulnerability_id: str
    aliases: tuple[str, ...]

    @property
    def identifiers(self) -> frozenset[str]:
        """The vulnerability ID and its aliases, any of which an exception may name."""
        return frozenset((self.vulnerability_id, *self.aliases))

    def describe(self) -> str:
        """Return a one-line description for the audit output."""
        aliases = f" (aliases: {', '.join(self.aliases)})" if self.aliases else ""
        return f"{self.package} {self.version} {self.vulnerability_id}{aliases}"


@dataclass(frozen=True)
class NpmAdvisory:
    """A security advisory that npm audit reports for one package."""

    advisory_id: str
    package: str
    severity: str
    title: str
    url: str
    affected_range: str

    @property
    def identifiers(self) -> frozenset[str]:
        """The canonical GHSA ID, the only identifier an npm exception may name."""
        return frozenset((self.advisory_id,))

    def describe(self) -> str:
        """Return a one-line description for the audit output."""
        return (
            f"{self.package} {self.affected_range} {self.advisory_id} ({self.severity}) "
            f"{self.title} {self.url}"
        )


def parse_exceptions(
    text: str, today: datetime.date, id_pattern: re.Pattern[str]
) -> list[VulnerabilityException]:
    """Parse and validate an exceptions file.

    Args:
        text: The file contents. Blank lines and lines starting with ``#`` are ignored; every
            other line is ``<vulnerability ID> <review-by date> <justification>``.
        today: The date that review-by dates are checked against.
        id_pattern: The vulnerability IDs that the ecosystem accepts.

    Returns:
        The exceptions, in file order.

    Raises:
        InvalidExceptionsError: If a line is malformed, an ID is not in the ecosystem's format,
            a date is not YYYY-MM-DD, has passed, or is more than 90 days ahead, or an ID
            appears more than once.
    """
    exceptions: list[VulnerabilityException] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        exception = _parse_line(stripped, line_number, id_pattern)
        if exception.review_by < today:
            raise InvalidExceptionsError(
                f"line {line_number}: exception for {exception.vulnerability_id} expired on "
                f"{exception.review_by}; review it or remove it"
            )
        if exception.review_by > today + MAX_REVIEW_INTERVAL:
            raise InvalidExceptionsError(
                f"line {line_number}: review-by date {exception.review_by} for "
                f"{exception.vulnerability_id} is more than {MAX_REVIEW_INTERVAL.days} days ahead"
            )
        if exception.vulnerability_id in seen:
            raise InvalidExceptionsError(
                f"line {line_number}: duplicate exception for {exception.vulnerability_id}"
            )
        seen.add(exception.vulnerability_id)
        exceptions.append(exception)
    return exceptions


def _parse_line(line: str, line_number: int, id_pattern: re.Pattern[str]) -> VulnerabilityException:
    parts = line.split(maxsplit=2)
    if len(parts) < 3:
        raise InvalidExceptionsError(
            f"line {line_number}: expected '<vulnerability ID> <review-by date> <justification>'"
        )
    vulnerability_id, review_by, justification = parts
    if not id_pattern.fullmatch(vulnerability_id):
        raise InvalidExceptionsError(
            f"line {line_number}: {vulnerability_id!r} is not a supported advisory ID"
        )
    try:
        if not _REVIEW_DATE.fullmatch(review_by):
            raise ValueError(review_by)
        review_date = datetime.date.fromisoformat(review_by)
    except ValueError as error:
        raise InvalidExceptionsError(
            f"line {line_number}: review-by date {review_by!r} is not YYYY-MM-DD"
        ) from error
    return VulnerabilityException(vulnerability_id, review_date, justification)


def apply_exceptions[F: (PythonFinding, NpmAdvisory)](
    findings: list[F], exceptions: list[VulnerabilityException]
) -> tuple[list[tuple[F, VulnerabilityException]], list[F]]:
    """Split findings into those an exception covers and those it does not.

    Args:
        findings: The findings to check.
        exceptions: The approved exceptions.

    Returns:
        The excepted findings, each with the exception that matched it, and the other findings.
    """
    by_id = {exception.vulnerability_id: exception for exception in exceptions}
    excepted: list[tuple[F, VulnerabilityException]] = []
    remaining: list[F] = []
    for finding in findings:
        matches = sorted(finding.identifiers & by_id.keys())
        if matches:
            excepted.append((finding, by_id[matches[0]]))
        else:
            remaining.append(finding)
    return excepted, remaining


def canonical_python_name(name: str) -> str:
    """Normalize a Python package name as PEP 503 does."""
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_python_packages(lock_text: str) -> set[tuple[str, str]]:
    """Return every third-party package/version pair in ``uv.lock``, whatever its markers.

    Args:
        lock_text: The contents of ``uv.lock``.

    Returns:
        The canonical package names and versions.

    Raises:
        AuditError: If a third-party package does not come from a package index, so the
            vulnerability service cannot audit it.
    """
    packages: set[tuple[str, str]] = set()
    for package in tomllib.loads(lock_text)["package"]:
        source = package["source"]
        if source in ({"editable": "."}, {"virtual": "."}):
            continue  # The project itself.
        if "registry" not in source:
            raise AuditError(f"{package['name']} comes from {source}, which cannot be audited")
        packages.add((canonical_python_name(package["name"]), package["version"]))
    return packages


def parse_pip_audit_report(text: str, expected: set[tuple[str, str]]) -> list[PythonFinding]:
    """Validate a pip-audit JSON report and extract its findings.

    Args:
        text: The report, from ``pip-audit --format json``.
        expected: The package/version pairs that must all have been audited.

    Returns:
        The distinct findings, sorted by package and vulnerability ID.

    Raises:
        AuditError: If the report is not valid, a package was skipped, or the audited packages
            are not exactly the expected ones.
    """
    try:
        dependencies = json.loads(text)["dependencies"]
        audited_dependencies = [
            dependency for dependency in dependencies if "skip_reason" not in dependency
        ]
        audited = Counter(
            (canonical_python_name(dependency["name"]), dependency["version"])
            for dependency in audited_dependencies
        )
        findings = {
            finding
            for dependency in audited_dependencies
            for finding in _python_findings(dependency)
        }
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise AuditError(f"pip-audit returned an invalid report: {error!r}") from error
    if set(audited) != expected or any(count > 1 for count in audited.values()):
        missing = sorted(expected - set(audited))
        unexpected = sorted(set(audited) - expected)
        raise AuditError(
            f"pip-audit did not audit exactly the locked packages; missing: {missing}, "
            f"unexpected: {unexpected}"
        )
    return sorted(findings, key=lambda finding: (finding.package, finding.vulnerability_id))


def _python_findings(dependency: dict[str, Any]) -> list[PythonFinding]:
    name = canonical_python_name(dependency["name"])
    vulnerabilities = dependency["vulns"]
    if not isinstance(vulnerabilities, list):
        raise AuditError(f"pip-audit report has no vulnerability list for {name}")
    findings: list[PythonFinding] = []
    for vulnerability in vulnerabilities:
        vulnerability_id = vulnerability["id"]
        aliases = vulnerability["aliases"]
        if not isinstance(vulnerability_id, str) or not PYTHON_ADVISORY_ID.fullmatch(
            vulnerability_id
        ):
            raise AuditError(f"pip-audit reports an invalid ID {vulnerability_id!r} for {name}")
        if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
            raise AuditError(f"pip-audit reports invalid aliases {aliases!r} for {name}")
        findings.append(
            PythonFinding(name, dependency["version"], vulnerability_id, tuple(aliases))
        )
    return findings


def pip_audit_command(requirements: Path, report: Path) -> list[str]:
    """Build the pip-audit command for exactly pinned requirements without markers.

    Args:
        requirements: The requirements file, one ``name==version`` per line.
        report: Where pip-audit writes its JSON report.

    Returns:
        The command. Exceptions are applied to the report, not passed to pip-audit, so that
        every suppressed finding can be reported.
    """
    return [
        "pip-audit",
        "--strict",
        "--disable-pip",
        "--no-deps",
        "--progress-spinner",
        "off",
        "--format",
        "json",
        "--output",
        str(report),
        "--requirement",
        str(requirements),
    ]


def run_pip_audit(packages: set[tuple[str, str]]) -> list[PythonFinding]:
    """Audit the package/version pairs with pip-audit.

    Args:
        packages: The canonical package names and versions to audit.

    Returns:
        The findings.

    Raises:
        AuditError: If pip-audit fails, its report does not validate, or its exit status does
            not match the report.
    """
    with tempfile.TemporaryDirectory() as directory:
        requirements = Path(directory) / "requirements.txt"
        report = Path(directory) / "report.json"
        requirements.write_text(
            "".join(f"{name}=={version}\n" for name, version in sorted(packages)),
            encoding="utf-8",
        )
        result = subprocess.run(pip_audit_command(requirements, report))
        if not report.exists():
            raise AuditError(f"pip-audit exited with status {result.returncode} and no report")
        findings = parse_pip_audit_report(report.read_text(encoding="utf-8"), packages)
    # pip-audit exits 1 when it finds a vulnerability, and also on errors.
    if result.returncode != (1 if findings else 0):
        raise AuditError(
            f"pip-audit exited with status {result.returncode} but reported "
            f"{len(findings)} vulnerabilities"
        )
    return findings


def parse_npm_audit_report(text: str, lockfile_packages: int) -> list[NpmAdvisory]:
    """Validate an ``npm audit --json`` report and extract its advisories.

    Packages that are vulnerable only through a dependency are not advisories themselves; each
    advisory is reported once, for the package that it affects directly.

    Args:
        text: The report, in npm's audit report version 2 format.
        lockfile_packages: The number of packages in the lockfile, which the report must cover.

    Returns:
        The distinct advisories, sorted by package and advisory ID.

    Raises:
        AuditError: If the report is not valid JSON, is an npm error, has an unexpected
            structure, refers to a vulnerability or advisory it does not contain, or has
            counts that do not match its contents or the lockfile.
    """
    try:
        report = json.loads(text)
    except json.JSONDecodeError as error:
        raise AuditError(f"npm audit did not return JSON: {error}") from error
    if not isinstance(report, dict) or report.get("auditReportVersion") != 2:
        error = report.get("error") if isinstance(report, dict) else None
        raise AuditError(f"unexpected npm audit report: {error or report!r:.200}")
    try:
        vulnerabilities = report["vulnerabilities"]
        metadata = report["metadata"]
        advisories = _npm_advisories(vulnerabilities)
        _check_npm_counts(vulnerabilities, metadata, lockfile_packages)
    except (KeyError, TypeError, AttributeError) as error:
        raise AuditError(f"npm audit report has an unexpected structure: {error!r}") from error
    return sorted(advisories, key=lambda advisory: (advisory.package, advisory.advisory_id))


def _npm_advisories(vulnerabilities: dict[str, Any]) -> set[NpmAdvisory]:
    advisories: set[NpmAdvisory] = set()
    direct_severities: dict[str, set[str]] = {}
    for name, vulnerability in vulnerabilities.items():
        if vulnerability["name"] != name or vulnerability["severity"] not in NPM_SEVERITIES:
            raise AuditError(f"npm audit report has an invalid entry for {name!r}")
        via = vulnerability["via"]
        if not isinstance(via, list) or not via:
            raise AuditError(f"npm audit report gives no cause for {name!r}")
        direct_severities[name] = set()
        for cause in via:
            if isinstance(cause, str) and cause in vulnerabilities:
                continue
            if not isinstance(cause, dict):
                raise AuditError(f"npm audit report refers {name!r} to unknown {cause!r}")
            advisory = _npm_advisory(cause)
            advisories.add(advisory)
            direct_severities[name].add(advisory.severity)
    _check_npm_severities(vulnerabilities, direct_severities)
    return advisories


def _check_npm_severities(
    vulnerabilities: dict[str, Any], direct_severities: dict[str, set[str]]
) -> None:
    """Check that each entry's severity is that of an advisory it reaches.

    An entry is vulnerable through its own advisories or the entries it refers to, which may
    refer to each other in cycles, so the reachable severities are found by iterating to a fixed
    point. npm refers to entries by package name, and different installed versions of a package
    can have different advisories, so an entry's severity need not be the highest it reaches.
    """
    reachable = {name: set(severities) for name, severities in direct_severities.items()}
    changed = True
    while changed:
        changed = False
        for name, vulnerability in vulnerabilities.items():
            for cause in vulnerability["via"]:
                if isinstance(cause, str) and not reachable[cause] <= reachable[name]:
                    reachable[name] |= reachable[cause]
                    changed = True
    for name, vulnerability in vulnerabilities.items():
        if not reachable[name]:
            raise AuditError(f"npm audit report entry {name!r} does not resolve to an advisory")
        if vulnerability["severity"] not in reachable[name]:
            severities = sorted(reachable[name], key=NPM_SEVERITIES.index)
            raise AuditError(
                f"npm audit report gives {name!r} severity {vulnerability['severity']!r}, but "
                f"its advisories have severities {severities}"
            )


def _npm_advisory(cause: dict[str, Any]) -> NpmAdvisory:
    url = cause["url"]
    match = NPM_ADVISORY_URL.fullmatch(url) if isinstance(url, str) else None
    if match is None:
        raise AuditError(f"npm audit advisory has no GitHub advisory URL: {url!r}")
    severity = cause["severity"]
    if severity not in NPM_SEVERITIES:
        raise AuditError(f"unknown npm audit severity {severity!r} for {url}")
    return NpmAdvisory(
        advisory_id=match.group(1),
        package=str(cause["name"]),
        severity=severity,
        title=str(cause["title"]),
        url=url,
        affected_range=str(cause["range"]),
    )


def _check_npm_counts(
    vulnerabilities: dict[str, Any], metadata: dict[str, Any], lockfile_packages: int
) -> None:
    counts = Counter(vulnerability["severity"] for vulnerability in vulnerabilities.values())
    expected = {severity: counts[severity] for severity in NPM_SEVERITIES}
    expected["total"] = len(vulnerabilities)
    if metadata["vulnerabilities"] != expected:
        raise AuditError(
            f"npm audit counts {metadata['vulnerabilities']} do not match its entries {expected}"
        )
    if metadata["dependencies"]["total"] != lockfile_packages:
        raise AuditError(
            f"npm audit covered {metadata['dependencies']['total']} packages, but the lockfile "
            f"has {lockfile_packages}"
        )


def failing_npm_advisories(advisories: list[NpmAdvisory]) -> list[NpmAdvisory]:
    """Return the advisories at or above the failure threshold."""
    threshold = NPM_SEVERITIES.index(NPM_FAILURE_THRESHOLD)
    return [
        advisory for advisory in advisories if NPM_SEVERITIES.index(advisory.severity) >= threshold
    ]


def run_npm_audit() -> list[NpmAdvisory]:
    """Run an online npm audit of the frontend lockfile.

    Returns:
        The advisories.

    Raises:
        AuditError: If npm did not query the advisory service, its report does not validate,
            or its exit status does not match the report.
    """
    lockfile = json.loads((FRONTEND_DIR / "package-lock.json").read_text(encoding="utf-8"))
    lockfile_packages = sum(1 for path in lockfile["packages"] if path)
    result = subprocess.run(NPM_AUDIT_COMMAND, cwd=FRONTEND_DIR, capture_output=True, text=True)
    if not _NPM_ADVISORY_QUERY.search(result.stderr):
        raise AuditError(
            f"npm audit did not query the registry's advisory service (exit status "
            f"{result.returncode}):\n{result.stdout[:2000]}\n{result.stderr[-2000:]}"
        )
    advisories = parse_npm_audit_report(result.stdout, lockfile_packages)
    if result.returncode != (1 if advisories else 0):
        raise AuditError(
            f"npm audit exited with status {result.returncode} but reported "
            f"{len(advisories)} advisories:\n{result.stderr[-2000:]}"
        )
    return advisories


def _load_exceptions(path: Path, id_pattern: re.Pattern[str]) -> list[VulnerabilityException]:
    try:
        return parse_exceptions(path.read_text(encoding="utf-8"), datetime.date.today(), id_pattern)
    except InvalidExceptionsError as error:
        raise AuditError(f"{path.name}: {error}") from error


def _report_exceptions[F: (PythonFinding, NpmAdvisory)](
    excepted: list[tuple[F, VulnerabilityException]], exceptions: list[VulnerabilityException]
) -> None:
    for finding, exception in excepted:
        print(
            f"excepted: {finding.describe()}, by exception {exception.vulnerability_id} until "
            f"{exception.review_by}: {exception.justification}"
        )
    used = {exception.vulnerability_id for _, exception in excepted}
    for exception in exceptions:
        if exception.vulnerability_id not in used:
            print(f"note: exception {exception.vulnerability_id} matched no finding")


def audit_python() -> int:
    """Audit the Python dependencies and return the exit status."""
    exceptions = _load_exceptions(PIP_AUDIT_EXCEPTIONS_PATH, PYTHON_ADVISORY_ID)
    subprocess.run(["uv", "lock", "--check"], cwd=REPOSITORY_DIR, check=True)
    packages = locked_python_packages((REPOSITORY_DIR / "uv.lock").read_text(encoding="utf-8"))
    findings = run_pip_audit(packages)
    excepted, failing = apply_exceptions(findings, exceptions)
    _report_exceptions(excepted, exceptions)
    for finding in failing:
        print(f"FAIL: {finding.describe()}")
    print(
        f"{len(packages)} Python packages audited: {len(findings)} vulnerabilities, "
        f"{len(excepted)} excepted, {len(failing)} failing"
    )
    return 1 if failing else 0


def audit_npm() -> int:
    """Audit the frontend dependencies and return the exit status."""
    exceptions = _load_exceptions(NPM_AUDIT_EXCEPTIONS_PATH, NPM_ADVISORY_ID)
    advisories = run_npm_audit()
    excepted, remaining = apply_exceptions(advisories, exceptions)
    failing = failing_npm_advisories(remaining)
    _report_exceptions(excepted, exceptions)
    for advisory in remaining:
        status = "FAIL" if advisory in failing else "below threshold"
        print(f"{status}: {advisory.describe()}")
    print(
        f"{len(advisories)} npm advisories: {len(excepted)} excepted, {len(failing)} failing "
        f"(threshold: {NPM_FAILURE_THRESHOLD})"
    )
    return 1 if failing else 0


def main() -> int:
    """Run the audit for the requested ecosystem and return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ecosystem", choices=("python", "npm"))
    arguments = parser.parse_args()
    try:
        return audit_python() if arguments.ecosystem == "python" else audit_npm()
    except (AuditError, subprocess.CalledProcessError) as error:
        print(f"Audit failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
