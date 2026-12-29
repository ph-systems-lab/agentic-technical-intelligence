"""Tests of steps of ``scripts/run_local.sh``.

The script is sourced, which defines its functions without starting anything,
and its steps run with stub ``uv``, ``docker``, ``curl``, and ``xdg-open``
commands that record each command instead of running it. The stub ``uv``
answers ``printenv`` from the test's environment instead of ``.env``.
"""

import json
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_local.sh"
# Records its command line, prefixed with the command name, and fails if the
# line contains $FAILING.
STUB = """#!/bin/sh
printf '%s\\n' "$(basename "$0") $*" >>"$CALLS"
if [ -n "$FAILING" ]; then
  case "$*" in *"$FAILING"*) echo "stub failure of $FAILING"; exit 1 ;; esac
fi
"""
STUB_UV = """#!/bin/sh
case "$*" in
  *" printenv "*) for last; do :; done; printenv "$last"; exit ;;
esac
""" + STUB.removeprefix("#!/bin/sh\n")
# xdg-settings knows no default browser unless a test says otherwise, so that open_browser falls
# back to the stub xdg-open and no test can start this machine's real browser.
STUBS = {
    "uv": STUB_UV,
    "docker": STUB,
    "curl": STUB,
    "xdg-open": STUB,
    "xdg-settings": "#!/bin/sh\nexit 1\n",
}
# Required by read_settings.
SETTINGS = {
    "INFERENCE_MODEL": "test-model",
    "GPU_BACKEND": "none",
    "INFERENCE_BASE_URL": "http://x",
}
SEED_SCRIPTS = [
    "seed_demo_engineers",
    "seed_api_authentication",
    "seed_import_diagnostics",
    "seed_service_incidents",
    "seed_synthetic",
]

pytestmark = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("bash", "setsid", "timeout")),
    reason="run_local.sh needs bash, setsid, and timeout",
)


def _run(
    tmp_path: Path,
    command: str,
    failing: str = "",
    env: dict[str, str] | None = None,
    stubs: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess, list]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, content in (STUBS if stubs is None else stubs).items():
        stub = bin_dir / name
        stub.write_text(content)
        stub.chmod(0o755)
    calls = tmp_path / "calls"
    calls.touch()
    result = subprocess.run(
        [
            "bash",
            "-c",
            # The worker targets go to the test's directory, never to this repository.
            f'source "$1"; LOG_DIR="$2"; PROMETHEUS_TARGETS_DIR="$2/targets"; {command}',
            "_",
            SCRIPT,
            tmp_path,
        ],
        cwd=ROOT,
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "CALLS": str(calls),
            "FAILING": failing,
            **(env or {}),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result, calls.read_text().splitlines()


def _calls_of(calls: list[str], command: str) -> list[str]:
    return [call.removeprefix(f"{command} ") for call in calls if call.startswith(f"{command} ")]


def test_sourcing_the_script_starts_nothing(tmp_path: Path) -> None:
    result, calls = _run(tmp_path, "true")

    assert result.returncode == 0, result.stderr
    assert calls == []


def test_cleanup_leaves_monitoring_containers_running(tmp_path: Path) -> None:
    # Prometheus and Grafana are started and stopped independently of the launcher, and Compose
    # stops only the services of the profiles it is given.
    result, calls = _run(tmp_path, "CONTAINERS_STARTED=true; cleanup")

    assert result.returncode == 0, result.stderr
    assert _calls_of(calls, "docker") == [
        "compose --profile demo --profile vllm-rocm --profile vllm-cuda stop"
    ]


def test_synthetic_data_is_seeded_after_the_demo_seed_scripts(tmp_path: Path) -> None:
    result, calls = _run(tmp_path, "prepare_database")

    assert result.returncode == 0, result.stderr
    assert calls == [
        "uv run --env-file .env alembic upgrade head",
        *(f"uv run --env-file .env python scripts/{script}.py" for script in SEED_SCRIPTS),
    ]


def test_startup_fails_when_synthetic_seeding_fails(tmp_path: Path) -> None:
    result, calls = _run(tmp_path, "prepare_database; echo continued", failing="seed_synthetic")

    assert result.returncode == 1
    assert "scripts/seed_synthetic.py failed." in result.stderr
    # The seed log is shown with the failure.
    assert "stub failure of seed_synthetic" in result.stderr
    assert "continued" not in result.stdout
    assert calls[-1] == "uv run --env-file .env python scripts/seed_synthetic.py"


def test_phoenix_is_enabled_on_port_6006_by_default(tmp_path: Path) -> None:
    result, _ = _run(
        tmp_path,
        'read_settings; echo "$PHOENIX_ENABLED $PHOENIX_URL [$VLLM_REASONING_PARSER]"',
        env=SETTINGS,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "true http://localhost:6006 []"


@pytest.mark.parametrize(
    ("setting", "value", "error"),
    [
        ("PHOENIX_ENABLED", "yes", "PHOENIX_ENABLED in .env must be true or false."),
        ("PHOENIX_PORT", "70000", "PHOENIX_PORT in .env must be a port number."),
        ("PHOENIX_PORT", "6006 x", "PHOENIX_PORT in .env must be a port number."),
        ("MONITORING_ENABLED", "1", "MONITORING_ENABLED in .env must be true or false."),
        ("VLLM_REASONING_PARSER", "qwen3 --trust-remote-code", "VLLM_REASONING_PARSER"),
        ("VLLM_REASONING_PARSER", "$(touch pwned)", "VLLM_REASONING_PARSER"),
    ],
)
def test_invalid_settings_are_rejected(
    tmp_path: Path, setting: str, value: str, error: str
) -> None:
    result, _ = _run(tmp_path, "read_settings; echo continued", env={**SETTINGS, setting: value})

    assert result.returncode == 1
    assert error in result.stderr
    assert "continued" not in result.stdout
    assert not (ROOT / "pwned").exists()


def test_phoenix_starts_and_is_checked_from_the_host(tmp_path: Path) -> None:
    result, calls = _run(
        tmp_path,
        'read_settings; start_phoenix; echo "$PHOENIX_RUNNING ${SERVICES[*]}"',
        env={**SETTINGS, "PHOENIX_PORT": "6106"},
    )

    assert result.returncode == 0, result.stderr
    assert _calls_of(calls, "docker") == ["compose up -d --wait --wait-timeout 120 phoenix"]
    assert _calls_of(calls, "curl") == [
        "-sf --noproxy * --max-time 5 http://localhost:6106/healthz"
    ]
    # Watched as optional, not as a critical container.
    assert result.stdout.strip().splitlines()[-1] == "true"


def test_disabled_phoenix_is_neither_started_nor_opened(tmp_path: Path) -> None:
    result, calls = _run(
        tmp_path,
        "read_settings; start_phoenix; print_ready; open_browser",
        env={**SETTINGS, "PHOENIX_ENABLED": "false", "DISPLAY": ":0"},
    )

    assert result.returncode == 0, result.stderr
    assert "not starting Phoenix" in result.stdout
    assert "Traces:  disabled (PHOENIX_ENABLED=false)" in result.stdout
    assert _calls_of(calls, "docker") == []
    assert _wait_for_opened(tmp_path, 1) == ["http://localhost:5173"]


def test_phoenix_startup_failure_stops_startup_with_a_hint(tmp_path: Path) -> None:
    result, calls = _run(
        tmp_path,
        "read_settings; start_phoenix; open_browser",
        failing="phoenix",
        env={**SETTINGS, "DISPLAY": ":0"},
    )

    assert result.returncode == 1
    assert "Phoenix did not start or become healthy in time" in result.stderr
    assert "PHOENIX_ENABLED=false" in result.stderr
    assert _calls_of(calls, "curl") == []
    assert _calls_of(calls, "xdg-open") == []


def test_unreachable_phoenix_is_not_opened(tmp_path: Path) -> None:
    result, calls = _run(
        tmp_path,
        "read_settings; PROCESS_TIMEOUT=0; start_phoenix; open_browser",
        failing="healthz",
        env={**SETTINGS, "DISPLAY": ":0"},
    )

    assert result.returncode == 1
    assert "Phoenix is not reachable at http://localhost:6006" in result.stderr
    assert _calls_of(calls, "xdg-open") == []


def test_ready_stack_opens_the_frontend_and_phoenix(tmp_path: Path) -> None:
    result, _ = _run(
        tmp_path, "read_settings; print_ready; open_browser", env={**SETTINGS, "DISPLAY": ":0"}
    )

    assert result.returncode == 0, result.stderr
    assert "Traces:  http://localhost:6006" in result.stdout
    assert sorted(_wait_for_opened(tmp_path, 2)) == [
        "http://localhost:5173",
        "http://localhost:6006",
    ]


def _wait_for_opened(tmp_path: Path, count: int) -> list[str]:
    """Returns the URLs passed to xdg-open, which runs detached, once `count` are recorded."""
    deadline = time.monotonic() + 10
    while True:
        opened = _calls_of((tmp_path / "calls").read_text().splitlines(), "xdg-open")
        if len(opened) >= count or time.monotonic() > deadline:
            return opened
        time.sleep(0.05)


@pytest.mark.skipif(not shutil.which("docker"), reason="needs Docker Compose")
@pytest.mark.parametrize("service", ["vllm-rocm", "vllm-cuda"])
@pytest.mark.parametrize(
    ("parser", "expected"), [("", []), ("qwen3", ["--reasoning-parser=qwen3"])]
)
def test_vllm_reasoning_parser_is_passed_only_when_set(
    tmp_path: Path, service: str, parser: str, expected: list[str]
) -> None:
    # An empty env file, so that the developer's .env cannot affect the result.
    env_file = tmp_path / "empty.env"
    env_file.touch()
    result = subprocess.run(
        [
            "docker",
            "compose",
            "--env-file",
            env_file,
            "--profile",
            service,
            "config",
            "--format",
            "json",
            service,
        ],
        cwd=ROOT,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(tmp_path),
            "POSTGRES_USER": "u",
            "POSTGRES_PASSWORD": "p",
            "POSTGRES_DB": "d",
            "INFERENCE_MODEL": "org/model",
            "VLLM_REASONING_PARSER": parser,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout)["services"][service]["command"]
    utilization = "0.85" if service == "vllm-rocm" else "0.86"
    assert command == [
        "org/model",
        "--host=127.0.0.1",
        "--port=8002",
        "--max-model-len=16384",
        f"--gpu-memory-utilization={utilization}",
        *expected,
    ]


# A stub docker whose `ps` lists the running services in $RUNNING.
STUB_DOCKER_PS = """#!/bin/sh
case "$*" in *" ps "*) printf '%s\\n' $RUNNING ;; esac
"""


def _check_containers(tmp_path: Path, running: str, setup: str) -> subprocess.CompletedProcess:
    STUBS["docker"], saved = STUB_DOCKER_PS, STUBS["docker"]
    try:
        result, _ = _run(
            tmp_path,
            f"{setup}; check_containers; check_containers; echo continued",
            env={"RUNNING": running},
        )
    finally:
        STUBS["docker"] = saved
    return result


def test_phoenix_stopping_after_startup_only_warns_once(tmp_path: Path) -> None:
    result = _check_containers(
        tmp_path, "postgres keycloak", "SERVICES=(postgres keycloak); PHOENIX_RUNNING=true"
    )

    assert result.returncode == 0, result.stderr
    assert "continued" in result.stdout
    assert result.stderr.count("Phoenix stopped unexpectedly") == 1


def test_critical_container_stopping_still_fails(tmp_path: Path) -> None:
    result = _check_containers(
        tmp_path, "keycloak phoenix", "SERVICES=(postgres keycloak); PHOENIX_RUNNING=true"
    )

    assert result.returncode == 1
    assert "The postgres container stopped unexpectedly" in result.stderr
    assert "continued" not in result.stdout


def test_running_phoenix_raises_no_warning(tmp_path: Path) -> None:
    result = _check_containers(
        tmp_path, "postgres keycloak phoenix", "SERVICES=(postgres keycloak); PHOENIX_RUNNING=true"
    )

    assert result.returncode == 0, result.stderr
    assert "Phoenix" not in result.stderr


# Monitoring

# A stub docker that records its command line like STUB, whose `ps` lists the services in
# $RUNNING, and whose `up` sleeps for $UP_SECONDS, recording its PID in $UP_PID first. The running
# Prometheus container mounts the worker targets this script writes, or $PROMETHEUS_MOUNT if set.
STUB_DOCKER_MONITORING = (
    STUB
    + """case "$*" in
  *" ps -q prometheus") echo prometheus-id ;;
  *" ps "*) printf '%s\\n' $RUNNING ;;
  "inspect "*) echo "${PROMETHEUS_MOUNT:-$LOG_DIR_FOR_STUB/targets}" ;;
  *" up "*) if [ -n "$UP_SECONDS" ]; then echo $$ >"$UP_PID"; sleep "$UP_SECONDS"; fi ;;
esac
"""
)
ROCM_SETTINGS = {
    **SETTINGS,
    "GPU_BACKEND": "rocm",
    "INFERENCE_BASE_URL": "http://127.0.0.1:8002/v1",
}
MONITORING_PROFILES = "--profile monitoring --profile gpu-metrics-rocm --profile gpu-metrics-cuda"
PS = f"compose {MONITORING_PROFILES} ps --status running --services"
# Finds the running Prometheus container, then the source of its worker targets mount.
TARGETS_CHECK = [
    "compose --profile monitoring ps -q prometheus",
    'inspect --format {{range .Mounts}}{{if eq .Destination "/etc/prometheus/targets"}}'
    "{{.Source}}{{end}}{{end}} prometheus-id",
]


def _up(*services: str) -> str:
    up = "up -d --wait --wait-timeout N --no-deps"
    return f"compose {MONITORING_PROFILES} {up} {' '.join(services)}"


def _run_monitoring(
    tmp_path: Path,
    command: str,
    running: str = "",
    failing: str = "",
    env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess, list, list]:
    """Runs `command` with the monitoring docker stub; returns the docker calls separately, with
    each --wait-timeout, which depends on the time left, replaced by N."""
    STUBS["docker"], saved = STUB_DOCKER_MONITORING, STUBS["docker"]
    try:
        result, calls = _run(
            tmp_path,
            command,
            failing=failing,
            env={
                "RUNNING": running,
                "UP_PID": str(tmp_path / "up.pid"),
                "LOG_DIR_FOR_STUB": str(tmp_path),
                **(env or {}),
            },
        )
    finally:
        STUBS["docker"] = saved
    docker = [
        re.sub(r"--wait-timeout \d+", "--wait-timeout N", c) for c in _calls_of(calls, "docker")
    ]
    return result, calls, docker


def _last_line(result: subprocess.CompletedProcess) -> str:
    return result.stdout.strip().splitlines()[-1]


STATE = 'echo "$GRAFANA_RUNNING [${MONITORING_STARTED[*]}]"'


def test_monitoring_starts_with_the_exporter_for_the_gpu_backend(tmp_path: Path) -> None:
    result, calls, docker = _run_monitoring(
        tmp_path, f"read_settings; start_monitoring; {STATE}", env=ROCM_SETTINGS
    )

    assert result.returncode == 0, result.stderr
    assert docker == [PS, _up("prometheus", "grafana"), _up("gpu-metrics-rocm")]
    assert _calls_of(calls, "curl") == [
        "-sf --noproxy * --max-time 5 http://localhost:3000/api/dashboards/uid/ati-investigations"
    ]
    assert _last_line(result) == "true [prometheus grafana gpu-metrics-rocm]"


def test_monitoring_without_a_gpu_backend_starts_no_exporter(tmp_path: Path) -> None:
    result, _, docker = _run_monitoring(tmp_path, "read_settings; start_monitoring", env=SETTINGS)

    assert result.returncode == 0, result.stderr
    assert docker == [PS, _up("prometheus", "grafana")]


def test_running_monitoring_services_are_not_passed_to_compose(tmp_path: Path) -> None:
    # Compose recreates a running container whose configuration changed, for example a Grafana
    # someone started with other settings, if it is named in `up` or is a dependency of one that
    # is. Only the missing services are named, without their dependencies.
    result, _, docker = _run_monitoring(
        tmp_path, f"read_settings; start_monitoring; {STATE}", running="grafana", env=ROCM_SETTINGS
    )

    assert result.returncode == 0, result.stderr
    assert docker == [PS, _up("prometheus"), _up("gpu-metrics-rocm")]
    assert not any("grafana" in call for call in docker[1:])
    # The already running Grafana is not this script's to stop.
    assert _last_line(result) == "true [prometheus gpu-metrics-rocm]"


def test_fully_running_monitoring_is_only_checked(tmp_path: Path) -> None:
    result, _, docker = _run_monitoring(
        tmp_path,
        f"read_settings; start_monitoring; {STATE}",
        running="prometheus grafana gpu-metrics-rocm",
        env=ROCM_SETTINGS,
    )

    assert result.returncode == 0, result.stderr
    assert docker == [PS, *TARGETS_CHECK]
    assert "worker targets" not in result.stderr
    assert _last_line(result) == "true []"


@pytest.mark.parametrize(
    ("setting", "value", "conflict"),
    [
        (
            "MCP_SERVER_PORT",
            "3000",
            "Port 3000, needed by grafana, is configured for MCP_SERVER_PORT",
        ),
        ("PHOENIX_PORT", "9090", "Port 9090, needed by prometheus, is configured for PHOENIX_PORT"),
        (
            "INFERENCE_BASE_URL",
            "http://127.0.0.1:3000/v1",
            "Port 3000, needed by grafana, is configured for the inference server",
        ),
    ],
)
def test_monitoring_is_skipped_when_it_needs_an_application_port(
    tmp_path: Path, setting: str, value: str, conflict: str
) -> None:
    result, _, docker = _run_monitoring(
        tmp_path,
        f"read_settings; start_monitoring; print_ready; {STATE}",
        env={**SETTINGS, setting: value},
    )

    assert result.returncode == 0, result.stderr
    assert conflict in result.stderr
    assert "Starting without Prometheus and Grafana" in result.stderr
    assert docker == []
    assert "Metrics: unavailable; see the warnings above" in result.stdout
    assert _last_line(result) == "false []"


def test_only_the_exporter_is_skipped_when_it_needs_an_application_port(tmp_path: Path) -> None:
    result, _, docker = _run_monitoring(
        tmp_path,
        f"read_settings; start_monitoring; {STATE}",
        env={**ROCM_SETTINGS, "POSTGRES_PORT": "9100"},
    )

    assert result.returncode == 0, result.stderr
    assert "Port 9100, needed by gpu-metrics-rocm, is configured for POSTGRES_PORT" in result.stderr
    assert docker == [PS, _up("prometheus", "grafana")]
    assert _last_line(result) == "true [prometheus grafana]"


def test_cleanup_stops_only_the_monitoring_services_it_started(tmp_path: Path) -> None:
    result, calls = _run(
        tmp_path,
        "CONTAINERS_STARTED=true; MONITORING_STARTED=(prometheus gpu-metrics-rocm); cleanup",
    )

    assert result.returncode == 0, result.stderr
    assert _calls_of(calls, "docker") == [
        "compose --profile demo --profile vllm-rocm --profile vllm-cuda stop",
        f"compose {MONITORING_PROFILES} stop prometheus gpu-metrics-rocm",
    ]


def test_monitoring_that_exceeds_its_deadline_only_warns(tmp_path: Path) -> None:
    started = time.monotonic()
    result, calls, docker = _run_monitoring(
        tmp_path,
        f"read_settings; MONITORING_TIMEOUT=2; start_monitoring; {STATE}; echo continued",
        env={**ROCM_SETTINGS, "UP_SECONDS": "30"},
    )

    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 15
    assert "continuing without metrics" in result.stderr
    assert "continued" in result.stdout
    # Neither Grafana's readiness check nor the exporter follows; the services that may have
    # started are this script's to stop on exit.
    assert docker == [PS, _up("prometheus", "grafana")]
    assert _calls_of(calls, "curl") == []
    assert "false [prometheus grafana]" in result.stdout


def test_interrupted_monitoring_startup_is_stopped_and_cleaned_up(tmp_path: Path) -> None:
    started = time.monotonic()
    result, _, docker = _run_monitoring(
        tmp_path,
        "read_settings; trap cleanup EXIT; trap 'exit 143' TERM; (sleep 1; kill -TERM $$) & "
        "start_monitoring; echo not-reached",
        env={**ROCM_SETTINGS, "UP_SECONDS": "30"},
    )

    assert result.returncode == 143
    assert time.monotonic() - started < 15
    assert "not-reached" not in result.stdout
    # The Compose command that was starting them is stopped, and so are the services.
    up_pid = int((tmp_path / "up.pid").read_text())
    assert subprocess.run(["kill", "-0", str(up_pid)], capture_output=True).returncode != 0
    assert docker[-1] == f"compose {MONITORING_PROFILES} stop prometheus grafana"


def test_unreachable_grafana_only_warns(tmp_path: Path) -> None:
    result, _, docker = _run_monitoring(
        tmp_path,
        f"read_settings; MONITORING_TIMEOUT=1; start_monitoring; {STATE}; echo continued",
        failing="api/dashboards",
        env=ROCM_SETTINGS,
    )

    assert result.returncode == 0, result.stderr
    assert "Grafana is not reachable" in result.stderr
    assert docker == [PS, _up("prometheus", "grafana")]
    assert "false [prometheus grafana]" in result.stdout


def test_exporter_failure_keeps_grafana(tmp_path: Path) -> None:
    result, _, _ = _run_monitoring(
        tmp_path,
        f"read_settings; start_monitoring; {STATE}",
        failing="--no-deps gpu-metrics-rocm",
        env=ROCM_SETTINGS,
    )

    assert result.returncode == 0, result.stderr
    assert "gpu-metrics-rocm did not start in time" in result.stderr
    assert _last_line(result) == "true [prometheus grafana gpu-metrics-rocm]"


def test_monitoring_failure_only_warns(tmp_path: Path) -> None:
    result, calls, docker = _run_monitoring(
        tmp_path,
        "read_settings; start_monitoring; print_ready; open_browser; echo continued",
        failing="prometheus grafana",
        env={**ROCM_SETTINGS, "DISPLAY": ":0"},
    )

    assert result.returncode == 0, result.stderr
    assert "continuing without metrics" in result.stderr
    assert "continued" in result.stdout
    assert "Metrics: unavailable; see the warnings above" in result.stdout
    assert docker == [PS, _up("prometheus", "grafana")]
    assert _calls_of(calls, "curl") == []
    assert "http://localhost:3000/d/ati-investigations" not in _wait_for_opened(tmp_path, 2)


def test_unknown_running_monitoring_services_are_not_started(tmp_path: Path) -> None:
    # Without the list of running services, cleanup could stop services it did not start.
    result, _, docker = _run_monitoring(
        tmp_path,
        f"read_settings; start_monitoring; {STATE}",
        failing=" ps ",
        env=ROCM_SETTINGS,
    )

    assert result.returncode == 0, result.stderr
    assert "Could not list the running monitoring services" in result.stderr
    assert docker == [PS]
    assert _last_line(result) == "false []"


def test_disabled_monitoring_is_neither_started_nor_opened(tmp_path: Path) -> None:
    result, calls = _run(
        tmp_path,
        "read_settings; start_monitoring; print_ready",
        env={**SETTINGS, "MONITORING_ENABLED": "false"},
    )

    assert result.returncode == 0, result.stderr
    assert "not starting Prometheus and Grafana" in result.stdout
    assert "Metrics: disabled (MONITORING_ENABLED=false)" in result.stdout
    assert _calls_of(calls, "docker") == []


def test_ready_stack_opens_the_grafana_dashboard(tmp_path: Path) -> None:
    result, _ = _run(
        tmp_path,
        "read_settings; GRAFANA_RUNNING=true; print_ready; open_browser",
        env={**SETTINGS, "DISPLAY": ":0"},
    )

    assert result.returncode == 0, result.stderr
    assert "Metrics: http://localhost:3000" in result.stdout
    assert sorted(_wait_for_opened(tmp_path, 3)) == [
        "http://localhost:3000/d/ati-investigations",
        "http://localhost:5173",
        "http://localhost:6006",
    ]


URLS = [
    "http://localhost:5173",
    "http://localhost:3000/d/ati-investigations",
    "http://localhost:6006",
]


def _browser_env(tmp_path: Path, exec_line: str, **extra: str) -> dict[str, str]:
    """Makes test-browser.desktop, with exec_line, the default browser, and returns the settings.

    {browser} in exec_line is a stub browser that records its arguments like the other stubs.
    """
    browser = tmp_path / "test-browser"
    browser.write_text(STUB)
    browser.chmod(0o755)
    applications = tmp_path / "share" / "applications"
    applications.mkdir(parents=True)
    (applications / "test-browser.desktop").write_text(
        "[Desktop Entry]\n"
        "Name=Test browser\n"
        f"Exec={exec_line.format(browser=browser)}\n"
        "[Desktop Action new-private-window]\n"
        f"Exec={browser} --private-window %u\n"
    )
    settings = tmp_path / "xdg-settings"
    settings.write_text("#!/bin/sh\necho test-browser.desktop\n")
    settings.chmod(0o755)
    return {
        **SETTINGS,
        "DISPLAY": ":0",
        "XDG_DATA_DIRS": str(tmp_path / "share"),
        "XDG_SETTINGS": str(settings),
        **extra,
    }


def _open_browser(
    tmp_path: Path, env: dict[str, str], command: str = "GRAFANA_RUNNING=true"
) -> tuple[subprocess.CompletedProcess, list[str], list[str]]:
    """Runs open_browser; returns the result and, once the detached launches recorded them, the
    stub browser's and xdg-open's invocations."""
    STUBS["xdg-settings"], saved = Path(env["XDG_SETTINGS"]).read_text(), STUBS["xdg-settings"]
    try:
        result, _ = _run(tmp_path, f"read_settings; {command}; open_browser", env=env)
    finally:
        STUBS["xdg-settings"] = saved
    deadline = time.monotonic() + 5
    while True:
        calls = (tmp_path / "calls").read_text().splitlines()
        browser = _calls_of(calls, "test-browser")
        opened = _calls_of(calls, "xdg-open")
        if browser or len(opened) >= 2 or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    # Anything detached that would open more has had time to.
    time.sleep(0.5)
    calls = (tmp_path / "calls").read_text().splitlines()
    return result, _calls_of(calls, "test-browser"), _calls_of(calls, "xdg-open")


@pytest.mark.parametrize("field_code", ["%u", "%U"])
def test_default_browser_gets_every_url_in_one_invocation(tmp_path: Path, field_code: str) -> None:
    env = _browser_env(tmp_path, f"{{browser}} --new-tab {field_code}")

    result, browser, opened = _open_browser(tmp_path, env)

    assert result.returncode == 0, result.stderr
    # Its main command, not that of an action such as a private window.
    assert browser == [" ".join(["--new-tab", *URLS])]
    assert opened == []


def test_browser_variable_takes_precedence(tmp_path: Path) -> None:
    env = _browser_env(tmp_path, "/nonexistent/browser %u", BROWSER=str(tmp_path / "test-browser"))

    _, browser, opened = _open_browser(tmp_path, env)

    assert browser == [" ".join(URLS)]
    assert opened == []


def test_browser_gets_configured_ports_and_only_started_services(tmp_path: Path) -> None:
    env = _browser_env(tmp_path, "{browser} %u", PHOENIX_PORT="6106")

    _, browser, _ = _open_browser(tmp_path, env, command="true")

    # Grafana did not start.
    assert browser == ["http://localhost:5173 http://localhost:6106"]


@pytest.mark.parametrize(
    "exec_line",
    [
        "/nonexistent/browser %u",
        '"{browser}" %u',
        "{browser} --url=%u",
        "env NAME=$HOME {browser} %u",
        "{browser} --new-tab %u --no-remote",
        "{browser} %u %u",
    ],
    ids=[
        "missing command",
        "quoted",
        "embedded field code",
        "variable",
        "placeholder before other arguments",
        "repeated placeholder",
    ],
)
def test_unusual_browser_commands_fall_back_to_xdg_open_per_url(
    tmp_path: Path, exec_line: str
) -> None:
    env = _browser_env(tmp_path, exec_line)

    result, browser, opened = _open_browser(tmp_path, env)

    assert result.returncode == 0, result.stderr
    assert browser == []
    assert sorted(opened) == sorted(URLS)


def test_default_browser_without_a_placeholder_gets_the_urls_appended(tmp_path: Path) -> None:
    env = _browser_env(tmp_path, "{browser} --new-window")

    _, browser, opened = _open_browser(tmp_path, env)

    assert browser == [" ".join(["--new-window", *URLS])]
    assert opened == []


def test_browser_variable_naming_xdg_open_opens_one_url_per_call(tmp_path: Path) -> None:
    # xdg-open takes a single URL, so it cannot get them all at once.
    env = _browser_env(tmp_path, "{browser} %u", BROWSER="xdg-open")

    result, browser, opened = _open_browser(tmp_path, env)

    assert result.returncode == 0, result.stderr
    assert browser == []
    assert sorted(opened) == sorted(URLS)


# A stub xdg-settings that records whether it inherited file descriptor 9, which holds the
# launcher's lock, then hangs, ignoring SIGTERM, with a child that would outlive it. It records the
# PIDs of both.
STUB_XDG_SETTINGS_HANGING = """#!/bin/sh
if [ -e /proc/$$/fd/9 ]; then echo inherited >>"$CALLS.lock"; else echo closed >>"$CALLS.lock"; fi
trap '' TERM
sleep 30 &
echo $$ $! >"$CALLS.lookup-pids"
wait
"""


def test_browser_lookup_is_bounded_and_does_not_hold_the_lock(tmp_path: Path) -> None:
    lock = tmp_path / "run_local.lock"
    STUBS["xdg-settings"], saved = STUB_XDG_SETTINGS_HANGING, STUBS["xdg-settings"]
    try:
        started = time.monotonic()
        result, calls = _run(
            tmp_path,
            f'exec 9>"{lock}"; flock -n 9; read_settings; BROWSER_LOOKUP_TIMEOUT=1; open_browser',
            env={**SETTINGS, "DISPLAY": ":0"},
        )
        elapsed = time.monotonic() - started
    finally:
        STUBS["xdg-settings"] = saved

    assert result.returncode == 0, result.stderr
    assert elapsed < 10
    assert (tmp_path / "calls.lock").read_text().split() == ["closed"]
    # Killed although it ignores SIGTERM; its remaining child holds neither the lock nor up the
    # launcher.
    lookup, child = (tmp_path / "calls.lookup-pids").read_text().split()
    subprocess.run(["kill", child], capture_output=True)
    assert subprocess.run(["kill", "-0", lookup], capture_output=True).returncode != 0
    # The next launcher can take the lock as soon as this one exits.
    assert subprocess.run(["flock", "-n", str(lock), "true"]).returncode == 0
    # The lookup gave up, so xdg-open opens the URLs instead.
    assert sorted(_wait_for_opened(tmp_path, 2)) == [
        "http://localhost:5173",
        "http://localhost:6006",
    ]


def test_unknown_default_browser_falls_back_to_xdg_open_per_url(tmp_path: Path) -> None:
    env = _browser_env(tmp_path, "{browser} %u")
    (tmp_path / "share" / "applications" / "test-browser.desktop").unlink()

    result, browser, opened = _open_browser(tmp_path, env)

    assert result.returncode == 0, result.stderr
    assert browser == []
    assert sorted(opened) == sorted(URLS)


def test_browser_failure_is_not_fatal(tmp_path: Path) -> None:
    env = _browser_env(tmp_path, "{browser} %u")
    (tmp_path / "test-browser").write_text("#!/bin/sh\nexit 1\n")

    result, _, opened = _open_browser(tmp_path, env, command="GRAFANA_RUNNING=true")

    assert result.returncode == 0, result.stderr
    assert opened == []


def test_without_a_graphical_session_the_urls_are_only_printed(tmp_path: Path) -> None:
    result, calls = _run(
        tmp_path, "read_settings; GRAFANA_RUNNING=true; open_browser", env=SETTINGS
    )

    assert result.returncode == 0, result.stderr
    assert "No graphical browser available; open http://localhost:5173" in result.stdout
    assert _calls_of(calls, "xdg-open") == []


def test_exporter_is_not_owned_when_the_deadline_passed_before_its_start(tmp_path: Path) -> None:
    # Cleanup would otherwise stop an exporter that someone else starts later.
    result, _, docker = _run_monitoring(
        tmp_path,
        f"read_settings; MONITORING_TIMEOUT=0; start_monitoring; {STATE}",
        running="prometheus grafana",
        env=ROCM_SETTINGS,
    )

    assert result.returncode == 0, result.stderr
    assert "gpu-metrics-rocm did not start in time" in result.stderr
    assert docker == [PS, *TARGETS_CHECK]
    assert _last_line(result) == "true []"


# Worker targets


def _worker_targets(tmp_path: Path) -> list[dict[str, list[str]]]:
    return json.loads((tmp_path / "targets" / "workers.json").read_text())


@pytest.mark.parametrize("workers", [1, 4, 12])
def test_worker_targets_are_written_for_each_worker(tmp_path: Path, workers: int) -> None:
    result, _, _ = _run_monitoring(
        tmp_path,
        "read_settings; start_monitoring",
        env={**SETTINGS, "NUM_WORKERS": str(workers)},
    )

    assert result.returncode == 0, result.stderr
    targets = [f"127.0.0.1:{9100 + n}" for n in range(1, workers + 1)]
    assert _worker_targets(tmp_path) == [{"targets": targets}]
    # Readable by Prometheus, which runs as another user, and without a leftover temporary file.
    assert (tmp_path / "targets" / "workers.json").stat().st_mode & 0o777 == 0o644
    assert [path.name for path in (tmp_path / "targets").iterdir()] == ["workers.json"]


def test_worker_targets_replace_those_of_an_earlier_run(tmp_path: Path) -> None:
    (tmp_path / "targets").mkdir()
    (tmp_path / "targets" / "workers.json").write_text('[{"targets": ["127.0.0.1:9112"]}]\n')

    result, _, _ = _run_monitoring(
        tmp_path, "read_settings; start_monitoring", env={**SETTINGS, "NUM_WORKERS": "2"}
    )

    assert result.returncode == 0, result.stderr
    assert _worker_targets(tmp_path) == [{"targets": ["127.0.0.1:9101", "127.0.0.1:9102"]}]


def test_compose_mounts_the_worker_targets_this_script_writes(tmp_path: Path) -> None:
    # Sourced without the tests' override; exported, so that Compose, a child process, sees it.
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; bash -c \'echo "$PROMETHEUS_TARGETS_DIR"\'', "_", SCRIPT],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(ROOT / "monitoring" / "prometheus" / "generated")


def test_running_prometheus_with_the_default_targets_mount_only_warns(tmp_path: Path) -> None:
    # With 4 workers, the generated targets equal the committed default, so only the mount shows
    # that Prometheus would not see a later change of NUM_WORKERS.
    default = ROOT / "monitoring" / "prometheus" / "targets"
    result, _, docker = _run_monitoring(
        tmp_path,
        f"read_settings; start_monitoring; {STATE}",
        running="prometheus grafana",
        env={**SETTINGS, "NUM_WORKERS": "4", "PROMETHEUS_MOUNT": str(default)},
    )

    assert (tmp_path / "targets" / "workers.json").read_bytes() == (
        default / "workers.json"
    ).read_bytes()

    assert result.returncode == 0, result.stderr
    assert docker == [PS, *TARGETS_CHECK]
    assert "does not read the worker targets" in result.stderr
    assert "rm --stop --force prometheus" in result.stderr
    # Neither recreated nor stopped; Grafana is still used.
    assert _last_line(result) == "true []"


def test_prometheus_started_by_the_script_is_not_checked_for_worker_targets(
    tmp_path: Path,
) -> None:
    result, _, docker = _run_monitoring(
        tmp_path, "read_settings; start_monitoring", running="grafana", env=SETTINGS
    )

    assert result.returncode == 0, result.stderr
    assert TARGETS_CHECK[0] not in docker


def test_unwritable_worker_targets_only_warn(tmp_path: Path) -> None:
    # A file where the directory should be, so that it cannot be created.
    (tmp_path / "targets").write_text("")

    result, _, docker = _run_monitoring(
        tmp_path,
        f"read_settings; start_monitoring; {STATE}",
        running="prometheus",
        env=SETTINGS,
    )

    assert result.returncode == 0, result.stderr
    assert "Could not write the worker targets" in result.stderr
    # The running Prometheus is not checked against targets that do not exist; Grafana starts.
    assert docker == [PS, _up("grafana")]
    assert _last_line(result) == "true [grafana]"


SECRET = "synthetic-secret-7f3a"
# Records its arguments, one per line, and answers like a vLLM that serves $SERVED_MODEL.
MODEL_CURL_STUB = """#!/bin/sh
for arg; do printf 'arg %s\\n' "$arg" >>"$CALLS"; done
printf '{"data":[{"id":"%s"}]}\\n200' "$SERVED_MODEL"
"""


def test_remote_inference_is_not_probed(tmp_path: Path) -> None:
    result, calls = _run(
        tmp_path,
        "start_inference; echo continued",
        env={
            **SETTINGS,
            "INFERENCE_BASE_URL": "https://inference.example/v1",
            "INFERENCE_API_KEY": SECRET,
        },
        stubs={**STUBS, "curl": MODEL_CURL_STUB},
    )

    assert result.returncode == 0, result.stderr
    assert "checked only by an investigation" in result.stdout
    assert "continued" in result.stdout
    assert _calls_of(calls, "curl") == []
    assert not any(call.startswith("arg ") for call in calls)
    assert SECRET not in result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["rocm", "cuda"])
def test_local_model_check_probes_only_local_vllm_without_credentials(
    tmp_path: Path, backend: str
) -> None:
    result, calls = _run(
        tmp_path,
        "read_settings; start_inference; echo continued",
        env={
            **ROCM_SETTINGS,
            "GPU_BACKEND": backend,
            "INFERENCE_API_KEY": SECRET,
            "SERVED_MODEL": "test-model",
        },
        stubs={**STUBS, "curl": MODEL_CURL_STUB},
    )

    assert result.returncode == 0, result.stderr
    assert "vLLM serves test-model." in result.stdout
    arguments = [call.removeprefix("arg ") for call in calls if call.startswith("arg ")]
    # -q must come first to keep curl from reading its configuration files.
    assert arguments[:2] == ["-q", "-g"]
    assert arguments[-1] == "http://127.0.0.1:8002/v1/models"
    assert "-H" not in arguments
    assert SECRET not in "\n".join(calls) + result.stdout + result.stderr


def test_local_model_check_fails_when_vllm_does_not_serve_the_model(tmp_path: Path) -> None:
    result, _ = _run(
        tmp_path,
        "check_model; echo continued",
        env={"INFERENCE_MODEL": "test-model", "SERVED_MODEL": "other-model"},
        stubs={**STUBS, "curl": MODEL_CURL_STUB},
    )

    assert result.returncode == 1
    assert "does not serve test-model" in result.stderr
    assert "continued" not in result.stdout


class _ModelsHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, str]] = []

    def do_GET(self) -> None:
        type(self).requests.append({"path": self.path, **dict(self.headers)})
        body = b'{"data":[{"id":"test-model"}]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.mark.skipif(shutil.which("curl") is None, reason="needs curl")
def test_local_model_check_ignores_a_curl_configuration(tmp_path: Path) -> None:
    server = HTTPServer(("127.0.0.1", 0), _ModelsHandler)
    _ModelsHandler.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    trace = tmp_path / "trace.txt"
    # curl reads $HOME/.curlrc, and HOME is the test's directory.
    (tmp_path / ".curlrc").write_text(
        f'verbose\ntrace-ascii = "{trace}"\nheader = "Authorization: Bearer {SECRET}"\n'
    )
    stubs = {name: content for name, content in STUBS.items() if name != "curl"}
    try:
        result, _ = _run(
            tmp_path,
            f"LOCAL_INFERENCE_URL=http://127.0.0.1:{server.server_port}/v1; check_model",
            env={"INFERENCE_MODEL": "test-model"},
            stubs=stubs,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert result.returncode == 0, result.stderr
    assert "vLLM serves test-model." in result.stdout
    assert not trace.exists()
    [request] = _ModelsHandler.requests
    assert request["path"] == "/v1/models"
    assert "Authorization" not in request


UV = shutil.which("uv")
# Records its command line, then runs the real uv, so that .env is parsed as for the application.
REAL_UV = f'#!/bin/sh\nprintf "%s\\n" "uv $*" >>"$CALLS"\nexec "{UV}" "$@"\n'
PREFLIGHT = "uv run --no-project --env-file .env -- true"
# Like STUB_UV, but the .env preflight prints $PREFLIGHT_STDERR and $PREFLIGHT_STDOUT and exits
# with $PREFLIGHT_STATUS.
PREFLIGHT_UV = """#!/bin/sh
printf '%s\\n' "uv $*" >>"$CALLS"
case "$*" in
  *" -- true")
    printf '%s' "$PREFLIGHT_STDERR" >&2
    printf '%s' "$PREFLIGHT_STDOUT"
    exit "${PREFLIGHT_STATUS:-0}"
    ;;
  *" printenv "*) for last; do :; done; printenv "$last" ;;
esac
"""


def _read_settings_traced(
    tmp_path: Path, trace: bool, uv: str, env: dict[str, str], dotenv: str = ""
) -> tuple[subprocess.CompletedProcess, list[str]]:
    work = tmp_path / "work"
    work.mkdir()
    (work / ".env").write_text(dotenv)
    result, calls = _run(
        tmp_path,
        f'cd "{work}"; {"set -x; " if trace else ""}read_settings; echo "model=$INFERENCE_MODEL"',
        env={"UV_CACHE_DIR": str(tmp_path / "uv-cache"), "UV_OFFLINE": "1", **env},
        stubs={**STUBS, "uv": uv},
    )
    return result, _calls_of(calls, "uv")


@pytest.mark.skipif(UV is None, reason="needs uv")
@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize(
    "line",
    [
        f"INFERENCE_API_KEY=sk-{SECRET} with spaces",
        f'INFERENCE_API_KEY=sk-{SECRET}"unbalanced',
        f"INFERENCE_API_KEY='sk-{SECRET}",
    ],
)
def test_malformed_dotenv_fails_without_showing_its_lines(
    tmp_path: Path, line: str, trace: bool
) -> None:
    dotenv = f"GPU_BACKEND=none\n{line}\n"
    # Exported settings would let startup continue if the preflight missed the malformed line.
    env = {**SETTINGS, "INFERENCE_BASE_URL": "https://inference.example/v1"}

    result, uv_calls = _read_settings_traced(tmp_path, trace, REAL_UV, env, dotenv)

    assert result.returncode == 1
    assert "uv could not read .env" in result.stderr
    assert SECRET not in result.stdout + result.stderr
    assert uv_calls == [PREFLIGHT.removeprefix("uv ")]


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize(
    "preflight",
    [
        {"PREFLIGHT_STDERR": f"note: unfamiliar wording about {SECRET}"},
        {"PREFLIGHT_STDOUT": SECRET},
        {"PREFLIGHT_STATUS": "2"},
    ],
    ids=["unexpected-diagnostic", "unexpected-stdout", "nonzero-status"],
)
def test_dotenv_preflight_fails_on_any_output_or_failure(
    tmp_path: Path, preflight: dict[str, str], trace: bool
) -> None:
    result, uv_calls = _read_settings_traced(
        tmp_path, trace, PREFLIGHT_UV, {**SETTINGS, **preflight}
    )

    assert result.returncode == 1
    assert "uv could not read .env" in result.stderr
    assert "model=" not in result.stdout
    assert SECRET not in result.stdout + result.stderr
    assert uv_calls == [PREFLIGHT.removeprefix("uv ")]


def test_silent_dotenv_preflight_reads_the_settings(tmp_path: Path) -> None:
    result, uv_calls = _read_settings_traced(tmp_path, False, PREFLIGHT_UV, SETTINGS)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "model=test-model"
    assert uv_calls[0] == PREFLIGHT.removeprefix("uv ")
    assert len(uv_calls) > 1


@pytest.mark.skipif(UV is None, reason="needs uv")
def test_exported_variables_take_precedence_over_dotenv(tmp_path: Path) -> None:
    dotenv = "INFERENCE_MODEL=dotenv-model\nGPU_BACKEND=none\n"
    dotenv += "INFERENCE_BASE_URL=https://inference.example/v1\n"

    result, _ = _read_settings_traced(
        tmp_path, False, REAL_UV, {"INFERENCE_MODEL": "exported-model"}, dotenv
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("model=exported-model")
