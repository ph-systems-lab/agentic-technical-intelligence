"""Tests of the settings and database preparation steps of ``scripts/run_local_mac.sh``.

The script is sourced, which defines its functions without starting anything,
and its steps run with a stub ``uv`` that records each command instead of
running it; a stub worker reports that it is ready after a second. The real
``uv`` reads ``INFERENCE_PROVIDER``, as it does for the application.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_local_mac.sh"
STUB_UV = """#!/bin/sh
case "$*" in "run --no-project --env-file .env -- "*) exec "$REAL_UV" "$@" ;; esac
printf '%s\\n' "$*" >>"$CALLS"
if [ -n "$FAILING" ]; then
  case "$*" in *"$FAILING"*) echo "stub failure of $FAILING"; exit 1 ;; esac
fi
# A worker reports that it is ready a second after it starts.
case "$*" in *" -m agentic_technical_intelligence.worker")
  sleep 1
  echo "Worker started; polling for queued jobs."
  sleep 2 ;;
esac
"""
SEED_SCRIPTS = [
    "seed_demo_engineers",
    "seed_api_authentication",
    "seed_import_diagnostics",
    "seed_service_incidents",
    "seed_synthetic",
]
VALID_ENV = """\
INFERENCE_MODEL=mlx-community/Qwen3-8B-4bit
INFERENCE_BASE_URL=http://127.0.0.1:8002/v1
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006
"""

REAL_UV = shutil.which("uv") or "uv"

pytestmark = pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("uv")), reason="run_local_mac.sh needs bash and uv"
)


def _run(
    tmp_path: Path,
    command: str,
    failing: str = "",
    env_file: str = VALID_ENV,
    env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess, list]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(STUB_UV)
    uv.chmod(0o755)
    calls = tmp_path / "calls"
    calls.touch()
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / ".env").write_text(env_file)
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
        cwd=work_dir,
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "CALLS": str(calls),
            "FAILING": failing,
            "REAL_UV": REAL_UV,
            # The interpreter the real uv runs, so that it never looks for or downloads another.
            "UV_PYTHON": sys.executable,
            **(env or {}),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result, calls.read_text().splitlines()


def test_sourcing_the_script_starts_nothing(tmp_path: Path) -> None:
    result, calls = _run(tmp_path, "true")

    assert result.returncode == 0, result.stderr
    assert calls == []


def test_synthetic_data_is_seeded_after_the_demo_seed_scripts(tmp_path: Path) -> None:
    result, calls = _run(tmp_path, "prepare_database")

    assert result.returncode == 0, result.stderr
    assert calls == [
        "sync --locked",
        "run --no-sync --env-file .env alembic upgrade head",
        *(f"run --no-sync --env-file .env python scripts/{script}.py" for script in SEED_SCRIPTS),
    ]


def test_startup_fails_when_synthetic_seeding_fails(tmp_path: Path) -> None:
    result, calls = _run(tmp_path, "prepare_database; echo continued", failing="seed_synthetic")

    assert result.returncode == 1
    assert "scripts/seed_synthetic.py failed." in result.stderr
    # The seed log is shown with the failure.
    assert "stub failure of seed_synthetic" in result.stderr
    assert "continued" not in result.stdout
    assert calls[-1] == "run --no-sync --env-file .env python scripts/seed_synthetic.py"


def test_settings_default_to_one_worker_and_local_phoenix(tmp_path: Path) -> None:
    result, _ = _run(
        tmp_path, 'read_settings; echo "$VLLM_PORT $NUM_WORKERS $MCP_PORT $PHOENIX_URL"'
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["8002", "1", "8001", "http://localhost:6006"]
    assert result.stderr == ""


def test_otlp_endpoint_with_traces_path_is_rejected(tmp_path: Path) -> None:
    env_file = VALID_ENV.replace(
        "OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006",
        "OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006/v1/traces",
    )

    result, _ = _run(tmp_path, "read_settings", env_file=env_file)

    assert result.returncode == 1
    assert "without /v1/traces" in result.stderr


def test_missing_otlp_endpoint_warns_that_tracing_is_disabled(tmp_path: Path) -> None:
    env_file = VALID_ENV.replace("OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006\n", "")

    result, _ = _run(tmp_path, "read_settings", env_file=env_file)

    assert result.returncode == 0, result.stderr
    assert "no traces reach Phoenix" in result.stderr


def test_failed_container_status_query_aborts_before_starting_anything(tmp_path: Path) -> None:
    # A compose stub that fails the status query and records every other call.
    compose = tmp_path / "compose"
    compose.write_text(
        '#!/bin/sh\ncase "$*" in *" ps "*) echo "daemon unreachable" >&2; exit 1 ;; esac\n'
        'printf \'%s\\n\' "$*" >>"$CALLS"\n'
    )
    compose.chmod(0o755)

    result, calls = _run(
        tmp_path,
        f'COMPOSE=("{compose}"); start_containers; echo "started: ${{STARTED_CONTAINERS[*]}}"',
    )

    assert result.returncode == 1
    assert "Could not list this project's running Docker Compose containers" in result.stderr
    assert "daemon unreachable" in result.stderr
    assert "started:" not in result.stdout
    assert calls == []


@pytest.mark.parametrize(
    "base_url",
    ["http://127.0.0.1:8000/v1", "https://inference.example.com/v1", ""],
)
def test_inference_url_must_be_a_local_port_other_than_the_api(
    tmp_path: Path, base_url: str
) -> None:
    env_file = VALID_ENV.replace("http://127.0.0.1:8002/v1", base_url)

    result, _ = _run(tmp_path, "read_settings", env_file=env_file)

    assert result.returncode == 1
    assert "INFERENCE_BASE_URL" in result.stderr


REMOTE_ENV = """\
INFERENCE_PROVIDER=openai_compatible
INFERENCE_MODEL=gpt-test
INFERENCE_BASE_URL=https://inference.example.com/v1
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006
"""
# Records curl calls, so that a test can show that nothing polls an inference server, and stubs
# pgrep, so that no worker appears to be running.
STUB_CURL = '#!/bin/sh\nprintf \'%s\\n\' "curl $*" >>"$CALLS"\nexit 7\n'
WORKER = "run --no-sync --env-file .env python -m agentic_technical_intelligence.worker"


def _run_remote(
    tmp_path: Path, command: str, failing: str = "", env_file: str = REMOTE_ENV
) -> tuple[subprocess.CompletedProcess, list]:
    stub_dir = tmp_path / "bin-stubs"
    stub_dir.mkdir()
    for name, content in {"curl": STUB_CURL, "pgrep": "#!/bin/sh\nexit 1\n"}.items():
        (stub_dir / name).write_text(content)
        (stub_dir / name).chmod(0o755)
    return _run(
        tmp_path,
        f'PATH="{stub_dir}:$PATH"; read_settings; {command}',
        failing=failing,
        env_file=env_file,
    )


@pytest.mark.parametrize(
    ("provider", "remote"), [("", False), ("vllm", False), ("openai_compatible", True)]
)
def test_inference_provider_selects_the_inference_mode(
    tmp_path: Path, provider: str, remote: bool
) -> None:
    env_file = REMOTE_ENV if remote else f"INFERENCE_PROVIDER={provider}\n{VALID_ENV}"

    result, _ = _run(
        tmp_path,
        'read_settings; inference_is_remote && echo remote || echo local; echo "[$VLLM_PORT]"',
        env_file=env_file,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == (["remote", "[]"] if remote else ["local", "[8002]"])


def test_unknown_inference_provider_is_rejected(tmp_path: Path) -> None:
    result, _ = _run(
        tmp_path, "read_settings", env_file=REMOTE_ENV.replace("openai_compatible", "openai")
    )

    assert result.returncode == 1
    assert "INFERENCE_PROVIDER must be vllm to use vLLM Metal" in result.stderr
    assert "openai_compatible" in result.stderr


@pytest.mark.parametrize(
    ("env_file", "exported", "expected"),
    [
        (VALID_ENV, "openai_compatible", "remote"),
        (f"INFERENCE_PROVIDER=openai_compatible\n{VALID_ENV}", "vllm", "local"),
        # An exported empty value overrides .env too, and means the default, vllm.
        (f"INFERENCE_PROVIDER=openai_compatible\n{VALID_ENV}", "", "local"),
    ],
)
def test_exported_provider_takes_precedence_over_env_file(
    tmp_path: Path, env_file: str, exported: str, expected: str
) -> None:
    result, _ = _run(
        tmp_path,
        "read_settings; inference_is_remote && echo remote || echo local",
        env_file=env_file,
        env={"INFERENCE_PROVIDER": exported},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


@pytest.mark.parametrize(
    "line",
    [
        'INFERENCE_PROVIDER="  openai_compatible "',
        "export INFERENCE_PROVIDER=openai_compatible",
        "INFERENCE_PROVIDER='openai_compatible'",
    ],
)
def test_provider_is_normalized_as_the_application_sees_it(tmp_path: Path, line: str) -> None:
    result, _ = _run(
        tmp_path,
        'read_settings; echo "[$INFERENCE_PROVIDER]"',
        env_file=f"{line}\n{VALID_ENV}",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[openai_compatible]"


@pytest.mark.parametrize(
    "value",
    [" openai_compatible\t", "\nopenai_compatible\t\n", "\u00a0openai_compatible\u00a0"],
)
def test_exported_whitespace_is_stripped_too(tmp_path: Path, value: str) -> None:
    # The application strips any surrounding whitespace, as str.strip() does, newlines and
    # nonbreaking spaces included, whatever the shell's locale.
    result, _ = _run(
        tmp_path,
        'read_settings; echo "[$INFERENCE_PROVIDER]"',
        env={"INFERENCE_PROVIDER": value, "LC_ALL": "C"},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[openai_compatible]"


def test_invalid_provider_value_is_not_shown(tmp_path: Path) -> None:
    # .env can set the provider from another variable, such as a secret, by mistake.
    secret = "sk-expanded-secret-0c3f"
    env_file = (
        f"INFERENCE_API_KEY={secret}\n"
        "INFERENCE_PROVIDER=${INFERENCE_API_KEY}\n"
        f"{REMOTE_ENV.replace('INFERENCE_PROVIDER=openai_compatible', '')}"
    )

    result, _ = _run(tmp_path, "read_settings", env_file=env_file)

    assert result.returncode == 1
    assert "INFERENCE_PROVIDER must be vllm to use vLLM Metal, or openai_compatible" in (
        result.stderr
    )
    assert secret not in result.stdout + result.stderr


def test_unparsable_env_file_fails_without_showing_it(tmp_path: Path) -> None:
    # uv would warn with the file's contents, then ignore the whole file.
    secret = "sk-unterminated-secret-5be2"
    env_file = f'INFERENCE_API_KEY="{secret}\n{REMOTE_ENV}'

    result, _ = _run(tmp_path, "read_settings; echo continued", env_file=env_file)

    assert result.returncode == 1
    assert "uv could not read .env" in result.stderr
    assert secret not in result.stdout + result.stderr
    assert "continued" not in result.stdout


def test_remote_inference_needs_no_vllm_metal(tmp_path: Path) -> None:
    # HOME is the test's directory, so vLLM Metal is not installed.
    result, _ = _run(
        tmp_path, "read_settings; check_inference_prerequisites; echo ok", env_file=REMOTE_ENV
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_local_inference_still_needs_vllm_metal(tmp_path: Path) -> None:
    result, _ = _run(tmp_path, "read_settings; check_inference_prerequisites")

    assert result.returncode == 1
    assert "vLLM Metal not found" in result.stderr


def test_remote_inference_has_no_local_inference_port(tmp_path: Path) -> None:
    result, _ = _run(tmp_path, "read_settings; application_ports", env_file=REMOTE_ENV)

    assert result.returncode == 0, result.stderr
    assert "inference server" not in result.stdout
    assert "8000 the API" in result.stdout


def test_local_inference_port_is_still_an_application_port(tmp_path: Path) -> None:
    result, _ = _run(tmp_path, "read_settings; application_ports")

    assert result.returncode == 0, result.stderr
    assert "8002 the inference server (INFERENCE_BASE_URL)" in result.stdout


def test_remote_inference_starts_nothing(tmp_path: Path) -> None:
    result, calls = _run_remote(
        tmp_path, 'start_inference; echo "pids [${STARTED_PIDS[*]}] vllm [$VLLM_PID]"'
    )

    assert result.returncode == 0, result.stderr
    assert "using the remote endpoint" in result.stdout
    assert "pids [] vllm []" in result.stdout
    assert calls == []


def test_remote_workers_start_one_by_one_once_ready_without_vllm(tmp_path: Path) -> None:
    # Each stub worker reports that it is ready a second after it starts.
    result, calls = _run_remote(
        tmp_path,
        'start_inference; start_workers; cat "$LOG_DIR"/worker-*.log',
        env_file=REMOTE_ENV + "NUM_WORKERS=2\n",
    )

    assert result.returncode == 0, result.stderr
    assert "vLLM" not in result.stdout
    assert "The inference server serves" not in result.stdout
    assert "Starting 2 worker(s)" in result.stdout
    # Nothing polls an inference server, and each worker is started once.
    assert calls == [WORKER, WORKER]
    # start_workers returned only once both workers were ready.
    assert result.stdout.count("Worker started; polling for queued jobs.") == 2


def test_remote_worker_startup_failure_stops_and_cleans_up(tmp_path: Path) -> None:
    # Workers exit at startup, as they do when the INFERENCE_* settings are invalid.
    compose = tmp_path / "compose"
    compose.write_text(
        STUB_COMPOSE.replace("@RUNNING@", "postgres")
        .replace("@LATER@", "postgres")
        .replace("@UP_SECONDS@", "")
    )
    compose.chmod(0o755)

    result, calls = _run_remote(
        tmp_path,
        f'COMPOSE=("{compose}"); trap cleanup EXIT; start_containers; start_inference;'
        " start_workers; echo continued",
        failing="agentic_technical_intelligence.worker",
        env_file=REMOTE_ENV + "NUM_WORKERS=2\n",
    )

    assert result.returncode == 1
    # The end of the worker's log, which gives the reason, is shown.
    assert "stub failure of agentic_technical_intelligence.worker" in result.stderr
    assert "worker-1 stopped during startup" in result.stderr
    assert "continued" not in result.stdout
    # The second worker is not started.
    assert calls.count(WORKER) == 1
    assert [call for call in calls if call.startswith("compose")] == [
        "compose --profile demo --profile monitoring ps --status running --services",
        "compose --profile demo up -d --wait postgres keycloak phoenix",
        # PostgreSQL was already running, so it keeps running.
        "compose --profile demo --profile monitoring rm --stop --force keycloak phoenix",
    ]


# A compose stub that records its arguments, lists the services in @RUNNING@ for the first `ps` and
# in @LATER@ for later ones (or fails them if it is FAIL), fails calls that contain $FAILING, and
# makes monitoring `up` sleep for @UP_SECONDS@, recording its PID first.
STUB_COMPOSE = """#!/bin/sh
printf '%s\\n' "compose $*" >>"$CALLS"
case "$*" in *" ps -q prometheus") echo prometheus-id; exit ;; esac
case "$*" in *" ps "*)
  if [ ! -e "$CALLS.ps" ]; then printf '%s\\n' @RUNNING@
  elif [ "@LATER@" = FAIL ]; then exit 1
  else printf '%s\\n' @LATER@; fi
  touch "$CALLS.ps"; exit ;;
esac
if [ -n "$FAILING" ]; then
  case "$*" in *"$FAILING"*) exit 1 ;; esac
fi
case "$*" in *"monitoring up"*)
  if [ -n "@UP_SECONDS@" ]; then echo $$ >"@UP_PID@"; sleep "@UP_SECONDS@"; fi ;;
esac
"""
MONITORING_UP = "compose --profile monitoring up -d --wait --wait-timeout 120 --no-deps"
MONITORING_PS = "compose --profile monitoring ps --status running --services"
STATE = 'echo "$GRAFANA_RUNNING [${STARTED_CONTAINERS[*]}]"'
# A docker stub that records its arguments; the running Prometheus container mounts the worker
# targets the script writes, or @MOUNT@ if set.
STUB_DOCKER = """#!/bin/sh
printf '%s\\n' "docker $*" >>"$CALLS"
case "$*" in "inspect "*) if [ -n '@MOUNT@' ]; then echo '@MOUNT@'
  else echo "$PROMETHEUS_TARGETS_DIR"; fi ;;
esac
"""


def _run_monitoring(
    tmp_path: Path,
    command: str,
    running: str = "",
    failing: str = "",
    env_file: str = VALID_ENV,
    up_seconds: str = "",
    running_later: str | None = None,
    prometheus_mount: str = "",
) -> tuple[subprocess.CompletedProcess, list]:
    compose = tmp_path / "compose"
    compose.write_text(
        STUB_COMPOSE.replace("@RUNNING@", running)
        .replace("@LATER@", running if running_later is None else running_later)
        .replace("@UP_SECONDS@", up_seconds)
        .replace("@UP_PID@", str(tmp_path / "up.pid"))
    )
    compose.chmod(0o755)
    # curl answers Grafana's health check, unless the check is the failing call.
    curl = tmp_path / "bin-curl"
    curl.mkdir()
    (curl / "curl").write_text(f"#!/bin/sh\nexit {1 if failing == 'api/dashboards' else 0}\n")
    (curl / "curl").chmod(0o755)
    (curl / "docker").write_text(STUB_DOCKER.replace("@MOUNT@", prometheus_mount))
    (curl / "docker").chmod(0o755)
    return _run(
        tmp_path,
        f'PATH="{curl}:$PATH"; COMPOSE=("{compose}"); read_settings; start_containers; {command}',
        failing="" if failing == "api/dashboards" else failing,
        env_file=env_file,
    )


def test_monitoring_is_started_and_only_the_containers_it_started_are_removed(
    tmp_path: Path,
) -> None:
    result, calls = _run_monitoring(
        tmp_path,
        "start_monitoring; remove_containers; print_ready",
        running="postgres grafana",
    )

    assert result.returncode == 0, result.stderr
    # The running Grafana is neither passed to Compose, which could recreate it if its
    # configuration changed, nor removed.
    assert calls == [
        "compose --profile demo --profile monitoring ps --status running --services",
        "compose --profile demo up -d --wait postgres keycloak phoenix",
        MONITORING_PS,
        f"{MONITORING_UP} prometheus",
        "compose --profile demo --profile monitoring rm --stop --force keycloak phoenix prometheus",
    ]
    assert "Metrics: http://localhost:3000" in result.stdout


def test_running_monitoring_is_only_checked(tmp_path: Path) -> None:
    result, calls = _run_monitoring(
        tmp_path,
        f"start_monitoring; {STATE}",
        running="postgres keycloak phoenix prometheus grafana",
    )

    assert result.returncode == 0, result.stderr
    assert not any("monitoring up" in call for call in calls)
    assert result.stdout.strip().splitlines()[-1] == "true []"
    assert PROMETHEUS_CONFIG_CHECK in calls
    assert "does not use" not in result.stderr
    assert calls[-2:] == [TARGETS_CHECK, TARGETS_MOUNT_CHECK]
    assert "worker targets" not in result.stderr


PROMETHEUS_CONFIG_CHECK = (
    "compose --profile monitoring exec -T prometheus"
    " grep -qF host.docker.internal /etc/prometheus/prometheus.yml"
)
# Finds the running Prometheus container; then docker inspects the source of its targets mount.
TARGETS_CHECK = "compose --profile monitoring ps -q prometheus"
TARGETS_MOUNT_CHECK = (
    'docker inspect --format {{range .Mounts}}{{if eq .Destination "/etc/prometheus/targets"}}'
    "{{.Source}}{{end}}{{end}} prometheus-id"
)


def test_compose_mounts_the_mac_prometheus_configuration(tmp_path: Path) -> None:
    # Exported, so that Compose, a child process, sees it.
    result, _ = _run(tmp_path, "bash -c 'echo \"$PROMETHEUS_CONFIG\"'")

    assert result.returncode == 0, result.stderr
    config = result.stdout.strip()
    assert config == "prometheus-mac.yml"
    assert (ROOT / "monitoring" / "prometheus" / config).is_file()


def test_running_prometheus_with_another_configuration_only_warns(tmp_path: Path) -> None:
    result, calls = _run_monitoring(
        tmp_path,
        f"start_monitoring; {STATE}",
        running="postgres keycloak phoenix prometheus grafana",
        failing="exec -T prometheus",
    )

    assert result.returncode == 0, result.stderr
    assert PROMETHEUS_CONFIG_CHECK in calls
    assert "does not use monitoring/prometheus/prometheus-mac.yml" in result.stderr
    assert "rm --stop --force prometheus" in result.stderr
    # The same fix also gives it the worker targets, so only one warning is shown.
    assert TARGETS_CHECK not in calls
    # Neither recreated nor removed; Grafana is still used.
    assert not any("monitoring up" in call for call in calls)
    assert result.stdout.strip().splitlines()[-1] == "true []"


def test_prometheus_started_by_the_script_is_not_checked(tmp_path: Path) -> None:
    _, calls = _run_monitoring(tmp_path, "start_monitoring", running="postgres grafana")

    assert PROMETHEUS_CONFIG_CHECK not in calls
    assert TARGETS_CHECK not in calls


def test_monitoring_is_skipped_when_it_needs_an_application_port(tmp_path: Path) -> None:
    result, calls = _run_monitoring(
        tmp_path,
        f"start_monitoring; print_ready; {STATE}",
        env_file=VALID_ENV + "MCP_SERVER_PORT=3000\n",
    )

    assert result.returncode == 0, result.stderr
    assert "Port 3000, needed by grafana, is configured for MCP_SERVER_PORT" in result.stderr
    assert not any("monitoring up" in call for call in calls)
    assert "Metrics: unavailable; see the warnings above" in result.stdout
    assert result.stdout.strip().splitlines()[-1] == "false [postgres keycloak phoenix]"


def test_monitoring_that_exceeds_its_deadline_only_warns(tmp_path: Path) -> None:
    started = time.monotonic()
    result, _ = _run_monitoring(
        tmp_path,
        f"set -m; MONITORING_TIMEOUT=2; start_monitoring; {STATE}; echo continued",
        up_seconds="30",
    )

    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 15
    assert "continuing without metrics" in result.stderr
    assert "continued" in result.stdout
    up_pid = int((tmp_path / "up.pid").read_text())
    assert subprocess.run(["kill", "-0", str(up_pid)], capture_output=True).returncode != 0
    # The containers that may have started are this script's to remove on exit.
    assert "false [postgres keycloak phoenix prometheus grafana]" in result.stdout


def test_interrupted_monitoring_startup_is_stopped_and_cleaned_up(tmp_path: Path) -> None:
    started = time.monotonic()
    result, calls = _run_monitoring(
        tmp_path,
        "set -m; trap cleanup EXIT; trap 'exit 143' TERM; (sleep 1; kill -TERM $$) & "
        "start_monitoring; echo not-reached",
        up_seconds="30",
    )

    assert result.returncode == 143
    assert time.monotonic() - started < 15
    assert "not-reached" not in result.stdout
    up_pid = int((tmp_path / "up.pid").read_text())
    assert subprocess.run(["kill", "-0", str(up_pid)], capture_output=True).returncode != 0
    assert calls[-1] == (
        "compose --profile demo --profile monitoring rm --stop --force"
        " postgres keycloak phoenix prometheus grafana"
    )


def test_unreachable_grafana_only_warns(tmp_path: Path) -> None:
    result, _ = _run_monitoring(
        tmp_path,
        f"MONITORING_TIMEOUT=2; start_monitoring; {STATE}; echo continued",
        failing="api/dashboards",
    )

    assert result.returncode == 0, result.stderr
    assert "Grafana is not reachable" in result.stderr
    assert "continued" in result.stdout


def test_monitoring_failure_only_warns(tmp_path: Path) -> None:
    result, _ = _run_monitoring(
        tmp_path,
        'start_monitoring; print_ready; echo "running: $GRAFANA_RUNNING"',
        failing="prometheus grafana",
    )

    assert result.returncode == 0, result.stderr
    assert "continuing without metrics" in result.stderr
    assert "Metrics: unavailable; see the warnings above" in result.stdout
    assert "running: false" in result.stdout


def test_disabled_monitoring_is_not_started(tmp_path: Path) -> None:
    result, calls = _run_monitoring(
        tmp_path,
        "start_monitoring; print_ready",
        env_file=VALID_ENV + "MONITORING_ENABLED=false\n",
    )

    assert result.returncode == 0, result.stderr
    assert not any("monitoring up" in call for call in calls)
    assert "Metrics: disabled (MONITORING_ENABLED=false)" in result.stdout


def test_monitoring_status_is_refreshed_before_starting(tmp_path: Path) -> None:
    # Grafana starts while this script waits for the other containers, after their status query.
    result, calls = _run_monitoring(
        tmp_path,
        f"start_monitoring; {STATE}",
        running="postgres",
        running_later="postgres grafana",
    )

    assert result.returncode == 0, result.stderr
    assert calls[-2:] == [MONITORING_PS, f"{MONITORING_UP} prometheus"]
    # Neither passed to Compose, which could recreate it, nor removed on exit.
    assert result.stdout.strip().splitlines()[-1] == "true [keycloak phoenix prometheus]"


def test_failed_monitoring_status_query_skips_monitoring(tmp_path: Path) -> None:
    result, calls = _run_monitoring(
        tmp_path,
        f"start_monitoring; print_ready; {STATE}",
        running_later="FAIL",
    )

    assert result.returncode == 0, result.stderr
    assert "Could not list the running monitoring services" in result.stderr
    assert not any("monitoring up" in call for call in calls)
    assert "Metrics: unavailable; see the warnings above" in result.stdout
    assert result.stdout.strip().splitlines()[-1] == "false [postgres keycloak phoenix]"


def test_nothing_is_started_or_owned_once_the_deadline_passed(tmp_path: Path) -> None:
    result, calls = _run_monitoring(tmp_path, f"MONITORING_TIMEOUT=0; start_monitoring; {STATE}")

    assert result.returncode == 0, result.stderr
    assert not any("monitoring up" in call for call in calls)
    assert "false [postgres keycloak phoenix]" in result.stdout


def test_deadline_passing_after_the_ownership_check_still_attempts_the_start(
    tmp_path: Path,
) -> None:
    # The deadline passes between the check that records the containers as this script's and the
    # start. Cleanup removes only containers whose start was attempted, so Compose must still run,
    # not be stopped before it starts.
    result, calls = _run_monitoring(
        tmp_path,
        'eval "original_$(declare -f run_until)"; '
        'run_until() { [[ " $* " != *" up "* ]] || SECONDS=1000000; original_run_until "$@"; }; '
        f"start_monitoring; {STATE}",
    )

    assert result.returncode == 0, result.stderr
    assert f"{MONITORING_UP} prometheus grafana" in calls
    assert "[postgres keycloak phoenix prometheus grafana]" in result.stdout


def _worker_targets(tmp_path: Path) -> list[dict[str, list[str]]]:
    return json.loads((tmp_path / "targets" / "workers.json").read_text())


@pytest.mark.parametrize("workers", [1, 4, 12])
def test_worker_targets_are_written_for_each_worker_on_the_mac(
    tmp_path: Path, workers: int
) -> None:
    result, _ = _run_monitoring(
        tmp_path, "start_monitoring", env_file=VALID_ENV + f"NUM_WORKERS={workers}\n"
    )

    assert result.returncode == 0, result.stderr
    # host.docker.internal reaches the Mac's loopback address from Docker's VM.
    targets = [f"host.docker.internal:{9100 + n}" for n in range(1, workers + 1)]
    assert _worker_targets(tmp_path) == [{"targets": targets}]
    # Readable by Prometheus, which runs as another user, and without a leftover temporary file.
    assert (tmp_path / "targets" / "workers.json").stat().st_mode & 0o777 == 0o644
    assert [path.name for path in (tmp_path / "targets").iterdir()] == ["workers.json"]


def test_worker_targets_replace_those_of_an_earlier_run(tmp_path: Path) -> None:
    (tmp_path / "targets").mkdir()
    (tmp_path / "targets" / "workers.json").write_text(
        '[{"targets": ["host.docker.internal:9112"]}]\n'
    )

    result, _ = _run_monitoring(
        tmp_path, "start_monitoring", env_file=VALID_ENV + "NUM_WORKERS=2\n"
    )

    assert result.returncode == 0, result.stderr
    assert _worker_targets(tmp_path) == [
        {"targets": ["host.docker.internal:9101", "host.docker.internal:9102"]}
    ]


def test_compose_mounts_the_worker_targets_this_script_writes() -> None:
    # Sourced without the tests' override; exported, so that Compose, a child process, sees it.
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; bash -c \'echo "$PROMETHEUS_TARGETS_DIR"\'', "_", SCRIPT],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(ROOT / "monitoring" / "prometheus" / "generated")


def test_running_prometheus_with_another_targets_mount_only_warns(tmp_path: Path) -> None:
    # Another directory with the same targets as the script writes: only the mount shows that
    # Prometheus would not see a later change of NUM_WORKERS.
    other = tmp_path / "other-targets"
    other.mkdir()
    (other / "workers.json").write_text('[{"targets": ["host.docker.internal:9101"]}]\n')
    result, calls = _run_monitoring(
        tmp_path,
        f"start_monitoring; {STATE}",
        running="postgres keycloak phoenix prometheus grafana",
        prometheus_mount=str(other),
    )

    assert (tmp_path / "targets" / "workers.json").read_bytes() == (
        other / "workers.json"
    ).read_bytes()
    assert result.returncode == 0, result.stderr
    assert calls[-2:] == [TARGETS_CHECK, TARGETS_MOUNT_CHECK]
    assert "does not read the worker targets" in result.stderr
    assert "rm --stop --force prometheus" in result.stderr
    # Neither recreated nor removed; Grafana is still used.
    assert not any("monitoring up" in call for call in calls)
    assert result.stdout.strip().splitlines()[-1] == "true []"


def test_unwritable_worker_targets_only_warn(tmp_path: Path) -> None:
    # A file where the directory should be, so that it cannot be created.
    (tmp_path / "targets").write_text("")

    result, calls = _run_monitoring(
        tmp_path,
        f"start_monitoring; {STATE}",
        running="postgres keycloak phoenix prometheus grafana",
    )

    assert result.returncode == 0, result.stderr
    assert "Could not write the worker targets" in result.stderr
    # The running Prometheus is not checked against targets that do not exist.
    assert TARGETS_CHECK not in calls
    assert result.stdout.strip().splitlines()[-1] == "true []"
