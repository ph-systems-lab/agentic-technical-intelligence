"""Tests of the Prometheus and Grafana services in ``compose.yaml``."""

import http.server
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import pytest
import yaml

from agentic_technical_intelligence.investigations.metrics import record_claim
from agentic_technical_intelligence.worker.main import start_metrics_server

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(not shutil.which("docker"), reason="needs Docker Compose")


PROMETHEUS_DIR = ROOT / "monitoring" / "prometheus"
# The jobs with static targets on the host, which on macOS run outside Docker's VM. The worker job
# reads its targets from a file; see WORKER_TARGETS_SD.
HOST_JOBS = ("inference", "api")
WORKER_TARGETS_SD = [{"files": ["/etc/prometheus/targets/workers.json"], "refresh_interval": "30s"}]


def _compose_command(env: dict[str, str]) -> list[str]:
    # Like scripts/run_local_mac.sh: the Compose plugin, else the standalone docker-compose, found
    # on this process's PATH because env's PATH may not include it.
    try:
        plugin = subprocess.run(
            ["docker", "compose", "version"], env=env, capture_output=True, timeout=30
        )
        if plugin.returncode == 0:
            return ["docker", "compose"]
    except OSError:
        pass
    standalone = shutil.which("docker-compose")
    if standalone is None:
        pytest.skip("needs Docker Compose")
    return [standalone]


def _compose_config(
    tmp_path: Path, *args: str, env: dict[str, str] | None = None
) -> dict[str, Any]:
    # An empty env file, so that the developer's .env cannot affect the result.
    env_file = tmp_path / "empty.env"
    env_file.touch()
    compose_env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "HOME": str(tmp_path),
        "POSTGRES_USER": "u",
        "POSTGRES_PASSWORD": "p",
        "POSTGRES_DB": "d",
        **(env or {}),
    }
    result = subprocess.run(
        [
            *_compose_command(compose_env),
            "--env-file",
            env_file,
            *args,
            "config",
            "--format",
            "json",
        ],
        cwd=ROOT,
        env=compose_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)["services"]


def test_monitoring_services_start_only_with_their_profile(tmp_path: Path) -> None:
    default_services = _compose_config(tmp_path)
    monitoring_services = _compose_config(tmp_path, "--profile", "monitoring")

    assert "prometheus" not in default_services
    assert "grafana" not in default_services
    assert {"prometheus", "grafana"} <= monitoring_services.keys()


def test_monitoring_services_listen_on_loopback_only(tmp_path: Path) -> None:
    services = _compose_config(tmp_path, "--profile", "monitoring")
    prometheus, grafana = services["prometheus"], services["grafana"]

    for service in (prometheus, grafana):
        assert service["network_mode"] == "host"
        assert "ports" not in service
    assert "--web.listen-address=127.0.0.1:9090" in prometheus["command"]
    assert grafana["environment"]["GF_SERVER_HTTP_ADDR"] == "127.0.0.1"


@pytest.mark.parametrize("service", ["gpu-metrics-rocm", "gpu-metrics-cuda"])
def test_gpu_metrics_services_start_only_with_their_profile(tmp_path: Path, service: str) -> None:
    default_services = _compose_config(tmp_path, "--profile", "monitoring")
    gpu_services = _compose_config(tmp_path, "--profile", service)

    assert service not in default_services
    assert service in gpu_services


def test_gpu_metrics_services_listen_on_loopback_only(tmp_path: Path) -> None:
    services = _compose_config(
        tmp_path, "--profile", "gpu-metrics-rocm", "--profile", "gpu-metrics-cuda"
    )
    rocm, cuda = services["gpu-metrics-rocm"], services["gpu-metrics-cuda"]

    for service in (rocm, cuda):
        assert service["network_mode"] == "host"
        assert "ports" not in service
    assert "--web.listen-address=127.0.0.1:9100" in rocm["command"]
    assert "--address=127.0.0.1:9400" in cuda["command"]


def test_gpu_metrics_exporters_are_scraped() -> None:
    config = (ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text()

    assert '- targets: ["127.0.0.1:9100", "127.0.0.1:9400"]' in config


def test_inference_and_gpu_jobs_are_scraped_every_two_seconds() -> None:
    config = (ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text()
    # Each job's lines, from its job_name to the next job's.
    jobs = {
        section.split("\n", 1)[0].strip(): section for section in config.split("- job_name:")[1:]
    }

    for name in ("inference", "gpu"):
        assert "scrape_interval: 2s" in jobs[name]
        assert "scrape_timeout: 2s" in jobs[name]
    for name in ("prometheus", "api", "worker"):
        assert "scrape_interval" not in jobs[name]


def _scrape_jobs(name: str) -> dict[str, dict[str, Any]]:
    config = yaml.safe_load((PROMETHEUS_DIR / name).read_text())
    return {job["job_name"]: job for job in config["scrape_configs"]}


def _targets(job: dict[str, Any]) -> list[str]:
    return [target for group in job["static_configs"] for target in group["targets"]]


def _prometheus_mount(
    tmp_path: Path,
    env: dict[str, str] | None = None,
    target: str = "/etc/prometheus/prometheus.yml",
) -> str:
    service = _compose_config(tmp_path, "--profile", "monitoring", env=env)["prometheus"]
    (source,) = [volume["source"] for volume in service["volumes"] if volume["target"] == target]
    return source


def test_prometheus_mounts_the_linux_configuration_by_default(tmp_path: Path) -> None:
    assert _prometheus_mount(tmp_path) == str(PROMETHEUS_DIR / "prometheus.yml")


def test_prometheus_configuration_can_be_selected_for_macos(tmp_path: Path) -> None:
    source = _prometheus_mount(tmp_path, {"PROMETHEUS_CONFIG": "prometheus-mac.yml"})

    assert source == str(PROMETHEUS_DIR / "prometheus-mac.yml")


def test_linux_configuration_scrapes_the_host_loopback_address() -> None:
    jobs = _scrape_jobs("prometheus.yml")

    assert _targets(jobs["inference"]) == ["127.0.0.1:8002"]
    assert _targets(jobs["api"]) == ["127.0.0.1:8000"]
    assert jobs["worker"]["file_sd_configs"] == WORKER_TARGETS_SD
    assert "static_configs" not in jobs["worker"]


def test_prometheus_mounts_the_default_worker_targets_for_standalone_monitoring(
    tmp_path: Path,
) -> None:
    source = _prometheus_mount(tmp_path, target="/etc/prometheus/targets")

    assert source == str(PROMETHEUS_DIR / "targets")
    # As before file-based discovery: workers 1 to 4, on the Linux host's loopback address.
    default = json.loads((PROMETHEUS_DIR / "targets" / "workers.json").read_text())
    assert default == [{"targets": [f"127.0.0.1:{9100 + n}" for n in range(1, 5)]}]


def test_prometheus_mounts_the_worker_targets_of_the_launchers(tmp_path: Path) -> None:
    generated = PROMETHEUS_DIR / "generated"
    env = {"PROMETHEUS_TARGETS_DIR": str(generated)}

    assert _prometheus_mount(tmp_path, env, target="/etc/prometheus/targets") == str(generated)


def test_mac_configuration_matches_linux_except_for_the_host_address() -> None:
    linux, mac = _scrape_jobs("prometheus.yml"), _scrape_jobs("prometheus-mac.yml")
    # GPU exporters run on Linux only.
    del linux["gpu"]
    for name in HOST_JOBS:
        for group in linux[name]["static_configs"]:
            group["targets"] = [
                target.replace("127.0.0.1:", "host.docker.internal:") for target in group["targets"]
            ]

    assert mac == linux
    # Prometheus itself runs in Docker's VM, where 127.0.0.1 is its own address.
    assert _targets(mac["prometheus"]) == ["127.0.0.1:9090"]


def test_mac_configuration_has_the_same_global_settings_as_linux() -> None:
    linux = yaml.safe_load((PROMETHEUS_DIR / "prometheus.yml").read_text())
    mac = yaml.safe_load((PROMETHEUS_DIR / "prometheus-mac.yml").read_text())

    assert mac.keys() == linux.keys()
    assert mac["global"] == linux["global"]


def test_prometheus_on_macos_scrapes_a_worker_on_the_mac_loopback_address(
    tmp_path: Path,
) -> None:
    # The worker listens on the Mac's 127.0.0.1 only, as the launcher starts it; Prometheus runs
    # with compose.yaml's host networking in Docker's Linux VM and reaches it as
    # prometheus-mac.yml does.
    if sys.platform != "darwin":
        pytest.skip("checks Docker's VM networking on macOS")
    if not _succeeds(["docker", "info"], timeout=30):
        pytest.skip("needs a running Docker daemon")
    # Read directly, so that the test also runs with only the standalone docker-compose installed.
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["prometheus"]
    image = service["image"]
    if not _succeeds(["docker", "image", "inspect", image], timeout=30):
        pytest.skip(f"needs the {image} image")
    worker_port, prometheus_port = _free_port(), _free_port()
    config = tmp_path / "prometheus.yml"
    config.write_text(
        "scrape_configs:\n"
        "  - job_name: worker\n"
        "    scrape_interval: 1s\n"
        f"    static_configs: [{{targets: ['host.docker.internal:{worker_port}']}}]\n"
    )
    start_metrics_server(worker_port)
    name = f"ati-test-prometheus-{uuid.uuid4().hex[:8]}"
    # Copied rather than mounted: Docker's VM may not share the temporary directory.
    commands = [
        ["docker", "create", "--name", name, "--network", service["network_mode"], image]
        + ["--config.file=/etc/prometheus/prometheus.yml"]
        + [f"--web.listen-address=127.0.0.1:{prometheus_port}"],
        ["docker", "cp", str(config), f"{name}:/etc/prometheus/prometheus.yml"],
        ["docker", "start", name],
    ]
    # Queried inside the container, so that the test does not depend on port forwarding to the Mac.
    query = f"http://127.0.0.1:{prometheus_port}/api/v1/query?query=up"
    try:
        for command in commands:
            step = subprocess.run(command, capture_output=True, text=True, timeout=60)
            assert step.returncode == 0, step.stderr
        deadline = time.monotonic() + 60
        while True:
            result = subprocess.run(
                ["docker", "exec", name, "wget", "-q", "-O", "-", query],
                capture_output=True,
                text=True,
                timeout=30,
            )
            samples = json.loads(result.stdout)["data"]["result"] if result.returncode == 0 else []
            if samples and samples[0]["value"][1] == "1":
                break
            assert time.monotonic() < deadline, f"Prometheus did not scrape the worker: {samples}"
            time.sleep(1)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)


def test_counters_first_seen_after_an_event_are_counted_from_zero(tmp_path: Path) -> None:
    services = _compose_config(tmp_path, "--profile", "monitoring")

    assert "--enable-feature=created-timestamp-zero-ingestion" in services["prometheus"]["command"]


def test_nvidia_exporter_collects_at_the_scrape_interval(tmp_path: Path) -> None:
    services = _compose_config(tmp_path, "--profile", "gpu-metrics-cuda")

    # DCGM's default collection interval is 30 seconds; the gpu job is scraped every 2.
    assert "--collect-interval=2000" in services["gpu-metrics-cuda"]["command"]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _prometheus_value(port: int, query: str) -> float | None:
    url = f"http://127.0.0.1:{port}/api/v1/query?" + urllib.parse.urlencode({"query": query})
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            result = json.load(response)["data"]["result"]
    except OSError:
        return None
    return float(result[0]["value"][1]) if result else None


def _succeeds(command: list[str], timeout: float) -> bool:
    try:
        return subprocess.run(command, capture_output=True, timeout=timeout).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _wait_for(port: int, query: str, minimum: float, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while (_prometheus_value(port, query) or 0) < minimum:
        if time.monotonic() > deadline:
            return False
        time.sleep(0.5)
    return True


class _Ok(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass


def _host_network_shares_loopback(image: str, probe: str = "wget", port: int | None = None) -> bool:
    """Whether a host-networked container reaches a server on this machine's loopback address.

    Checked with wget in the image, without Prometheus, so that a Prometheus failure cannot pass
    for missing capability. The capability is missing with rootless Docker, or Docker Desktop
    without host networking: wget then cannot connect. Any other failure, such as Docker failing to
    start the container or the probe executable missing, fails the test.

    Args:
        image: The image to run the probe in.
        probe: The probe executable; other values test this function.
        port: The port to connect to instead of the test server's; other values test this
            function.

    Raises:
        AssertionError: If the probe itself failed.
    """
    server = http.server.HTTPServer(("127.0.0.1", 0), _Ok)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{port or server.server_address[1]}/"
        command = ["docker", "run", "--rm", "--network", "host", "--entrypoint", probe, image]
        result = subprocess.run(
            [*command, "-q", "-O", "/dev/null", "-T", "10", url],
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.shutdown()
        server.server_close()
    if result.returncode == 0:
        return True
    # Docker's own exit codes for a container it could not start, or a command it could not run.
    if result.returncode not in (125, 126, 127) and "can't connect" in result.stderr:
        return False
    raise AssertionError(
        f"Networking probe failed with exit code {result.returncode}: {result.stderr[-500:]}"
    )


def _prometheus_service(tmp_path: Path) -> dict[str, Any]:
    """Returns compose.yaml's Prometheus service, or skips the test unless this machine can run it
    as the test needs."""
    if sys.platform != "linux":
        pytest.skip("needs Docker host networking that shares the loopback address, as on Linux")
    if not shutil.which("docker") or not _succeeds(["docker", "info"], timeout=30):
        pytest.skip("needs a running Docker daemon")
    service = _compose_config(tmp_path, "--profile", "monitoring")["prometheus"]
    image = service["image"]
    if not _succeeds(["docker", "image", "inspect", image], timeout=30) and not _succeeds(
        ["docker", "pull", image], timeout=300
    ):
        pytest.skip(f"needs the {image} image")
    if not _host_network_shares_loopback(image):
        pytest.skip("Docker host networking does not share this machine's loopback address")
    return service


def _claims_counted_by_prometheus(
    tmp_path: Path, service: dict[str, Any], extra_flags: tuple[str, ...] = ()
) -> float | None:
    """Records a worker claim, then starts Prometheus with the service's command plus extra_flags
    against the worker's metrics server, and returns increase() of the claim counter once
    Prometheus has scraped it. Fails if Prometheus exits, its API does not answer, or it does not
    scrape the worker: this machine was checked to support all of that."""
    flags = [
        arg
        for arg in service["command"]
        if not arg.startswith(("--config.file", "--web.listen-address", "--storage."))
    ]
    worker_port, prometheus_port = _free_port(), _free_port()
    config = tmp_path / "prometheus.yml"
    config.write_text(
        "scrape_configs:\n"
        "  - job_name: worker\n"
        "    scrape_interval: 1s\n"
        f"    static_configs: [{{targets: ['127.0.0.1:{worker_port}']}}]\n"
    )
    start_metrics_server(worker_port)
    record_claim(recovered=False, queue_wait_seconds=1.0)
    name = f"ati-test-prometheus-{uuid.uuid4().hex[:8]}"
    started = subprocess.run(
        ["docker", "run", "-d", "--name", name, "--network", "host"]
        + ["-v", f"{config}:/etc/prometheus/prometheus.yml:ro", service["image"]]
        + ["--config.file=/etc/prometheus/prometheus.yml"]
        + [f"--web.listen-address=127.0.0.1:{prometheus_port}", *flags, *extra_flags],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert started.returncode == 0, started.stderr
    try:
        deadline = time.monotonic() + 60
        while _prometheus_value(prometheus_port, "vector(1)") is None:
            state = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Status}}", name],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout.strip()
            if state != "running" or time.monotonic() > deadline:
                logs = subprocess.run(
                    ["docker", "logs", "--tail", "5", name],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                raise AssertionError(
                    f"Prometheus API did not answer (container {state}): {logs.stderr[-500:]}"
                )
            time.sleep(0.5)
        assert _wait_for(prometheus_port, 'up{job="worker"}', 1, 30), (
            "Prometheus did not scrape the worker"
        )
        samples = 'count_over_time(ati_worker_job_claims_total{kind="new"}[10m])'
        assert _wait_for(prometheus_port, samples, 3, 30), "Prometheus did not scrape the worker"
        return _prometheus_value(
            prometheus_port, 'increase(ati_worker_job_claims_total{kind="new"}[1h])'
        )
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)


def test_worker_claim_before_the_first_scrape_is_counted(tmp_path: Path) -> None:
    # Runs the pinned Prometheus with compose.yaml's own command against a real worker metrics
    # server. Workers claim queued jobs at once, usually before Prometheus first scrapes them, so
    # the claim counter is first seen at a nonzero value. Without zero injection at the series'
    # creation time, increase() then reports 0 for that claim.
    service = _prometheus_service(tmp_path)

    claims = _claims_counted_by_prometheus(tmp_path, service)

    # The claim counter did not change after the first scrape, so only the zero recorded at its
    # creation time lets increase() count the claims made before it.
    assert claims is not None and claims >= 1


def test_prometheus_that_fails_to_start_fails_the_check_instead_of_skipping(
    tmp_path: Path,
) -> None:
    # docker run -d succeeds even if Prometheus exits at once, for example on an invalid flag.
    service = _prometheus_service(tmp_path)

    with pytest.raises(AssertionError, match="Prometheus API did not answer"):
        _claims_counted_by_prometheus(tmp_path, service, ("--no-such-flag",))


def test_networking_probe_skips_only_when_the_container_cannot_connect(tmp_path: Path) -> None:
    service = _prometheus_service(tmp_path)

    # Nothing listens on this port: what a container that does not share the loopback address sees.
    assert not _host_network_shares_loopback(service["image"], port=_free_port())
    with pytest.raises(AssertionError, match="exit code 127"):
        _host_network_shares_loopback(service["image"], probe="no-such-probe")
