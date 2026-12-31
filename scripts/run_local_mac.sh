#!/usr/bin/env bash
# Starts the complete local development stack on an Apple Silicon Mac in the foreground:
# PostgreSQL, Keycloak, Phoenix, Prometheus, and Grafana with Docker Compose, the migrations, demo
# data, and the synthetic dataset, vLLM Metal natively on macOS (Docker cannot use the Metal GPU)
# unless inference is remote, the API, the MCP server, the workers, and the frontend. Then it opens
# http://localhost:5173, Phoenix, and Grafana in the default browser; sign in as alice or ben.
#
#   scripts/run_local_mac.sh
#
# Local development and demos only (Apple Silicon macOS); scripts/run_local.sh is the Linux
# launcher. Settings come from .env, as for the manual steps in docs/local-development.md:
#
#   INFERENCE_PROVIDER  vllm (default) starts vLLM Metal with the two settings below. As for the
#                       application, an exported variable takes precedence over .env.
#                       openai_compatible uses the remote endpoint at INFERENCE_BASE_URL, such as
#                       a hosted provider: nothing is installed, started, or stopped for inference,
#                       and the workers validate the INFERENCE_* settings when they start.
#   INFERENCE_MODEL     Required. For vllm, an MLX model that vLLM Metal serves, such as
#                       mlx-community/Qwen3-8B-4bit.
#   INFERENCE_BASE_URL  For vllm, a loopback address other than the API's port 8000, such as
#                       http://127.0.0.1:8002/v1; vLLM Metal listens on its port.
#   NUM_WORKERS         Investigation worker processes; default 1. Each runs one investigation at a
#                       time.
#   OTEL_EXPORTER_OTLP_ENDPOINT
#                       The Phoenix base URL, http://127.0.0.1:6006, without /v1/traces. Empty
#                       disables tracing.
#   MONITORING_ENABLED  true (default) or false: whether to start and open Prometheus and Grafana.
#                       They need Docker Desktop's host networking; if they do not start or are
#                       unreachable, the script warns and continues without them. Apple Silicon GPU
#                       metrics are not collected.
#
# Optional environment variables of this script:
#
#   VLLM_METAL_VENV               vLLM Metal environment (default: ~/.venv-vllm-metal)
#   VLLM_GPU_MEMORY_UTILIZATION   share of unified memory vLLM may reserve (default: 0.6)
#   VLLM_MAX_MODEL_LEN            maximum context length (default: 16384)
#   VLLM_EXTRA_ARGS               extra `vllm serve` arguments, space-separated, for example
#                                 --reasoning-parser gemma4 for Gemma 4
#
# Services that are already running, such as PostgreSQL started by hand or a worker in a debugger,
# are reused and left running. Ctrl+C, termination, or a startup failure stops the processes and
# removes the containers this script started, keeping the PostgreSQL and Phoenix volumes and the
# downloaded models. Logs are written to ~/Library/Logs/ati-local/.

set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$HOME/Library/Logs/ati-local"
VLLM_METAL_VENV="${VLLM_METAL_VENV:-$HOME/.venv-vllm-metal}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.6}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-16384}"
API_URL="http://127.0.0.1:8000"
FRONTEND_URL="http://localhost:5173"
GRAFANA_URL="http://localhost:3000"
GRAFANA_DASHBOARD_URL="$GRAFANA_URL/d/ati-investigations"
# Includes the monitoring profile, so that its running containers are found and removed.
PROFILES=(--profile demo --profile monitoring)
# The Prometheus configuration that compose.yaml mounts: on macOS, Prometheus reaches the processes
# on the Mac through host.docker.internal; see monitoring/prometheus/prometheus-mac.yml.
export PROMETHEUS_CONFIG=prometheus-mac.yml
# Where this script writes the worker targets that Prometheus reads, which compose.yaml mounts; see
# write_worker_targets.
export PROMETHEUS_TARGETS_DIR="$ROOT/monitoring/prometheus/generated"
WORKER_TARGET_HOST=host.docker.internal
UV_RUN=(uv run --no-sync --env-file .env)

# Seconds to wait for each step.
PROCESS_TIMEOUT=60
# The first start downloads the model.
VLLM_TIMEOUT=1800
STOP_TIMEOUT=20
# Optional monitoring may take this long in total to start, including image pulls, before the stack
# starts without it. On a slow connection, pull its images first:
# docker compose --profile monitoring pull
MONITORING_TIMEOUT=120
RUN_UNTIL_GRACE=2

STARTED_PIDS=()
STARTED_NAMES=()
STARTED_CONTAINERS=()
COMPOSE=()
# The services running before this script started any; see start_containers.
RUNNING_SERVICES=""
# The monitoring startup command that run_until is waiting for.
STEP_PID=""
GRAFANA_RUNNING=false

info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWarning:\033[0m %s\n' "$*" >&2; }
fail() {
  printf '\033[1;31mError:\033[0m %s\n' "$*" >&2
  exit 1
}

show_log() {
  printf '\nLast lines of %s:\n' "$1" >&2
  tail -n 20 "$1" >&2 || true
}

# Reads a value from .env without executing the file.
env_value() {
  sed -n "s/^$1=//p" .env | tail -n 1 | sed -e "s/^[\"']//" -e "s/[\"']\$//"
}

port_pid() { lsof -nP -t -iTCP:"$1" -sTCP:LISTEN 2>/dev/null | head -n 1; }
pid_command() { ps -o command= -p "$1" 2>/dev/null; }

# Succeeds if the port is free. Fails, so the caller skips starting the service, if a matching
# process already listens on it. Exits if an unrelated process holds the port.
port_is_free() {
  local name=$1 port=$2 pattern=$3 pid
  pid="$(port_pid "$port")"
  [[ -n "$pid" ]] || return 0
  if pid_command "$pid" | grep -qE "$pattern"; then
    info "$name is already running on port $port; reusing it."
    return 1
  fi
  fail "Port $port, needed by $name, is used by another process:" \
    "$(pid_command "$pid" | cut -c1-120)"
}

# Starts a command in its own process group (job control is on), logging to a file.
start_process() {
  local name=$1
  shift
  "$@" </dev/null >"$LOG_DIR/$name.log" 2>&1 &
  STARTED_PIDS+=("$!")
  STARTED_NAMES+=("$name")
}

last_started_pid() { echo "${STARTED_PIDS[${#STARTED_PIDS[@]} - 1]}"; }

# vLLM's root cause usually precedes a long traceback, so the log tail alone may not show it.
explain_vllm_failure() {
  local cause
  cause="$(grep -E ' ERROR .*\] [A-Za-z]+Error: ' "$LOG_DIR/vllm.log" |
    grep -m 1 -oE '[A-Za-z]+Error: .*')"
  [[ -z "$cause" ]] || printf '\nCause: %s\n' "$cause" >&2
  if [[ "$cause" == *memory* ]]; then
    printf 'Use a smaller model, or raise VLLM_GPU_MEMORY_UTILIZATION (now %s) or lower\nVLLM_MAX_MODEL_LEN (now %s).\n' \
      "$VLLM_GPU_MEMORY_UTILIZATION" "$VLLM_MAX_MODEL_LEN" >&2
  fi
}

# Polls a readiness check every second until it succeeds, the process exits, or $2 seconds pass.
wait_until_ready() {
  local name=$1 seconds=$2 pid=$3 waited=0
  shift 3
  until "$@" >/dev/null 2>&1; do
    if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
      show_log "$LOG_DIR/$name.log"
      [[ "$name" != vllm ]] || explain_vllm_failure
      fail "$name stopped during startup; see $LOG_DIR/$name.log"
    fi
    if ((waited >= seconds)); then
      show_log "$LOG_DIR/$name.log"
      fail "$name did not become ready within $seconds seconds; see $LOG_DIR/$name.log"
    fi
    sleep 1
    waited=$((waited + 1))
  done
}

stop_processes() {
  ((${#STARTED_PIDS[@]} > 0)) || return 0
  info "Stopping the processes this script started…"
  local i pid deadline=$((SECONDS + STOP_TIMEOUT))
  # Each process leads its own process group, so this also stops its child processes, such as
  # uv's Python process or vLLM's engine process.
  for ((i = ${#STARTED_PIDS[@]} - 1; i >= 0; i--)); do
    kill -TERM -- "-${STARTED_PIDS[$i]}" 2>/dev/null || true
  done
  for pid in "${STARTED_PIDS[@]}"; do
    while kill -0 -- "-$pid" 2>/dev/null && ((SECONDS < deadline)); do
      sleep 0.5
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}

cleanup() {
  local status=$?
  trap - EXIT INT TERM HUP
  # A monitoring startup command still running is stopped like the other processes.
  if [[ -n "$STEP_PID" ]]; then
    STARTED_PIDS+=("$STEP_PID")
  fi
  # A run that reused every service leaves the stack to the run that started it.
  if ((${#STARTED_PIDS[@]} == 0 && ${#STARTED_CONTAINERS[@]} == 0)); then
    exit "$status"
  fi
  echo
  stop_processes
  remove_containers || status=1
  info "Logs: $LOG_DIR"
  exit "$status"
}

# Removes only the containers this script started; containers that were already running keep
# running. Volumes are kept.
remove_containers() {
  ((${#STARTED_CONTAINERS[@]} > 0)) || return 0
  info "Removing the containers this script started: ${STARTED_CONTAINERS[*]} (data is kept)…"
  "${COMPOSE[@]}" "${PROFILES[@]}" rm --stop --force "${STARTED_CONTAINERS[@]}" >/dev/null 2>&1 &&
    return 0
  warn "Could not remove the containers; run:" \
    "${COMPOSE[*]} ${PROFILES[*]} rm --stop --force ${STARTED_CONTAINERS[*]}"
  return 1
}

check_prerequisites() {
  [[ "$(uname -s)/$(uname -m)" == Darwin/arm64 ]] ||
    fail "scripts/run_local_mac.sh supports Apple Silicon Macs only; on Linux, use" \
      "scripts/run_local.sh."
  cd "$ROOT" || exit 1
  [[ -f .env ]] || fail "No .env file. Run: cp .env.example .env, then set the passwords."
  local tool
  for tool in docker uv npm curl lsof; do
    command -v "$tool" >/dev/null || fail "$tool is not installed."
  done
  docker info >/dev/null 2>&1 ||
    fail "Docker is not reachable. Start it first, for example with: colima start --memory 4"
  if docker compose version >/dev/null 2>&1; then
    COMPOSE=(docker compose)
  elif command -v docker-compose >/dev/null; then
    COMPOSE=(docker-compose)
  else
    fail "Docker Compose is not installed."
  fi
  mkdir -p "$LOG_DIR"
}

# Whether inference uses a remote endpoint instead of vLLM Metal; set by read_settings.
inference_is_remote() { [[ "$INFERENCE_PROVIDER" == openai_compatible ]]; }

# Sets INFERENCE_PROVIDER as the workers see it: `uv run --env-file .env` gives an exported
# variable precedence over .env and parses its quoting, and Python's str.strip() removes
# surrounding whitespace, as in the application, whatever the shell's locale. uv reports a .env it
# cannot parse only with a warning that quotes the file, secrets included, and then ignores the
# file. So uv first runs a command without output, and any diagnostic fails without being shown;
# then it prints the value alone, with its diagnostics discarded.
read_provider() {
  local diagnostics
  if ! diagnostics="$(uv run --no-project --env-file .env -- true 2>&1)" ||
    [[ -n "$diagnostics" ]] ||
    ! INFERENCE_PROVIDER="$(uv run --no-project --env-file .env -- python -I -c \
      'import os; print(os.environ.get("INFERENCE_PROVIDER", "").strip(), end="")' \
      2>/dev/null)"; then
    fail "uv could not read .env, so the application could not either. Check its syntax, for" \
      "example unterminated quotes; uv run --env-file .env true shows uv's message, which can" \
      "quote .env, including secrets."
  fi
}

read_settings() {
  local otel_endpoint
  read_provider
  INFERENCE_MODEL="$(env_value INFERENCE_MODEL)"
  case "$INFERENCE_PROVIDER" in
    "" | vllm) read_vllm_settings ;;
    # The workers validate the remote endpoint's settings when they start, and startup fails with
    # the end of their log if they are invalid. This script never reads INFERENCE_API_KEY.
    openai_compatible) VLLM_PORT="" ;;
    *)
      # The value is not shown: .env can set it from another variable, such as a secret.
      fail "INFERENCE_PROVIDER must be vllm to use vLLM Metal, or openai_compatible to use" \
        "a remote endpoint."
      ;;
  esac

  NUM_WORKERS="$(env_value NUM_WORKERS)"
  NUM_WORKERS="${NUM_WORKERS:-1}"
  [[ "$NUM_WORKERS" =~ ^[1-9][0-9]*$ ]] || fail "NUM_WORKERS in .env must be a positive integer."
  MCP_PORT="$(env_value MCP_SERVER_PORT)"
  MCP_PORT="${MCP_PORT:-8001}"
  PHOENIX_PORT="$(env_value PHOENIX_PORT)"
  PHOENIX_URL="http://localhost:${PHOENIX_PORT:-6006}"
  POSTGRES_PORT="$(env_value POSTGRES_PORT)"
  MONITORING_ENABLED="$(env_value MONITORING_ENABLED)"
  MONITORING_ENABLED="${MONITORING_ENABLED:-true}"
  [[ "$MONITORING_ENABLED" =~ ^(true|false)$ ]] ||
    fail "MONITORING_ENABLED in .env must be true or false."

  # The OTLP/HTTP exporter appends /v1/traces to this base URL itself.
  otel_endpoint="$(env_value OTEL_EXPORTER_OTLP_ENDPOINT)"
  if [[ -z "$otel_endpoint" ]]; then
    warn "OTEL_EXPORTER_OTLP_ENDPOINT is not set in .env, so no traces reach Phoenix. Set it to" \
      "http://127.0.0.1:${PHOENIX_PORT:-6006} to enable tracing."
  elif [[ "$otel_endpoint" == */v1/traces ]]; then
    fail "OTEL_EXPORTER_OTLP_ENDPOINT in .env must be the base URL without /v1/traces, such as" \
      "http://127.0.0.1:${PHOENIX_PORT:-6006}."
  fi
}

read_vllm_settings() {
  local base_url
  [[ -n "$INFERENCE_MODEL" ]] ||
    fail "Set INFERENCE_MODEL in .env to an MLX model, such as mlx-community/Qwen3-8B-4bit."
  base_url="$(env_value INFERENCE_BASE_URL)"
  VLLM_PORT="$(sed -nE 's#^http://(127\.0\.0\.1|localhost):([0-9]+)/v1/?$#\2#p' <<<"$base_url")"
  [[ -n "$VLLM_PORT" && "$VLLM_PORT" != 8000 ]] ||
    fail "INFERENCE_BASE_URL in .env must be a loopback address other than the API's port 8000," \
      "such as http://127.0.0.1:8002/v1 (got '$base_url')."
}

# vLLM Metal is needed only to serve the model locally.
check_inference_prerequisites() {
  inference_is_remote && return
  [[ -x "$VLLM_METAL_VENV/bin/vllm" ]] ||
    fail "vLLM Metal not found in $VLLM_METAL_VENV. Install it as described in the README."
}

start_containers() {
  local service
  # Empty output from a failed query would look like no running containers, so this script would
  # later remove containers it did not start.
  if ! RUNNING_SERVICES="$("${COMPOSE[@]}" "${PROFILES[@]}" ps --status running --services \
    2>"$LOG_DIR/compose-status.log")"; then
    show_log "$LOG_DIR/compose-status.log"
    fail "Could not list this project's running Docker Compose containers; check that Docker is" \
      "running and that ${COMPOSE[*]} works."
  fi
  for service in postgres keycloak phoenix; do
    grep -qx "$service" <<<"$RUNNING_SERVICES" || STARTED_CONTAINERS+=("$service")
  done
  info "Starting PostgreSQL, Keycloak, and Phoenix…"
  "${COMPOSE[@]}" --profile demo up -d --wait postgres keycloak phoenix ||
    fail "PostgreSQL, Keycloak, or Phoenix did not start or become healthy; see the output above" \
      "and: ${COMPOSE[*]} --profile demo logs"
}

# Prints the port a monitoring service listens on; see compose.yaml.
monitoring_port() {
  case $1 in
    prometheus) echo 9090 ;;
    grafana) echo 3000 ;;
  esac
}

# Prints the application's listeners, one "port description" per line.
application_ports() {
  local n
  printf '%s\n' "8000 the API" "$MCP_PORT MCP_SERVER_PORT" "5173 the frontend" \
    "${PHOENIX_PORT:-6006} PHOENIX_PORT" "${POSTGRES_PORT:-5432} POSTGRES_PORT" "8080 Keycloak"
  inference_is_remote || echo "$VLLM_PORT the inference server (INFERENCE_BASE_URL)"
  for ((n = 1; n <= NUM_WORKERS; n++)); do
    echo "$((9100 + n)) the metrics of worker $n"
  done
}

# Prints the application listener configured on the port of monitoring service $1, if any.
port_conflict() {
  application_ports | awk -v port="$(monitoring_port "$1")" \
    '$1 == port { $1 = ""; print substr($0, 2); exit }'
}

# Runs a command in the background, in its own process group, until it exits or SECONDS reaches the
# deadline $1; then stops it and fails. It always starts the command, whether to is the caller's
# decision, and lets it run for at least RUN_UNTIL_GRACE seconds, so that it is never stopped before
# it has even started, such as Compose when the deadline passed since the caller's check. Its
# output is appended to the file $2 and its errors to monitoring.log. A signal meanwhile runs
# cleanup, which stops it like the other started processes.
run_until() {
  local deadline=$1 output=$2 status=0 waited=0
  shift 2
  ((deadline >= SECONDS + RUN_UNTIL_GRACE)) || deadline=$((SECONDS + RUN_UNTIL_GRACE))
  "$@" </dev/null >>"$output" 2>>"$LOG_DIR/monitoring.log" &
  STEP_PID=$!
  while kill -0 "$STEP_PID" 2>/dev/null && ((SECONDS < deadline)); do
    sleep 0.2
  done
  if kill -0 "$STEP_PID" 2>/dev/null; then
    kill -TERM -- "-$STEP_PID" 2>/dev/null || kill -TERM "$STEP_PID" 2>/dev/null
    while kill -0 "$STEP_PID" 2>/dev/null && ((waited++ < 10)); do
      sleep 1
    done
    kill -KILL -- "-$STEP_PID" 2>/dev/null || kill -KILL "$STEP_PID" 2>/dev/null
    wait "$STEP_PID" 2>/dev/null
    status=124
  else
    wait "$STEP_PID" || status=$?
  fi
  STEP_PID=""
  return "$status"
}

# Writes the worker targets that Prometheus reads (see the worker job in
# monitoring/prometheus/prometheus-mac.yml): worker n on port 9100 + n, for each of NUM_WORKERS.
# Written to a temporary file in the same directory and renamed, so that Prometheus never reads a
# partial file; it reads the new one within 30 seconds, without a restart.
write_worker_targets() {
  local dir="$PROMETHEUS_TARGETS_DIR" targets="" tmp n
  for ((n = 1; n <= NUM_WORKERS; n++)); do
    targets+="${targets:+, }\"$WORKER_TARGET_HOST:$((9100 + n))\""
  done
  mkdir -p -m 755 "$dir" && tmp="$(mktemp "$dir/.workers.json.XXXXXX")" || return 1
  # mktemp makes the file readable by its owner only; Prometheus runs as another user.
  if printf '[{"targets": [%s]}]\n' "$targets" >"$tmp" && chmod 644 "$tmp" &&
    mv -f "$tmp" "$dir/workers.json"; then
    return 0
  fi
  rm -f "$tmp"
  return 1
}

# A running Prometheus is reused as is, but one started with prometheus.yml, such as by an earlier
# version of this script, scrapes the Docker VM instead of the Mac and finds nothing. Only warns,
# and fails after the warning.
warn_if_prometheus_scrapes_vm() {
  run_until "$1" /dev/null "${COMPOSE[@]}" --profile monitoring exec -T prometheus \
    grep -qF host.docker.internal /etc/prometheus/prometheus.yml && return
  warn "The running Prometheus does not use monitoring/prometheus/$PROMETHEUS_CONFIG, so it" \
    "cannot scrape the API, workers, or vLLM Metal. To fix this, stop this script, run" \
    "${COMPOSE[*]} --profile monitoring rm --stop --force prometheus, and start it again."
  return 1
}

# Prints the source of the Prometheus container's worker targets mount; see compose.yaml.
TARGETS_MOUNT_FORMAT='{{range .Mounts}}{{if eq .Destination "/etc/prometheus/targets"}}{{.Source}}{{end}}{{end}}'

# A running Prometheus with this configuration, but created without this script's
# PROMETHEUS_TARGETS_DIR, such as by hand, mounts other worker targets and may miss workers. Its mount is checked, not the file it reads, which
# could match the one this script wrote. Only warns.
warn_if_prometheus_misses_worker_targets() {
  local id="$LOG_DIR/prometheus-id.txt" mount="$LOG_DIR/prometheus-targets-mount.txt"
  : >"$id"
  : >"$mount"
  run_until "$1" "$id" "${COMPOSE[@]}" --profile monitoring ps -q prometheus && [[ -s "$id" ]] &&
    run_until "$1" "$mount" docker inspect --format "$TARGETS_MOUNT_FORMAT" "$(<"$id")" &&
    [[ "$(<"$mount")" == "$PROMETHEUS_TARGETS_DIR" ]] && return
  warn "The running Prometheus does not read the worker targets in $PROMETHEUS_TARGETS_DIR, so" \
    "Grafana may miss workers. To fix this, stop this script, run" \
    "${COMPOSE[*]} --profile monitoring rm --stop --force prometheus, and start it again."
}

# Starts Prometheus and Grafana if they are not running. Monitoring is optional: port conflicts,
# failures, and the MONITORING_TIMEOUT deadline only warn.
start_monitoring() {
  if [[ "$MONITORING_ENABLED" != true ]]; then
    info "MONITORING_ENABLED=false; not starting Prometheus and Grafana."
    return
  fi
  local deadline=$((SECONDS + MONITORING_TIMEOUT)) service conflict missing=()
  # Monitoring never takes a port the application is configured to use.
  for service in prometheus grafana; do
    conflict="$(port_conflict "$service")"
    if [[ -n "$conflict" ]]; then
      warn "Port $(monitoring_port "$service"), needed by $service, is configured for $conflict." \
        "Starting without Prometheus and Grafana; to use them, move $conflict to another port."
      return
    fi
  done
  : >"$LOG_DIR/monitoring.log"
  : >"$LOG_DIR/monitoring-status.txt"
  local targets_written=true
  write_worker_targets || {
    targets_written=false
    warn "Could not write the worker targets to $PROMETHEUS_TARGETS_DIR; Grafana may miss workers."
  }
  # Listed now rather than with the other containers, which this script waited for since, so
  # that a monitoring service started meanwhile is neither recreated nor removed by this script.
  if ! run_until "$deadline" "$LOG_DIR/monitoring-status.txt" "${COMPOSE[@]}" --profile monitoring \
    ps --status running --services; then
    warn "Could not list the running monitoring services; continuing without Prometheus and" \
      "Grafana. See $LOG_DIR/monitoring.log"
    return
  fi
  for service in prometheus grafana; do
    grep -qx "$service" "$LOG_DIR/monitoring-status.txt" || missing+=("$service")
  done
  if grep -qx prometheus "$LOG_DIR/monitoring-status.txt" &&
    warn_if_prometheus_scrapes_vm "$deadline" && [[ "$targets_written" == true ]]; then
    warn_if_prometheus_misses_worker_targets "$deadline"
  fi
  if ((${#missing[@]} > 0)); then
    # This one check decides both to start them and that they are this script's: recorded first,
    # so that cleanup removes them even if the start fails or is interrupted.
    if ((SECONDS >= deadline)); then
      warn "Prometheus and Grafana did not start in time; continuing without metrics."
      return
    fi
    STARTED_CONTAINERS+=("${missing[@]}")
    info "Starting ${missing[*]} (Grafana on $GRAFANA_URL; optional, at most" \
      "$MONITORING_TIMEOUT seconds)…"
    # --no-deps leaves a running Prometheus untouched even if its configuration changed, so
    # Compose never recreates a container this script did not start.
    if ! run_until "$deadline" "$LOG_DIR/monitoring.log" "${COMPOSE[@]}" --profile monitoring \
      up -d --wait --wait-timeout "$MONITORING_TIMEOUT" --no-deps "${missing[@]}"; then
      warn "Prometheus or Grafana did not start or become healthy in time; continuing without" \
        "metrics. See $LOG_DIR/monitoring.log"
      return
    fi
  fi
  until grafana_ready; do
    if ((SECONDS >= deadline)); then
      warn "Grafana is not reachable at $GRAFANA_URL; continuing without it. It needs Docker" \
        "Desktop's host networking; see docs/grafana.md."
      return
    fi
    sleep 1
  done
  GRAFANA_RUNNING=true
}

# The provisioned dashboard, not only the server, must be ready before the browser opens it.
grafana_ready() { curl -sf -m 2 -o /dev/null "$GRAFANA_URL/api/dashboards/uid/ati-investigations"; }
vllm_ready() { curl -sf -m 2 "http://127.0.0.1:$VLLM_PORT/v1/models" | grep -qF "\"$INFERENCE_MODEL\""; }
mcp_ready() { [[ -n "$(port_pid "$MCP_PORT")" ]]; }
api_ready() { curl -sf -m 2 "$API_URL/health" | grep -q '"ok"'; }
frontend_ready() { curl -sf -m 2 -o /dev/null "$FRONTEND_URL"; }
worker_ready() { grep -qF "Worker started; polling for queued jobs." "$LOG_DIR/$1.log"; }

# vLLM loads the model while the other services start; the workers start once it is ready. A
# remote endpoint is neither started nor stopped.
start_inference() {
  VLLM_PID=""
  if inference_is_remote; then
    info "INFERENCE_PROVIDER=openai_compatible; using the remote endpoint at INFERENCE_BASE_URL."
    return
  fi
  if port_is_free "vLLM Metal" "$VLLM_PORT" vllm; then
    info "Starting vLLM Metal ($INFERENCE_MODEL); the first start downloads the model and can" \
      "take several minutes. Follow it with: tail -f $LOG_DIR/vllm.log"
    # VLLM_EXTRA_ARGS is split into separate arguments on purpose.
    # shellcheck disable=SC2086
    start_process vllm "$VLLM_METAL_VENV/bin/vllm" serve "$INFERENCE_MODEL" \
      --host 127.0.0.1 --port "$VLLM_PORT" --max-model-len "$VLLM_MAX_MODEL_LEN" \
      --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" ${VLLM_EXTRA_ARGS:-}
    VLLM_PID="$(last_started_pid)"
  elif ! vllm_ready; then
    fail "The server on port $VLLM_PORT does not serve $INFERENCE_MODEL from .env."
  fi
}

# Runs a step, logging to $1.log, and fails with the end of the log if the step fails.
run_logged() {
  local name=$1 log="$LOG_DIR/$1.log"
  shift
  if ! "$@" >>"$log" 2>&1; then
    show_log "$log"
    fail "$name failed; see $log"
  fi
}

prepare_database() {
  info "Installing Python dependencies…"
  : >"$LOG_DIR/uv-sync.log"
  run_logged uv-sync uv sync --locked
  info "Applying migrations…"
  : >"$LOG_DIR/migrations.log"
  run_logged migrations "${UV_RUN[@]}" alembic upgrade head
  info "Seeding demo engineers and synthetic customer data (safe to repeat)…"
  # seed_synthetic runs last: it adds demo engineers' access to its customers after
  # seed_demo_engineers resets their assignments.
  : >"$LOG_DIR/seed.log"
  local script
  for script in seed_demo_engineers seed_api_authentication seed_import_diagnostics \
    seed_service_incidents seed_synthetic; do
    if ! "${UV_RUN[@]}" python "scripts/$script.py" >>"$LOG_DIR/seed.log" 2>&1; then
      show_log "$LOG_DIR/seed.log"
      fail "scripts/$script.py failed."
    fi
  done
}

start_application() {
  info "Starting the API, MCP server, and frontend…"
  if port_is_free "MCP server" "$MCP_PORT" agentic_technical_intelligence; then
    start_process mcp-server "${UV_RUN[@]}" python -m agentic_technical_intelligence.mcp_server
    wait_until_ready mcp-server "$PROCESS_TIMEOUT" "$(last_started_pid)" mcp_ready
  fi
  if port_is_free API 8000 agentic_technical_intelligence; then
    start_process api "${UV_RUN[@]}" uvicorn agentic_technical_intelligence.api.main:app \
      --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 2
    wait_until_ready api "$PROCESS_TIMEOUT" "$(last_started_pid)" api_ready
  fi
  if port_is_free Frontend 5173 vite; then
    if [[ ! -f frontend/node_modules/.package-lock.json ||
      frontend/package-lock.json -nt frontend/node_modules/.package-lock.json ]]; then
      info "Installing frontend dependencies…"
      : >"$LOG_DIR/npm-ci.log"
      run_logged npm-ci npm --prefix frontend ci
    fi
    start_process frontend npm --prefix frontend run dev -- --strictPort
    wait_until_ready frontend "$PROCESS_TIMEOUT" "$(last_started_pid)" frontend_ready
  fi
}

start_workers() {
  if [[ -n "$VLLM_PID" ]]; then
    info "Waiting for vLLM Metal to load ${INFERENCE_MODEL}…"
    wait_until_ready vllm "$VLLM_TIMEOUT" "$VLLM_PID" vllm_ready
  fi
  inference_is_remote || info "The inference server serves $INFERENCE_MODEL."
  # Workers claim jobs from the PostgreSQL queue, which never gives one job to two workers.
  if pgrep -f "agentic_technical_intelligence[.]worker" >/dev/null; then
    info "Workers are already running; reusing them."
    return
  fi
  info "Starting $NUM_WORKERS worker(s)…"
  # Logs of workers from an earlier run with a higher NUM_WORKERS would look current.
  rm -f "$LOG_DIR"/worker-*.log
  local n
  # Worker n serves Prometheus metrics on 127.0.0.1:910n (see write_worker_targets).
  for ((n = 1; n <= NUM_WORKERS; n++)); do
    start_process "worker-$n" env "WORKER_METRICS_PORT=$((9100 + n))" \
      "${UV_RUN[@]}" python -m agentic_technical_intelligence.worker
    wait_until_ready "worker-$n" "$PROCESS_TIMEOUT" "$(last_started_pid)" worker_ready "worker-$n"
  done
}

print_ready() {
  local metrics="$GRAFANA_URL   (dashboards: Investigation operations, Inference and GPU)"
  if [[ "$MONITORING_ENABLED" != true ]]; then
    metrics="disabled (MONITORING_ENABLED=false)"
  elif [[ "$GRAFANA_RUNNING" != true ]]; then
    metrics="unavailable; see the warnings above"
  fi
  cat <<EOF

────────────────────────────────────────────────────────────────────────
 Ready: $FRONTEND_URL   (model: $INFERENCE_MODEL, workers: $NUM_WORKERS)
 Traces:  $PHOENIX_URL   (project agentic-technical-intelligence)
 Metrics: $metrics

 Sign in as alice / alice-demo (Demo Mode available when enabled) and try:
   CUST-1001  API calls return 401 since the key rotation yesterday
   CUST-1001  Our nightly SFTP import has failed every night since Monday
   CUST-1001  Customer records from our CRM stopped syncing
   CUST-1001  Dashboards are loading very slowly or not at all
   CUST-1002  Our scheduled report emails are arriving hours late

 Sign in as ben / ben-demo (standard engineer) and try:
   CUST-1003  Our scheduled report emails are arriving hours late
   CUST-2003  Dashboards time out and the query API sometimes returns HTTP 504
   CUST-2005  Our event export has been completely down for two days
   CUST-2007  GET /v1/payments intermittently returns 401; is a key expired?
   CUST-2009  The product catalog is broken and nothing imported this week
   CUST-2011  Dashboards have failed to render since this morning

 Use a private window to sign in as both at once.

 Logs:  $LOG_DIR   (tail -f $LOG_DIR/worker-*.log)
 Press Ctrl+C to stop.
────────────────────────────────────────────────────────────────────────
EOF
}

# The URLs are printed anyway, so a failure only warns.
open_browser() {
  open "$FRONTEND_URL" || warn "Could not open a browser; open $FRONTEND_URL yourself."
  open "$PHOENIX_URL" || warn "Could not open a browser; open $PHOENIX_URL yourself."
  if [[ "$GRAFANA_RUNNING" == true ]]; then
    open "$GRAFANA_DASHBOARD_URL" || warn "Could not open a browser; open $GRAFANA_URL yourself."
  fi
}

# Returns only through an exit: an unexpected stop fails, and a signal runs cleanup.
monitor() {
  local i
  while true; do
    for i in "${!STARTED_PIDS[@]}"; do
      if ! kill -0 "${STARTED_PIDS[$i]}" 2>/dev/null; then
        show_log "$LOG_DIR/${STARTED_NAMES[$i]}.log"
        fail "${STARTED_NAMES[$i]} stopped unexpectedly; see" \
          "$LOG_DIR/${STARTED_NAMES[$i]}.log"
      fi
    done
    sleep 2
  done
}

main() {
  # Job control gives each background process its own process group, so stopping it also stops
  # its child processes.
  set -m
  check_prerequisites
  read_settings
  check_inference_prerequisites
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  start_containers
  start_monitoring
  start_inference
  prepare_database
  start_application
  start_workers
  print_ready
  open_browser
  monitor
}

# Sourcing the script, as its tests do, defines the functions without starting anything.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
