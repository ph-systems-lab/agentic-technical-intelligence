#!/usr/bin/env bash
# Starts the complete local development stack in the foreground: PostgreSQL and Keycloak, the Arize
# Phoenix trace UI, Prometheus and Grafana with the GPU exporter, the migrations, demo data, and the
# synthetic dataset, vLLM, the API, the MCP server, the workers, and the frontend. Then it opens
# http://localhost:5173 (sign in as alice or ben), Phoenix at http://localhost:6006, and Grafana at
# http://localhost:3000 in the default browser.
#
#   scripts/run_local.sh
#
# Local development and demos only (Linux). Settings come from .env, as for the manual steps in the
# local development guide, docs/local-development.md, which this script follows:
#
#   NUM_WORKERS     Investigation worker processes; default 1. Each runs one investigation at a
#                   time.
#   GPU_BACKEND     Required. rocm (AMD GPUs) or cuda (NVIDIA GPUs): start the vllm-rocm or
#                   vllm-cuda service from compose.yaml on http://127.0.0.1:8002/v1. none: use an
#                   inference server you run yourself at INFERENCE_BASE_URL.
#   PHOENIX_ENABLED true (default) or false: whether to start and open Phoenix.
#   PHOENIX_PORT    Local port of Phoenix; default 6006.
#   MONITORING_ENABLED
#                   true (default) or false: whether to start and open Prometheus and Grafana, and
#                   the GPU metrics exporter for GPU_BACKEND. Monitoring is optional: if it does not
#                   start, the script warns and continues without it.
#   VLLM_REASONING_PARSER
#                   Optional vLLM reasoning parser, for example qwen3, passed to vLLM by
#                   compose.yaml as --reasoning-parser. Unset starts vLLM without one.
#
# Ctrl+C, termination, or a startup failure stops the processes this script started and this
# project's Docker Compose services, including ones started by hand. Of the monitoring services
# (Prometheus, Grafana, and the GPU exporters), it stops only those it started, and leaves running
# those that were already running. Data is kept: the PostgreSQL, Prometheus, and Grafana volumes,
# the Keycloak container, and the models in ~/vllm-models. Logs are written to
# ${XDG_STATE_HOME:-~/.local/state}/ati-local/.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/ati-local"
LOCAL_INFERENCE_URL="http://127.0.0.1:8002/v1"
API_URL="http://127.0.0.1:8000"
FRONTEND_URL="http://localhost:5173"
GRAFANA_URL="http://localhost:3000"
# Opened in the browser; it links to the other provisioned dashboard.
GRAFANA_DASHBOARD_URL="$GRAFANA_URL/d/ati-investigations"
GRAFANA_DASHBOARD_API_URL="$GRAFANA_URL/api/dashboards/uid/ati-investigations"
# Stopped on exit as a whole. The monitoring profiles are not among them: see MONITORING_STARTED.
ALL_PROFILES=(--profile demo --profile vllm-rocm --profile vllm-cuda)
MONITORING_PROFILES=(--profile monitoring --profile gpu-metrics-rocm --profile gpu-metrics-cuda)
# Where this script writes the worker targets that Prometheus reads, which compose.yaml mounts; see
# write_worker_targets.
export PROMETHEUS_TARGETS_DIR="$ROOT/monitoring/prometheus/generated"
WORKER_TARGET_HOST=127.0.0.1

# Seconds to wait for each step.
DATABASE_TIMEOUT=180
MIGRATION_TIMEOUT=90
SEED_TIMEOUT=60
PHOENIX_TIMEOUT=120
# Optional monitoring may take this long in total to start, including image pulls, before the stack
# starts without it. On a slow connection, pull its images first:
# docker compose --profile monitoring --profile gpu-metrics-rocm pull
MONITORING_TIMEOUT=120
VLLM_TIMEOUT=900
# Added to the deadline of each step that may download Docker images on the first start; the vLLM
# image is several gigabytes.
IMAGE_PULL_TIMEOUT=1800
NPM_TIMEOUT=600
PROCESS_TIMEOUT=60
STOP_TIMEOUT=15
# Looking up the default browser; one that ignores SIGTERM is killed 2 seconds later.
BROWSER_LOOKUP_TIMEOUT=5
# Compose stops the services in parallel; vLLM takes about 10 seconds.
CONTAINER_STOP_TIMEOUT=60
DOCKER_STATUS_TIMEOUT=30

PIDS=()
NAMES=()
SERVICES=()
CONTAINERS_STARTED=false
# true while Phoenix runs after a successful start. Phoenix is optional, so a later stop only warns.
PHOENIX_RUNNING=false
# The monitoring services this script started, which cleanup stops. Those that were already running
# are left running.
MONITORING_STARTED=()
# true once Grafana answers after a successful start.
GRAFANA_RUNNING=false
# The startup command that run_step is waiting for.
STEP_PID=""

info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWarning:\033[0m %s\n' "$*" >&2; }
fail() {
  printf '\033[1;31mError:\033[0m %s\n' "$*" >&2
  exit 1
}

port_open() { (: >"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

# Prints a variable as `uv run --env-file .env` sets it for the application, or nothing if unset.
# An exported variable takes precedence over .env, as for the application. uv's diagnostics are
# discarded because they can quote .env lines, which can contain secrets; check_env_file fails
# first if there would be any.
env_value() { uv run --no-project --env-file .env -- printenv "$1" 2>/dev/null || true; }

# Fails if uv cannot read .env, for example because a line cannot be parsed; uv then ignores the
# whole file. A command without output must exit 0 and print nothing. Only the number of bytes it
# prints reaches the shell, so its diagnostics, which can quote .env lines including secrets, are
# never shown, not even by `bash -x`.
check_env_file() {
  local bytes
  bytes="$({ uv run --no-project --env-file .env -- true 2>&1 || echo failed; } | wc -c)"
  ((bytes == 0)) ||
    fail "uv could not read .env, so the application could not either. Check its syntax, for" \
      "example unquoted spaces or unterminated quotes. uv run --no-project --env-file .env true" \
      "shows uv's message, which can quote .env, including secrets."
}

# Runs a command every 2 seconds until it succeeds; fails after $1 seconds.
wait_until() {
  local seconds=$1
  shift
  local deadline=$((SECONDS + seconds))
  until "$@" >/dev/null 2>&1; do
    ((SECONDS < deadline)) || return 1
    check_processes
    sleep 2
  done
}

# Runs a startup command with a deadline of $1 seconds and waits for it; returns 124 on timeout.
# The command runs in its own process group, which timeout and cleanup stop as a whole, including
# child processes such as npm install scripts. It runs in the background because Bash runs a signal
# trap only after a foreground command finishes, but interrupts `wait` at once.
run_step() {
  local seconds=$1
  shift
  setsid timeout -k 10 "$seconds" "$@" 9>&- &
  STEP_PID=$!
  local status=0
  wait "$STEP_PID" || status=$?
  STEP_PID=""
  return "$status"
}

show_log() {
  printf '\nLast lines of %s:\n' "$1" >&2
  tail -n 20 "$1" >&2 || true
}

check_prerequisites() {
  [[ "$(uname -s)" == Linux ]] ||
    fail "scripts/run_local.sh supports Linux only; start the components as described in the" \
      "docs/local-development.md."
  cd "$ROOT"
  [[ -f .env ]] || fail "No .env file. Run: cp .env.example .env, then set the passwords."
  local tool
  for tool in docker uv npm curl setsid flock timeout; do
    command -v "$tool" >/dev/null || fail "$tool is not installed."
  done
  mkdir -p "$LOG_DIR"
  exec 9>"$LOG_DIR/run_local.lock"
  flock -n 9 || fail "scripts/run_local.sh is already running. Stop it with Ctrl+C first."
}

read_settings() {
  check_env_file
  INFERENCE_MODEL="$(env_value INFERENCE_MODEL)"
  INFERENCE_BASE_URL="$(env_value INFERENCE_BASE_URL)"
  GPU_BACKEND="$(env_value GPU_BACKEND)"
  NUM_WORKERS="$(env_value NUM_WORKERS)"
  NUM_WORKERS="${NUM_WORKERS:-1}"
  MCP_PORT="$(env_value MCP_SERVER_PORT)"
  MCP_PORT="${MCP_PORT:-8001}"
  PHOENIX_ENABLED="$(env_value PHOENIX_ENABLED)"
  PHOENIX_ENABLED="${PHOENIX_ENABLED:-true}"
  PHOENIX_PORT="$(env_value PHOENIX_PORT)"
  PHOENIX_PORT="${PHOENIX_PORT:-6006}"
  PHOENIX_URL="http://localhost:$PHOENIX_PORT"
  POSTGRES_PORT="$(env_value POSTGRES_PORT)"
  POSTGRES_PORT="${POSTGRES_PORT:-5432}"
  MONITORING_ENABLED="$(env_value MONITORING_ENABLED)"
  MONITORING_ENABLED="${MONITORING_ENABLED:-true}"
  VLLM_REASONING_PARSER="$(env_value VLLM_REASONING_PARSER)"

  [[ -n "$INFERENCE_MODEL" ]] || fail "Set INFERENCE_MODEL in .env."
  [[ "$NUM_WORKERS" =~ ^[1-9][0-9]*$ ]] || fail "NUM_WORKERS in .env must be a positive integer."
  [[ "$PHOENIX_ENABLED" =~ ^(true|false)$ ]] || fail "PHOENIX_ENABLED in .env must be true or false."
  [[ "$MONITORING_ENABLED" =~ ^(true|false)$ ]] ||
    fail "MONITORING_ENABLED in .env must be true or false."
  [[ "$PHOENIX_PORT" =~ ^[1-9][0-9]{0,4}$ ]] && ((PHOENIX_PORT <= 65535)) ||
    fail "PHOENIX_PORT in .env must be a port number."
  # compose.yaml splits its vLLM command into arguments, so the parser must be a single name.
  [[ -z "$VLLM_REASONING_PARSER" || "$VLLM_REASONING_PARSER" =~ ^[A-Za-z0-9_-]+$ ]] ||
    fail "VLLM_REASONING_PARSER in .env must be a vLLM reasoning parser name, such as qwen3."
  case "$GPU_BACKEND" in
    rocm | cuda)
      [[ "$INFERENCE_BASE_URL" == "$LOCAL_INFERENCE_URL" ]] ||
        fail "GPU_BACKEND=$GPU_BACKEND starts vLLM at $LOCAL_INFERENCE_URL; set" \
          "INFERENCE_BASE_URL to it in .env, or set GPU_BACKEND=none to use your own server."
      ;;
    none)
      [[ -n "$INFERENCE_BASE_URL" ]] ||
        fail "GPU_BACKEND=none uses your own inference server; set INFERENCE_BASE_URL in .env."
      ;;
    "")
      fail "Set GPU_BACKEND in .env: rocm (AMD) or cuda (NVIDIA) to start vLLM with this script," \
        "or none to use an inference server you run yourself at INFERENCE_BASE_URL."
      ;;
    *) fail "GPU_BACKEND in .env must be rocm, cuda, or none." ;;
  esac
}

check_ports() {
  local port
  for port in 8000 "$MCP_PORT" 5173; do
    if port_open "$port"; then
      fail "Port $port is already in use. Stop the API (8000), MCP server ($MCP_PORT), or" \
        "frontend (5173) started by hand, then run this script again."
    fi
  done
  [[ "$GPU_BACKEND" != none ]] && port_open 8002 || return 0
  # Through a file, not $(...), so that Ctrl+C does not wait for a hanging Docker command.
  run_step "$DOCKER_STATUS_TIMEOUT" docker compose ps --status running -q "vllm-$GPU_BACKEND" \
    >"$LOG_DIR/compose-status.txt" ||
    fail "Docker did not answer within $DOCKER_STATUS_TIMEOUT seconds; check that it is running."
  if [[ ! -s "$LOG_DIR/compose-status.txt" ]]; then
    fail "Port 8002 is in use, but not by this project's vllm-$GPU_BACKEND service. Stop the" \
      "other inference server (for example a vLLM container started with docker run; see" \
      "docker ps), or set GPU_BACKEND=none in .env to use it."
  fi
}

stop_processes() {
  ((${#PIDS[@]} > 0)) || return 0
  info "Stopping the processes this script started…"
  local pid deadline=$((SECONDS + STOP_TIMEOUT))
  # Each process leads its own process group, so this also stops its child processes.
  for pid in "${PIDS[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || true
  done
  for pid in "${PIDS[@]}"; do
    while kill -0 -- "-$pid" 2>/dev/null && ((SECONDS < deadline)); do
      sleep 0.5
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
  done
  # Only these PIDs: a bare `wait` in a trap that interrupted `wait` can spin forever in Bash 5.3
  # on a job that already exited.
  wait "${PIDS[@]}" 2>/dev/null || true
}

cleanup() {
  local status=$?
  trap - EXIT INT TERM HUP
  echo
  # A startup step still running is stopped like the other processes.
  if [[ -n "$STEP_PID" ]]; then
    PIDS+=("$STEP_PID")
  fi
  stop_processes
  if [[ "$CONTAINERS_STARTED" == true ]]; then
    info "Stopping this project's Docker Compose services (data and models are kept)…"
    # Bounded and without the lock, so that an unresponsive Docker daemon cannot block the next
    # start.
    if ! timeout -k 10 "$CONTAINER_STOP_TIMEOUT" docker compose "${ALL_PROFILES[@]}" stop 9>&-; then
      warn "Could not stop this project's Docker Compose services within" \
        "$CONTAINER_STOP_TIMEOUT seconds. Check that Docker is running, then check:" \
        "docker compose ps"
      status=1
    fi
  fi
  stop_monitoring || status=1
  info "Logs: $LOG_DIR"
  exit "$status"
}

start_containers() {
  CONTAINERS_STARTED=true
  SERVICES=(postgres keycloak)
  info "Starting PostgreSQL and Keycloak…"
  run_step "$((IMAGE_PULL_TIMEOUT + DATABASE_TIMEOUT))" \
    docker compose --profile demo up -d --wait --wait-timeout "$DATABASE_TIMEOUT" postgres keycloak ||
    fail "PostgreSQL or Keycloak did not start or become healthy in time; see the output above" \
      "and: docker compose --profile demo logs"
}

# Starts Phoenix early, so that it receives the traces of the first investigation. Phoenix's own
# health check runs inside the container; the check here confirms that the URL opened in the
# browser answers on this machine.
start_phoenix() {
  if [[ "$PHOENIX_ENABLED" != true ]]; then
    info "PHOENIX_ENABLED=false; not starting Phoenix."
    return
  fi
  info "Starting Arize Phoenix on $PHOENIX_URL…"
  run_step "$((IMAGE_PULL_TIMEOUT + PHOENIX_TIMEOUT))" \
    docker compose up -d --wait --wait-timeout "$PHOENIX_TIMEOUT" phoenix ||
    fail "Phoenix did not start or become healthy in time; see the output above and:" \
      "docker compose logs phoenix. If port $PHOENIX_PORT is in use, set PHOENIX_PORT in .env," \
      "or set PHOENIX_ENABLED=false to start without Phoenix."
  wait_until "$PROCESS_TIMEOUT" curl -sf --noproxy '*' --max-time 5 "$PHOENIX_URL/healthz" ||
    fail "Phoenix is not reachable at $PHOENIX_URL; see: docker compose logs phoenix"
  PHOENIX_RUNNING=true
}

# Prints the port a monitoring service listens on; see compose.yaml.
monitoring_port() {
  case $1 in
    prometheus) echo 9090 ;;
    grafana) echo 3000 ;;
    gpu-metrics-rocm) echo 9100 ;;
    gpu-metrics-cuda) echo 9400 ;;
  esac
}

# Prints the application's listeners, one "port description" per line.
application_ports() {
  local n inference_port=8002
  if [[ "$GPU_BACKEND" == none ]]; then
    inference_port="$(sed -nE \
      's#^https?://(localhost|127\.[0-9.]+|\[::1\]):([0-9]+)(/.*)?$#\2#p' <<<"$INFERENCE_BASE_URL")"
  fi
  printf '%s\n' "8000 the API" "$MCP_PORT MCP_SERVER_PORT" "5173 the frontend" \
    "$POSTGRES_PORT POSTGRES_PORT" "8080 Keycloak"
  [[ "$PHOENIX_ENABLED" != true ]] || echo "$PHOENIX_PORT PHOENIX_PORT"
  [[ -z "$inference_port" ]] || echo "$inference_port the inference server (INFERENCE_BASE_URL)"
  for ((n = 1; n <= NUM_WORKERS; n++)); do
    echo "$((9100 + n)) the metrics of worker $n"
  done
}

# Prints the application listener configured on the port of monitoring service $1, if any.
port_conflict() {
  # A here-string, not a pipe: awk exits early, which would SIGPIPE the writer under pipefail.
  local ports
  ports="$(application_ports)"
  awk -v port="$(monitoring_port "$1")" \
    '$1 == port { $1 = ""; print substr($0, 2); exit }' <<<"$ports"
}

# Seconds left until the monitoring deadline $1, at least 1.
remaining() { echo $(($1 - SECONDS > 0 ? $1 - SECONDS : 1)); }

# Writes the worker targets that Prometheus reads (see the worker job in
# monitoring/prometheus/prometheus.yml): worker n on port 9100 + n, for each of NUM_WORKERS. Written
# to a temporary file in the same directory and renamed, so that Prometheus never reads a partial
# file; it reads the new one within 30 seconds, without a restart.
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

# Prints the source of the Prometheus container's worker targets mount; see compose.yaml.
TARGETS_MOUNT_FORMAT='{{range .Mounts}}{{if eq .Destination "/etc/prometheus/targets"}}{{.Source}}{{end}}{{end}}'

# A running Prometheus is reused as is, but one created without this script's
# PROMETHEUS_TARGETS_DIR, such as by hand, mounts other worker targets and may miss workers. Its
# mount is checked, not the file it reads, which can match: the committed default lists the same
# targets as 4 workers. Only warns; the deadline is $1.
warn_if_prometheus_misses_worker_targets() {
  local id="$LOG_DIR/prometheus-id.txt" mount="$LOG_DIR/prometheus-targets-mount.txt"
  run_step "$(remaining "$1")" docker compose --profile monitoring ps -q prometheus \
    >"$id" 2>/dev/null && [[ -s "$id" ]] &&
    run_step "$(remaining "$1")" docker inspect --format "$TARGETS_MOUNT_FORMAT" "$(<"$id")" \
      >"$mount" 2>/dev/null && [[ "$(<"$mount")" == "$PROMETHEUS_TARGETS_DIR" ]] && return
  warn "The running Prometheus does not read the worker targets in $PROMETHEUS_TARGETS_DIR, so" \
    "Grafana may miss workers. To fix this, stop this script, run" \
    "docker compose --profile monitoring rm --stop --force prometheus, and start it again."
}

# Starts the services not already running among Prometheus, Grafana, and the GPU exporter for
# GPU_BACKEND before vLLM and the workers, so that their metrics cover the first investigation.
# Monitoring is optional: conflicts, failures, and the MONITORING_TIMEOUT deadline only warn.
start_monitoring() {
  if [[ "$MONITORING_ENABLED" != true ]]; then
    info "MONITORING_ENABLED=false; not starting Prometheus and Grafana."
    return
  fi
  local deadline=$((SECONDS + MONITORING_TIMEOUT)) exporter="" service conflict
  local missing=()
  [[ "$GPU_BACKEND" == none ]] || exporter="gpu-metrics-$GPU_BACKEND"
  # Monitoring never takes a port the application is configured to use.
  for service in prometheus grafana $exporter; do
    conflict="$(port_conflict "$service")"
    [[ -n "$conflict" ]] || continue
    warn "Port $(monitoring_port "$service"), needed by $service, is configured for $conflict."
    if [[ "$service" == "$exporter" ]]; then
      warn "Starting without GPU metrics."
      exporter=""
    else
      warn "Starting without Prometheus and Grafana; to use them, move $conflict to another port."
      return
    fi
  done
  local targets_written=true
  write_worker_targets || {
    targets_written=false
    warn "Could not write the worker targets to $PROMETHEUS_TARGETS_DIR; Grafana may miss workers."
  }
  # Without knowing which services already run, cleanup could stop monitoring it did not start.
  if ! run_step "$DOCKER_STATUS_TIMEOUT" docker compose "${MONITORING_PROFILES[@]}" ps \
    --status running --services >"$LOG_DIR/monitoring-status.txt"; then
    warn "Could not list the running monitoring services; continuing without starting" \
      "Prometheus and Grafana."
    return
  fi
  for service in prometheus grafana; do
    grep -qx "$service" "$LOG_DIR/monitoring-status.txt" || missing+=("$service")
  done
  if [[ "$targets_written" == true ]] && grep -qx prometheus "$LOG_DIR/monitoring-status.txt"; then
    warn_if_prometheus_misses_worker_targets "$deadline"
  fi
  if ((${#missing[@]} > 0)); then
    info "Starting ${missing[*]} (Grafana on $GRAFANA_URL; optional, at most" \
      "$MONITORING_TIMEOUT seconds)…"
    start_monitoring_services "$deadline" "${missing[@]}" || {
      warn "Prometheus or Grafana did not start or become healthy in time; continuing without" \
        "metrics. See: docker compose --profile monitoring logs prometheus grafana"
      return
    }
  fi
  # The provisioned dashboard, not only the server, must be ready before the browser opens it.
  if ! wait_until "$(remaining "$deadline")" \
    curl -sf --noproxy '*' --max-time 5 "$GRAFANA_DASHBOARD_API_URL"; then
    warn "Grafana is not reachable at $GRAFANA_URL; continuing without it. See:" \
      "docker compose logs grafana"
    return
  fi
  GRAFANA_RUNNING=true
  if [[ -n "$exporter" ]] && ! grep -qx "$exporter" "$LOG_DIR/monitoring-status.txt"; then
    info "Starting the GPU metrics exporter ($exporter)…"
    start_monitoring_services "$deadline" "$exporter" ||
      warn "$exporter did not start in time; Grafana shows no GPU metrics. See:" \
        "docker compose logs $exporter"
  fi
}

# Starts monitoring services that are not running, by the deadline $1. They are recorded first, so
# that cleanup stops them even if this start fails or is interrupted. --no-deps leaves running
# services, such as the Prometheus that Grafana depends on, untouched even if their configuration
# changed, so Compose never recreates a container this script did not start.
start_monitoring_services() {
  local deadline=$1
  shift
  ((SECONDS < deadline)) || return 1
  MONITORING_STARTED+=("$@")
  run_step "$(remaining "$deadline")" docker compose "${MONITORING_PROFILES[@]}" up -d --wait \
    --wait-timeout "$(remaining "$deadline")" --no-deps "$@"
}

# Stops the monitoring services this script started; see MONITORING_STARTED.
stop_monitoring() {
  ((${#MONITORING_STARTED[@]} > 0)) || return 0
  info "Stopping the monitoring services this script started: ${MONITORING_STARTED[*]}…"
  timeout -k 10 "$CONTAINER_STOP_TIMEOUT" docker compose "${MONITORING_PROFILES[@]}" stop \
    "${MONITORING_STARTED[@]}" 9>&- && return 0
  warn "Could not stop ${MONITORING_STARTED[*]} within $CONTAINER_STOP_TIMEOUT seconds. Check" \
    "that Docker is running, then check: docker compose --profile monitoring ps"
  return 1
}

prepare_database() {
  info "Applying migrations…"
  local status=0
  run_step "$MIGRATION_TIMEOUT" uv run --env-file .env alembic upgrade head \
    >"$LOG_DIR/migrations.log" 2>&1 || status=$?
  if ((status == 124)); then
    fail "Migrations did not finish within $MIGRATION_TIMEOUT seconds, so PostgreSQL is probably" \
      "unreachable from the host. If a VPN is active, see docs/debugging.md → Troubleshooting."
  elif ((status != 0)); then
    show_log "$LOG_DIR/migrations.log"
    fail "Migrations failed; see $LOG_DIR/migrations.log"
  fi
  info "Seeding demo engineers and synthetic customer data (safe to repeat)…"
  # seed_synthetic runs last: it adds demo engineers' access to its customers after
  # seed_demo_engineers resets their assignments.
  : >"$LOG_DIR/seed.log"
  local script
  for script in seed_demo_engineers seed_api_authentication seed_import_diagnostics \
    seed_service_incidents seed_synthetic; do
    status=0
    run_step "$SEED_TIMEOUT" uv run --env-file .env python "scripts/$script.py" \
      >>"$LOG_DIR/seed.log" 2>&1 || status=$?
    if ((status == 124)); then
      fail "scripts/$script.py did not finish within $SEED_TIMEOUT seconds, for example because" \
        "another session holds a lock on its data; see $LOG_DIR/seed.log"
    elif ((status != 0)); then
      show_log "$LOG_DIR/seed.log"
      fail "scripts/$script.py failed."
    fi
  done
}

# Checks that the vLLM this script starts lists INFERENCE_MODEL. The probe goes only to that fixed
# local URL and carries no credentials. Curl ignores its configuration files (-q), which could
# otherwise enable tracing, redirects, or other destinations, and does not expand URL globs (-g).
check_model() {
  local response status body
  response="$(curl -q -g -s --noproxy '*' --max-time 10 -w '\n%{http_code}' \
    "$LOCAL_INFERENCE_URL/models" || true)"
  status="${response##*$'\n'}"
  body="${response%$'\n'*}"
  case "$status" in
    200)
      grep -qF "\"$INFERENCE_MODEL\"" <<<"$body" ||
        fail "vLLM at $LOCAL_INFERENCE_URL does not serve $INFERENCE_MODEL."
      info "vLLM serves $INFERENCE_MODEL."
      ;;
    000) fail "Could not reach vLLM at $LOCAL_INFERENCE_URL." ;;
    *)
      warn "Skipped checking that vLLM serves $INFERENCE_MODEL: $LOCAL_INFERENCE_URL/models" \
        "returned HTTP $status. Investigations fail if the model is not served."
      ;;
  esac
}

start_inference() {
  if [[ "$GPU_BACKEND" == none ]]; then
    # The application validates INFERENCE_BASE_URL and sends INFERENCE_API_KEY under its own
    # transport policy; a second check here would have to duplicate that policy.
    info "GPU_BACKEND=none; using your inference server at INFERENCE_BASE_URL. The workers" \
      "validate the inference settings when they start; whether the server is reachable, accepts" \
      "INFERENCE_API_KEY, and serves INFERENCE_MODEL is checked only by an investigation."
    return
  fi
  local service="vllm-$GPU_BACKEND"
  SERVICES+=("$service")
  # Only vllm-rocm uses it; compose.yaml explains it.
  RENDER_GID="$(getent group render | cut -d: -f3 || true)"
  export RENDER_GID
  info "Starting vLLM ($service, $INFERENCE_MODEL, reasoning parser:" \
    "${VLLM_REASONING_PARSER:-none}); the first start downloads the model and can take several" \
    "minutes. Follow it with: docker compose logs -f $service"
  run_step "$((IMAGE_PULL_TIMEOUT + VLLM_TIMEOUT))" \
    docker compose up -d --wait --wait-timeout "$VLLM_TIMEOUT" "$service" ||
    fail "vLLM did not start or become ready in time; see the output above and:" \
      "docker compose logs $service"
  check_model
}

# Starts a command in its own session and process group, without the lock, logging to a file.
start_process() {
  local name=$1
  shift
  setsid "$@" >"$LOG_DIR/$name.log" 2>&1 9>&- &
  PIDS+=("$!")
  NAMES+=("$name")
}

check_processes() {
  local i
  for i in "${!PIDS[@]}"; do
    if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
      show_log "$LOG_DIR/${NAMES[$i]}.log"
      fail "${NAMES[$i]} stopped unexpectedly; see $LOG_DIR/${NAMES[$i]}.log"
    fi
  done
}

check_containers() {
  local service
  # Through a file, not $(...), so that Ctrl+C does not wait for a hanging Docker command.
  run_step "$DOCKER_STATUS_TIMEOUT" docker compose "${ALL_PROFILES[@]}" ps --status running \
    --services >"$LOG_DIR/compose-status.txt" ||
    fail "Docker did not answer within $DOCKER_STATUS_TIMEOUT seconds; check that it is running."
  for service in "${SERVICES[@]}"; do
    grep -qx "$service" "$LOG_DIR/compose-status.txt" ||
      fail "The $service container stopped unexpectedly; see: docker compose logs $service"
  done
  if [[ "$PHOENIX_RUNNING" == true ]] && ! grep -qx phoenix "$LOG_DIR/compose-status.txt"; then
    PHOENIX_RUNNING=false
    warn "Phoenix stopped unexpectedly; investigations continue, but their traces are dropped." \
      "See: docker compose logs phoenix. Restart it with: docker compose up -d --wait phoenix"
  fi
}

worker_ready() {
  local n
  for ((n = 1; n <= NUM_WORKERS; n++)); do
    grep -qF "Worker started; polling for queued jobs." "$LOG_DIR/worker-$n.log" || return 1
  done
}

start_application() {
  if [[ ! -d frontend/node_modules ]]; then
    info "Installing frontend dependencies…"
    run_step "$NPM_TIMEOUT" npm ci --prefix frontend ||
      fail "npm ci did not finish within $NPM_TIMEOUT seconds or failed; see the output above."
  fi
  info "Starting the API, MCP server, $NUM_WORKERS worker(s), and frontend…"
  start_process api uv run --env-file .env uvicorn agentic_technical_intelligence.api.main:app \
    --timeout-graceful-shutdown 2
  start_process mcp-server \
    uv run --env-file .env python -m agentic_technical_intelligence.mcp_server
  # Logs of workers from an earlier run with a higher NUM_WORKERS would look current.
  rm -f "$LOG_DIR"/worker-*.log
  local n
  # Worker n serves Prometheus metrics on 127.0.0.1:910n (see write_worker_targets).
  for ((n = 1; n <= NUM_WORKERS; n++)); do
    start_process "worker-$n" env "WORKER_METRICS_PORT=$((9100 + n))" \
      uv run --env-file .env python -m agentic_technical_intelligence.worker
  done
  start_process frontend npm --prefix frontend run dev -- --strictPort

  wait_until "$PROCESS_TIMEOUT" curl -sf --max-time 5 "$API_URL/health" ||
    fail "The API did not become ready; see $LOG_DIR/api.log"
  wait_until "$PROCESS_TIMEOUT" port_open "$MCP_PORT" ||
    fail "The MCP server did not become ready; see $LOG_DIR/mcp-server.log"
  wait_until "$PROCESS_TIMEOUT" worker_ready ||
    fail "A worker did not become ready; see $LOG_DIR/worker-*.log"
  wait_until "$PROCESS_TIMEOUT" curl -sf --max-time 5 "$FRONTEND_URL" ||
    fail "The frontend did not become ready; see $LOG_DIR/frontend.log"
}

print_ready() {
  local phoenix="$PHOENIX_URL"
  local metrics="$GRAFANA_URL   (dashboards: Investigation operations, Inference and GPU)"
  [[ "$PHOENIX_ENABLED" == true ]] || phoenix="disabled (PHOENIX_ENABLED=false)"
  if [[ "$MONITORING_ENABLED" != true ]]; then
    metrics="disabled (MONITORING_ENABLED=false)"
  elif [[ "$GRAFANA_RUNNING" != true ]]; then
    metrics="unavailable; see the warnings above"
  fi
  cat <<EOF

────────────────────────────────────────────────────────────────────────
 Ready: $FRONTEND_URL   (model: $INFERENCE_MODEL, workers: $NUM_WORKERS)
 Traces:  $phoenix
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

# Prints the default browser's command, one argument per line: $BROWSER, or the main Exec line of
# the desktop entry that xdg-settings names. Prints nothing unless it is a plain command line,
# without quoting or escapes, whose only field code, if any, is a URL or file list at its end, after
# which the URLs can be appended.
browser_command() {
  local id dir file="" exec_line word words dirs
  if [[ -n "${BROWSER:-}" ]]; then
    exec_line="${BROWSER%%:*}"
  else
    # To a file, not a pipe, which a process the lookup leaves behind would keep this script
    # waiting on.
    timeout -k 2 "$BROWSER_LOOKUP_TIMEOUT" xdg-settings get default-web-browser \
      </dev/null >"$LOG_DIR/default-browser.txt" 2>/dev/null || return 0
    id="$(<"$LOG_DIR/default-browser.txt")"
    [[ "$id" =~ ^[A-Za-z0-9._-]+\.desktop$ ]] || return 0
    dirs="${XDG_DATA_HOME:-$HOME/.local/share}:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"
    IFS=: read -ra dirs <<<"$dirs"
    for dir in "${dirs[@]}"; do
      if [[ -f "$dir/applications/$id" ]]; then
        file="$dir/applications/$id"
        break
      fi
    done
    [[ -n "$file" ]] || return 0
    # The entry's own Exec line, not those of its actions, such as a private window.
    exec_line="$(sed -n '/^\[Desktop Entry\]/,/^\[/{/^Exec=/{s/^Exec=//p;q;}}' "$file")"
  fi
  [[ -n "$exec_line" && ! "$exec_line" =~ [\"\'\\\`\$] ]] || return 0
  read -ra words <<<"$exec_line"
  ((${#words[@]} > 0)) || return 0
  case ${words[${#words[@]} - 1]} in
    %[fFuU]) unset 'words[${#words[@]}-1]' ;;
  esac
  for word in "${words[@]}"; do
    [[ "$word" != *%* ]] || return 0
  done
  ((${#words[@]} == 0)) || printf '%s\n' "${words[@]}"
}

# Opens URLs in the default browser, each once. The URLs are printed anyway, so a failure is
# harmless. They are passed to one browser invocation: a browser can drop one of several URLs that
# separate invocations, such as one xdg-open per URL, hand it at the same moment. If the browser
# command cannot be determined, xdg-open opens each URL instead. Each starts detached in its own
# session, like xdg-open's own browser, so that neither this script's exit nor Ctrl+C here reaches
# the browser, and without this script's lock.
open_urls() {
  if [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    info "No graphical browser available; open $* yourself."
    return
  fi
  local browser=() url
  # Without the lock, which the lookup would otherwise hold for as long as it runs.
  mapfile -t browser < <(browser_command 9>&-)
  # xdg-open, which $BROWSER may name, takes one URL per call, like the fallback below.
  if ((${#browser[@]} > 0)) && [[ "${browser[0]##*/}" != xdg-open ]] &&
    command -v "${browser[0]}" >/dev/null; then
    (setsid "${browser[@]}" "$@" </dev/null >/dev/null 2>&1 9>&- &)
  elif command -v xdg-open >/dev/null; then
    for url in "$@"; do
      (setsid xdg-open "$url" </dev/null >/dev/null 2>&1 9>&- &)
    done
  else
    info "No default browser found; open $* yourself."
  fi
}

# Opens the frontend and, if they were started, Grafana and Phoenix; all are ready by now.
open_browser() {
  local urls=("$FRONTEND_URL")
  [[ "$GRAFANA_RUNNING" != true ]] || urls+=("$GRAFANA_DASHBOARD_URL")
  [[ "$PHOENIX_ENABLED" != true ]] || urls+=("$PHOENIX_URL")
  open_urls "${urls[@]}"
}

# Returns only through an exit: an unexpected stop fails, and a signal runs cleanup.
monitor() {
  local ticks=0
  while true; do
    check_processes
    if ((ticks++ % 5 == 0)); then
      check_containers
    fi
    sleep 2
  done
}

main() {
  check_prerequisites
  read_settings
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  check_ports
  start_containers
  start_phoenix
  start_monitoring
  prepare_database
  start_inference
  start_application
  print_ready
  open_browser
  monitor
}

# Sourcing the script, as its tests do, defines the functions without starting anything.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
