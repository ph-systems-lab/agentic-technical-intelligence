# Metrics with Prometheus and Grafana

This guide covers the local Prometheus and Grafana setup, the metrics the platform exposes, and the
two Grafana dashboards: what each panel shows, how to read it under load, and how to reproduce a
demonstration in which Grafana shows the operational load while [Phoenix](phoenix.md) shows the
agent's reasoning. Monitoring is best effort: investigations run the same whether or not Prometheus
and Grafana are running.

## Start Prometheus and Grafana

They run in Docker Compose under the `monitoring` profile. Both launchers start them (on Linux also
the GPU exporter for `GPU_BACKEND`) unless `MONITORING_ENABLED=false`, open the **Investigation
operations** dashboard at <http://localhost:3000/d/ati-investigations>, and stop only what they
started. By hand:

```bash
docker compose --profile monitoring up -d --wait prometheus grafana
docker compose --profile monitoring stop prometheus grafana
# With GPU metrics: add gpu-metrics-rocm (AMD) or gpu-metrics-cuda (NVIDIA) to both commands.
```

Grafana is at <http://localhost:3000>, with the local Prometheus as its default datasource, and
Prometheus at <http://localhost:9090> (**Status > Target health**). Both run without sign-in and
listen on `127.0.0.1` only. Prometheus keeps metrics for seven days, up to 1 GB, in the
`prometheus-data` volume; Grafana keeps its state in `grafana-data`.

### Scrape targets

Prometheus scrapes the targets in `monitoring/prometheus/prometheus.yml`: itself, vLLM on
`127.0.0.1:8002` (`inference` job), the GPU exporters on `127.0.0.1:9100` (AMD) and `9400` (NVIDIA)
(`gpu` job), the API's `/metrics` on `127.0.0.1:8000`, and the workers. The `inference` and `gpu`
jobs are scraped every 2 seconds, the others every 15. Targets that are not running, such as the
exporter for the GPU you do not have, show as down.

Worker targets come from a file. Each launcher writes one target per worker, from `NUM_WORKERS`, to
`monitoring/prometheus/generated/workers.json` (ignored by Git), which Compose mounts through
`PROMETHEUS_TARGETS_DIR`. After changing `NUM_WORKERS`, restart only the launcher; Prometheus picks
up the new targets within 30 seconds. Prometheus started without a launcher reads the committed
`monitoring/prometheus/targets/workers.json` (workers 1 to 4). If a launcher reuses a running
Prometheus that mounts other worker targets, it warns and explains how to replace it.

Apply an edited configuration file with `docker compose --profile monitoring restart prometheus`.
A restart keeps the container's mounts, so it does not apply a change of which configuration or
targets directory is mounted (`PROMETHEUS_CONFIG`, `PROMETHEUS_TARGETS_DIR`, or the Compose
volumes). For that, recreate Prometheus: with a launcher, remove it with
`docker compose --profile monitoring rm --stop --force prometheus` and let the next start create
it; without one, run
`docker compose --profile monitoring up -d --wait --force-recreate --no-deps prometheus`.

Both containers use host networking, as vLLM does, so `127.0.0.1` inside Prometheus is the host's
loopback address. Host-run processes therefore never listen on another address, and no ports are
published beyond `127.0.0.1`.

### On macOS

Docker Desktop supports host networking from version 4.34, but it is off by default: sign in, enable
**Settings > Resources > Network > Enable host networking**, and apply and restart. Without it,
Prometheus and Grafana are unreachable and scrape nothing, and the launcher warns and continues.
Colima needs no setting.

Host networking on macOS shares the loopback address of Docker's Linux VM, not the Mac's, so
`scripts/run_local_mac.sh` mounts `monitoring/prometheus/prometheus-mac.yml` (through
`PROMETHEUS_CONFIG`). It scrapes the API, workers, and vLLM Metal at `host.docker.internal`, which
reaches the Mac's loopback address, and has no GPU job. A Prometheus started with `prometheus.yml`
must be removed first, as the script warns. Validated with Colima. The Investigation operations
dashboard works as on Linux. The inference panels show data only if vLLM Metal serves vLLM's
metrics, which has not been validated, and the GPU panels show **No data**.

## Metrics

Metric labels must never contain customer IDs, investigation IDs, prompts, credentials, or other
sensitive or high-cardinality values.

### Application metrics

The API serves `GET /metrics` without authentication. It contains only counts, durations, and fixed
labels, and must be restricted before any non-local deployment. Each worker serves its own metrics
on `127.0.0.1` at `WORKER_METRICS_PORT`; the launchers give worker _n_ port `9100 + n`. If the port
is taken, the worker logs a warning and runs without metrics.

Current-state gauges, read from PostgreSQL by the API at each scrape, so they stay correct across
restarts and any number of workers:

| Metric | Description |
| --- | --- |
| `ati_jobs{status}` | Jobs by status: `queued` (the queue depth), `running`, `completed`, `failed`. |
| `ati_investigations{status}` | Investigations by status: `pending`, `running`, `completed`, `failed`. |
| `ati_jobs_lease_expired` | Running jobs whose lease expired, awaiting recovery. |
| `ati_queue_oldest_job_age_seconds` | Age of the oldest queued job; `0` when none is queued. |
| `ati_investigation_state_up` | `1` if the scrape read the state; if `0`, the gauges above are absent. |

Worker metrics count what one process did since it started and reset on restart, which `rate()` and
`increase()` handle; sum them across workers:

| Metric | Description |
| --- | --- |
| `ati_worker_job_claims_total{kind}` | Claims: `new`, or `recovered` after a lease expired. |
| `ati_worker_job_attempts_total{outcome}` | `completed`, `failed`, `canceled` (shutdown or lease loss; left to recovery), `lease_lost` (result discarded), `error` (recovered after the lease expires), or `unauthorized` (failed without execution). |
| `ati_worker_job_execution_seconds{outcome}` | Duration of executed attempts, by the same outcomes except `unauthorized`. |
| `ati_worker_job_queue_wait_seconds` | Time from enqueueing to the first claim. |
| `ati_worker_active_jobs` | `0` or `1`. With `count(up{job="worker"} == 1)`, the capacity, it shows utilization. |
| `ati_worker_credential_retries_total` | Executions retried because the MCP server rejected an active lease's credential. |
| `ati_worker_processing_errors_total` | Unexpected errors in the processing loop, such as an unreachable database. |

The API also records `ati_api_requests_total{method,route,status}` and
`ati_api_request_duration_seconds{method,route}` (until the response or event stream starts), with
routes labeled by template, or `unmatched`. Both processes report standard Python process metrics on
Linux. Investigations have no `canceled` status: a canceled attempt leaves its job to recovery.

### Inference metrics

Prometheus scrapes vLLM's own `/metrics` as the `inference` job. The most useful ones in vLLM 0.33.0,
each with `engine` and `model_name` labels:

| Metric | Description |
| --- | --- |
| `vllm:num_requests_running`, `vllm:num_requests_waiting` | Requests in the running batch (inference concurrency) and waiting for capacity. |
| `vllm:kv_cache_usage_perc` | KV cache in use, from `0` to `1`. |
| `vllm:time_to_first_token_seconds`, `vllm:e2e_request_latency_seconds`, `vllm:request_queue_time_seconds` | Histograms of time to first token, request duration, and queue time. |
| `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`, `vllm:inter_token_latency_seconds` | Histograms of prefill, decode, and inter-token time. |
| `vllm:prompt_tokens_total`, `vllm:generation_tokens_total` | Prompt and generated tokens. |
| `vllm:request_success_total{finished_reason}` | Finished requests: `stop`, `length`, `abort`, `error`, or `repetition`. |
| `vllm:num_preemptions_total` | Requests preempted for lack of KV cache space. |

vLLM has no throughput metric; use `rate(vllm:generation_tokens_total[1m])`. For example, the 95th
percentile TTFT is
`histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))`.
`curl http://127.0.0.1:8002/metrics` lists everything vLLM reports.

### GPU metrics

- **AMD (`gpu-metrics-rocm`):** node_exporter with only its `drm` collector, which reads amdgpu
  sysfs files. `node_drm_gpu_busy_percent` is utilization; `node_drm_memory_vram_used_bytes` and
  `node_drm_memory_vram_size_bytes` are VRAM used and total, labeled by `card`. Temperature and
  power are not collected. Validated under inference load on a Radeon AI PRO R9700.
- **NVIDIA (`gpu-metrics-cuda`):** NVIDIA's DCGM exporter, which needs the NVIDIA Container Toolkit.
  `DCGM_FI_DEV_GPU_UTIL` is utilization; `DCGM_FI_DEV_FB_USED` and `DCGM_FI_DEV_FB_FREE` are VRAM in
  MiB. Configured but not validated on NVIDIA hardware. On GeForce cards, DCGM omits unsupported
  metrics such as `DCGM_FI_PROF_*`.
- **Apple Silicon:** not collected. Containers cannot see the Mac's GPU.

vLLM reserves its VRAM share when it starts, so VRAM use barely changes with load;
`vllm:kv_cache_usage_perc` shows how much of the reserve requests use. Gauges are recorded only at
scrapes, so a burst shorter than 2 seconds between two scrapes is missed; counters and histograms
still count it.

#### Checking a zero AMD reading

The `drm` collector may report `0` when a driver file is missing or unreadable, so a zero is not
necessarily real idleness. Check the files it reads for the card, here `card1`:

```bash
cat /sys/class/drm/card1/device/gpu_busy_percent      # utilization, in percent
cat /sys/class/drm/card1/device/mem_info_vram_used    # VRAM used, in bytes
cat /sys/class/drm/card1/device/mem_info_vram_total   # VRAM size, in bytes
```

All three must exist and be readable. `gpu_busy_percent` should rise above zero during inference;
`mem_info_vram_used` may stay roughly constant because vLLM reserves its memory at startup.

## Dashboards

Both dashboards are in the **Agentic Technical Intelligence** folder (**Dashboards** in the menu)
and link to each other at the top right. They are provisioned from
`monitoring/grafana/dashboards/` on every Grafana start; no import is needed. They cannot be saved
from the UI: to change one, edit it, export it as JSON (**Export > Export as JSON**), and replace
its file.

Hover over the **i** next to a panel title for a description of the panel. A panel that shows
**No data** or **Unavailable** has no measurements, for example because vLLM or a GPU exporter is
not running; it never shows a missing metric as zero.

### Investigation operations

The queue and investigation state comes from PostgreSQL, read by the API when Prometheus scrapes
it. Worker activity comes from each worker. Both are scraped every 15 seconds, and the dashboard
refreshes as often.

| Panel | What it shows | How to read it |
| --- | --- | --- |
| Queued jobs, Running jobs | Jobs waiting for a worker and jobs being executed. | Queued jobs while every worker is busy means the workers are the bottleneck. |
| Oldest queued job | How long the oldest queued job has waited. | Orange after a minute, red after five. |
| Busy / running workers | Workers executing a job, and worker processes Prometheus reaches. | Each worker runs one investigation at a time, so running workers is the capacity. |
| Awaiting recovery | Running jobs whose worker stopped, so their lease expired. | Another worker reclaims them and resumes from the checkpoint; see Recovery and retries. |
| Queue state source | Whether the API could read the state from PostgreSQL. | `Database unreadable` or `API not reachable` explains empty queue panels. |
| Jobs queued and running | The same counts over time. | |
| Worker utilization | Busy against running workers over time. | Busy equal to running while jobs queue means more workers (`NUM_WORKERS`) would help. |
| Queue wait | Median and 95th percentile time from submission to the first claim. | |
| Completed attempt duration | Median and 95th percentile time workers took for completed investigations. | Most of it is waiting for inference; compare with Request latency. |
| Finished attempts by outcome | Attempts that ended in the last 5 minutes, by outcome. | `completed` and `failed` finish an investigation; `canceled`, `lease_lost`, and `error` leave it to recovery. |
| Recovery and retries | Expired leases, recovered claims, credential retries, and processing errors. | All stay at zero in normal operation. |

Investigations are rare compared with scrapes, so the percentile and outcome panels use a sliding
window (5 or 10 minutes) instead of the scrape interval: each point covers the window that ends at
that time, and the line fades out a window after the last event. Percentiles are estimated from
histogram buckets and are coarse with few investigations. Rate-based counts are extrapolated by
Prometheus, so they need not be whole numbers.

### Inference and GPU

vLLM and the GPU exporters are scraped every 2 seconds, and these panels query at that resolution
(their minimum interval is 2 seconds, while the datasource default stays at 15 seconds for the other
metrics). The dashboard refreshes every 5 seconds. Gauges such as running requests and GPU
utilization show the peak within each point's interval, so short bursts stay visible when zoomed
out, but a burst shorter than 2 seconds between two scrapes is still missed.

| Panel | What it shows | How to read it |
| --- | --- | --- |
| Requests running and waiting | Requests in vLLM's batch (the inference concurrency) and requests queued for capacity. | With _n_ busy workers, up to _n_ requests run at once. Waiting requests mean vLLM is saturated. |
| KV cache usage | Share of the KV cache that requests use. | Near 100%, requests wait or are preempted. |
| Time to first token | Median and 95th percentile time from a request's arrival to its first token. | Grows with queueing and long prompts. |
| Request latency | Median and 95th percentile time from arrival to the last token. | One investigation sends several requests. |
| Token throughput | Prompt tokens (prefill) and generated tokens (decode) per second. | Generated tokens per second rises with concurrency until the GPU saturates. |
| Prefill and decode time per request | Mean time requests spent in prefill and in decode. | |
| GPU utilization | Share of time each GPU was busy. | Near 100% under concurrent inference. |
| VRAM used | GPU memory used, with each GPU's total as a dashed line. | vLLM reserves its memory at startup, so this barely moves; use KV cache usage instead. |

#### Choosing the GPU

AMD GPUs appear by DRM card, such as `card0` and `card1`. Every amdgpu device appears, including an
integrated GPU, and the numbering depends on the machine: on the validation machine, `card0` was
the integrated GPU and `card1` the Radeon AI PRO R9700. Use the **AMD GPU** selector at the top to
show only the cards you want; the dashed total in **VRAM used** tells them apart (the integrated
GPU has much less). To identify cards exactly, query `node_drm_card_info` in Grafana's **Explore**.

The AMD exporter may report `0` when a driver file is missing or unreadable, so a GPU that stays at
0% under load needs checking; see
[Checking a zero AMD reading](#checking-a-zero-amd-reading). NVIDIA GPUs appear by index,
as `NVIDIA GPU 0`, when the `gpu-metrics-cuda` exporter runs; this is configured but not validated
on NVIDIA hardware.

## Reproduce the demonstration

1. In `.env`, set `NUM_WORKERS=4` and keep `MONITORING_ENABLED` and `PHOENIX_ENABLED` unset or
   `true`. On Linux, `GPU_BACKEND=rocm` or `cuda` also starts the matching GPU exporter.
2. Run `scripts/run_local.sh`. When it prints `Ready`, the frontend, Phoenix, and the Investigation
   operations dashboard are open.
3. Submit an investigation in the frontend as `alice`, for example "API calls return 401 since the
   key rotation yesterday" for `CUST-1001`, and follow it to its diagnosis. In Phoenix, open its
   trace to see the decisions, reasoning, and tool calls; see [phoenix.md](phoenix.md).
4. Queue more investigations at once than there are workers, for example six from a second
   terminal:

   ```bash
   for i in 1 2 3 4 5 6; do
     uv run --env-file .env python scripts/debug_investigation.py \
       --problem "Our nightly integration started getting 401 errors from the API this week." &
   done; wait
   ```

5. Watch **Investigation operations**: queued jobs rise to two, busy workers reach four, and the
   queued jobs drain as investigations finish and appear under **Finished attempts by outcome**.
   Open **Inference and GPU**: running requests rise to the number of busy workers, and token
   throughput and GPU utilization rise with them. Each investigation also appears in Phoenix.
6. Remove the debug investigations afterwards with
   `uv run --env-file .env python scripts/debug_investigation.py --cleanup`.

In Prometheus, `max_over_time(vllm:num_requests_running[5m])` shows the peak inference concurrency,
and `max_over_time(node_drm_gpu_busy_percent[5m])` (AMD) or `max_over_time(DCGM_FI_DEV_GPU_UTIL[5m])`
(NVIDIA) the peak GPU utilization. On the R9700 with the 8B model and `NUM_WORKERS=4`, four
concurrent investigations ran up to four inference requests at once. Sixteen concurrent requests
sent directly to vLLM ran at about 650 tokens/s and 100% GPU utilization.

`Ctrl+C` stops the launcher. It stops Prometheus, Grafana, and the GPU exporter only if it started
them; monitoring that was already running keeps running.
