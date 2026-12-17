"""Samples vLLM and DCGM Exporter metrics every METRICS_INTERVAL_S seconds of a throughput sweep on
its own session, one tab-separated METRICS_FILE row per sample tagged with the level in flight."""
import asyncio
import sys
import time

import aiohttp

import config
from pod_balance import Pod, fetch_metrics
from stats import parse_prometheus, utc_stamp

HISTOGRAMS = ("iteration_tokens_total", "time_to_first_token_seconds",
              "inter_token_latency_seconds", "request_queue_time_seconds",
              "request_prefill_time_seconds", "request_decode_time_seconds",
              "e2e_request_latency_seconds")
VLLM_NAMES = {"vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
              "vllm:num_preemptions_total", "vllm:prompt_tokens_total",
              "vllm:generation_tokens_total",
              *(f"vllm:{name}_{part}" for name in HISTOGRAMS for part in ("sum", "count"))}
# The labels that tell series apart; the rest repeat on every series and are dropped.
KEPT_LABELS = ("engine", "gpu", "pod")
SOURCES = (Pod("vllm", config.VLLM_API_URL.removesuffix("/v1")),
           Pod("dcgm", "http://dcgm-exporter.dcgm-exporter.svc.cluster.local:9400"))


async def read(session, pod: Pod) -> tuple[list[str], dict[str, float]]:
    """One source's [milliseconds, error] cells and its recorded series, keyed name{kept labels}."""
    started = time.perf_counter()
    text, error = await fetch_metrics(session, pod)
    series = {}
    for name, labels, value in parse_prometheus(text):
        if name in VLLM_NAMES if pod.name == "vllm" else name.startswith("DCGM_FI_"):
            kept = ",".join(f'{key}="{labels[key]}"' for key in KEPT_LABELS if key in labels)
            series[f"{name}{{{kept}}}"] = value
    elapsed = f"{(time.perf_counter() - started) * 1000:.0f}"
    return [elapsed, error or ("" if series else "no_series")], series


async def start(state: dict) -> asyncio.Task:
    """Read both sources once, exiting before any load if one fails, then sample until stopped."""
    session = aiohttp.ClientSession()
    first = await asyncio.gather(*(read(session, pod) for pod in SOURCES))
    failed = [f"{pod.name} at {pod.base_url}: {cells[1]}"
              for pod, (cells, _) in zip(SOURCES, first) if cells[1]]
    if failed:
        await session.close()
        sys.exit(f"metrics sampling cannot read {'; '.join(failed)}")
    columns = [key for _, series in first for key in series]
    out = open(config.METRICS_FILE, "a", encoding="utf-8")
    if out.tell() == 0:
        print("\t".join(["utc", "concurrency", "vllm_ms", "vllm_error", "dcgm_ms", "dcgm_error",
                         *columns]), file=out)
    return asyncio.create_task(record(session, out, state, columns))


async def record(session, out, state: dict, columns: list[str]) -> None:
    """Append one row every interval, tagged with state["concurrency"], until cancelled."""
    async with session:
        with out:
            while True:
                reads = await asyncio.gather(*(read(session, pod) for pod in SOURCES))
                values = {key: value for _, series in reads for key, value in series.items()}
                cells = [utc_stamp("%Y-%m-%dT%H:%M:%S.%fZ"), str(state["concurrency"]),
                         *(cell for cells, _ in reads for cell in cells),
                         *(f"{values[key]:.15g}" if key in values else "" for key in columns)]
                print("\t".join(cells), file=out, flush=True)
                await asyncio.sleep(config.METRICS_INTERVAL_S)


async def stop(task: asyncio.Task | None) -> None:
    """Cancel the sampler and wait for it to close its file and session."""
    if task and task.cancel():
        await asyncio.gather(task, return_exceptions=True)
