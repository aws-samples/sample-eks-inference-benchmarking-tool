"""Regression checks for per-pod accounting, runnable without a GPU or a cluster. A Kubernetes
Service picks a pod once per TCP connection, so a closed-loop level's keep-alive connections can
split unevenly across vLLM replicas while the node total hides it. pod_balance.py reads each pod's
counters around a level and reports the spread. These checks cover the parts that must not drift:
endpoint validation, because the list travels through an unquoted bash expansion in the Job; the
counter sums, which must ignore aborted requests and the _created series; the verdict thresholds;
skipping a pod after its first failed read; the line formats, which must never match a suite
row regex; and the launcher's EndpointSlice merge, which picks the pods an opt-in run reads. The wire checks run the throughput harness against 8 local mocks behind a seeded proxy
that, like a Service, picks one mock per connection: the imbalance must show, pod routing must
remove it at the same in-flight depth, and a pod left out of the list or on a dead port must make
the accounting INVALID. The suite wire checks run the corpus sweep through main.py suite, once with
--pod-accounting and once with --spread-pods, and read both result files the way
scripts/bench_recap.py does. They talk only to local mocks."""
import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

# Laptop-sized and deterministic, so a level's split depends only on the proxy's seed.
CHECK_ENV = {
    "PROMPT_PROFILE": "coding_completion",
    "MODEL_ID": "mock-model",
    "INSTANCE_TYPE": "verify-local",
    "QUANTIZATION": "none",
    "MIN_DURATION_S": "0",
}
# Each mock admits 4 requests at a time for 0.2 s, so a pod holding more connections queues.
MOCK_ENV = {"MOCK_MAX_SEQS": "4", "MOCK_REQUEST_S": "0.2"}
MOCK_COUNT = 8
PROXY_SEED = 0
# The suite runs the whole corpus sweep, so its mocks serve faster: about 20 s per run.
SUITE_MOCK_ENV = {**MOCK_ENV, "MOCK_REQUEST_S": "0.1"}
SUITE_ARGS = ["--protocol", "corpus", "--reps", "1", "--no-latency", "--skip-accuracy",
              "--no-provenance", "--allow-loopback-latency", "--instance", "mock.xlarge",
              "--config", "c", "--model-tag", "mock", "--quant", "q", "--model-id", "mock-model"]
RECAP_READERS = ("is_open_loop", "c512_row", "c1_ttft", "output_cap", "input_tokens",
                 "output_cell", "recorded_kv")
OPT_IN_LOCK_LINES = ("  routing       :", "  pod accounting:")

# Fixed inputs for the counter checks, with two engines and an aborted request.
METRICS_FIXTURE = "\n".join([
    "# HELP vllm:generation_tokens_total Number of generation tokens processed.",
    "# TYPE vllm:generation_tokens_total counter",
    'vllm:generation_tokens_total{engine="0",model_name="m"} 1200.0',
    'vllm:generation_tokens_total{engine="1",model_name="m"} 800.0',
    'vllm:generation_tokens_created{engine="0",model_name="m"} 1.7e9',
    'vllm:generation_tokens_created{engine="1",model_name="m"} 1.7e9',
    "# TYPE vllm:request_success_total counter",
    'vllm:request_success_total{engine="0",finished_reason="length",model_name="m"} 10.0',
    'vllm:request_success_total{engine="0",finished_reason="stop",model_name="m"} 3.0',
    'vllm:request_success_total{engine="1",finished_reason="length",model_name="m"} 7.0',
    'vllm:request_success_total{engine="1",finished_reason="abort",model_name="m"} 2.0',
    'vllm:request_success_created{engine="0",finished_reason="length",model_name="m"} 1.7e9',
    'vllm:request_success_created{engine="1",finished_reason="abort",model_name="m"} 1.7e9',
])


# Two slices of one Service, with a not-ready pod and vllm-a's address listed in both.
SLICES_FIXTURE = json.dumps({"items": [
    {"metadata": {"name": "z-1"}, "ports": [{"port": 8000}], "endpoints": [
        {"addresses": ["10.0.0.11"], "conditions": {"ready": True},
         "targetRef": {"kind": "Pod", "name": "vllm-a"}},
        {"addresses": ["10.0.0.12"], "conditions": {"ready": True},
         "targetRef": {"kind": "Pod", "name": "vllm-b"}},
        {"addresses": ["10.0.0.13"], "conditions": {"ready": False},
         "targetRef": {"kind": "Pod", "name": "vllm-c"}}]},
    {"metadata": {"name": "z-2"}, "ports": [{"port": 8000}], "endpoints": [
        {"addresses": ["10.0.0.11"], "conditions": {"ready": True},
         "targetRef": {"kind": "Pod", "name": "vllm-a"}},
        {"addresses": ["10.0.0.14"], "conditions": {"ready": True},
         "targetRef": {"kind": "Pod", "name": "vllm-d"}}]}]})
TWO_PORT_SLICES_FIXTURE = json.dumps({"items": [
    *json.loads(SLICES_FIXTURE)["items"],
    {"metadata": {"name": "z-3"}, "ports": [{"port": 8000}, {"port": 8001}], "endpoints": [
        {"addresses": ["10.0.0.15"], "conditions": {"ready": True},
         "targetRef": {"kind": "Pod", "name": "vllm-e"}}]}]})
_passed = 0
_failed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    """Record and print one check result; failures accumulate rather than abort."""
    global _passed, _failed
    if condition:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}" + (f" — {detail}" if detail else ""))


def rejects(csv: str) -> bool:
    """True when parse_endpoints refuses the list with a ValueError naming the bad entry."""
    import pod_balance
    try:
        pod_balance.parse_endpoints(csv)
    except ValueError as exc:
        return csv.split(",")[-1] in str(exc)
    return False


def counters(requests: int, tokens: int) -> tuple[dict, str]:
    """One pod's snapshot entry with no aborts."""
    return {"requests": requests, "aborted": 0, "output_tokens": tokens}, ""


def level_row(per_pod: dict[str, tuple[int, int]], routing: str = "service",
              concurrency: int = 32) -> dict:
    """Balance row for one level whose pods served (requests, tokens) from a zero snapshot."""
    import pod_balance
    pods = [pod_balance.Pod(name, f"http://10.0.0.{i + 1}:8000") for i, name in enumerate(per_pod)]
    before = {name: counters(0, 0) for name in per_pod}
    after = {name: counters(*served) for name, served in per_pod.items()}
    level = {"concurrency": concurrency,
             "successful": sum(r for r, _ in per_pod.values()),
             "output_tokens": sum(t for _, t in per_pod.values()),
             "total_time": 2.0}
    return pod_balance.balance_row(level, routing, pods, before, after, set(), 0.25)


class StubResponse:
    """Just enough of an aiohttp response for fetch_metrics."""
    status = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def text(self) -> str:
        return METRICS_FIXTURE


class StubSession:
    """Records every URL asked for, and raises for any URL containing `broken`."""

    def __init__(self, broken: str) -> None:
        self.broken = broken
        self.urls: list[str] = []

    def get(self, url: str, timeout=None) -> StubResponse:
        self.urls.append(url)
        if self.broken in url:
            raise ConnectionRefusedError(url)
        return StubResponse()


def endpoint_checks() -> None:
    """parse_endpoints must refuse anything a shell could expand or a URL could not hold."""
    import pod_balance

    check("parse_endpoints refuses whitespace", rejects("a=10.0.0.1:8000, b=10.0.0.2:8000"))
    check("parse_endpoints refuses *", rejects("a=10.0.0.1:8000,b*=10.0.0.2:8000"))
    check("parse_endpoints refuses a bad IP", rejects("a=10.0.0.1:8000,b=10.0.0.300:8000"))
    check("parse_endpoints refuses a bad port", rejects("a=10.0.0.1:8000,b=10.0.0.2:65536"))
    dotted = pod_balance.parse_endpoints("vllm-0.example=10.0.0.1:8000,v6=[fd00::1]:8000")
    check("parse_endpoints accepts a pod name with dots, and brackets IPv6 in the URL",
          dotted == [pod_balance.Pod("vllm-0.example", "http://10.0.0.1:8000"),
                     pod_balance.Pod("v6", "http://[fd00::1]:8000")], str(dotted))


def counter_checks() -> None:
    """Counters sum across engines, keep aborts apart, ignore _created, and flag what is missing."""
    import pod_balance

    found, reason = pod_balance.read_counters(METRICS_FIXTURE)
    check("read_counters sums two engines, keeps aborts apart and ignores _created",
          found == {"requests": 20, "aborted": 2, "output_tokens": 2000}, str(found))
    no_tokens = "\n".join(line for line in METRICS_FIXTURE.splitlines()
                          if "generation_tokens" not in line)
    missing, reason = pod_balance.read_counters(no_tokens)
    check("a missing counter returns None with a reason",
          missing is None and pod_balance.GENERATION_TOKENS in reason, f"{missing} {reason!r}")
    before = {"a": counters(10, 100), "b": counters(10, 100)}
    after = {"a": counters(15, 150), "b": counters(2, 20)}
    deltas, problems = pod_balance.level_deltas(before, after)
    check("level_deltas flags a counter that went down",
          problems == ["counter_reset:b"] and list(deltas) == ["a"], f"{problems} {deltas}")


def verdict_checks() -> None:
    """The thresholds that turn per-pod counts into a verdict."""
    cases = [
        ("a 1.20 token spread is ok", "ok",
         level_row({"a": (60, 600), "b": (60, 500)})),
        ("a 1.30 token spread is IMBALANCED", "IMBALANCED",
         level_row({"a": (60, 650), "b": (60, 500)})),
        ("an idle expected-active pod is IMBALANCED under Service routing", "IMBALANCED",
         level_row({"a": (60, 600), "b": (40, 400), "c": (0, 0)})),
        ("an idle expected-active pod is INVALID under pod routing", "INVALID",
         level_row({"a": (60, 600), "b": (40, 400), "c": (0, 0)}, routing="pods")),
        ("fewer than 8 requests per pod is few-requests", "few-requests",
         level_row({"a": (7, 70), "b": (7, 90)})),
        ("a one-pod Service is single-pod", "single-pod",
         level_row({"a": (64, 640)})),
    ]
    for name, verdict, row in cases:
        check(name, row["verdict"] == verdict, f"verdict={row['verdict']} reason={row['reason']}")


def unreachable_checks() -> None:
    """A pod is skipped after its first failed read, and the reason survives split_kv."""
    import pod_balance
    import suite

    pods = pod_balance.parse_endpoints("gone=10.0.0.1:8000,broken=10.0.0.2:8000,up=10.0.0.3:8000")
    unreachable = {"gone"}
    session = StubSession("10.0.0.2")
    taken = asyncio.run(pod_balance.snapshot(session, pods, unreachable))
    check("snapshot makes no request to a pod already unreachable",
          not any("10.0.0.1" in url for url in session.urls), str(session.urls))
    check("snapshot adds a pod whose read raises, and keeps the pod that answered",
          unreachable == {"gone", "broken"} and list(taken) == ["up"],
          f"unreachable={sorted(unreachable)} taken={list(taken)}")
    problems, _ = pod_balance.check_reachable({"vllm-a", "vllm-b"})
    check("check_reachable names every unreachable pod in one reason",
          problems == ["pod_unreachable:vllm-a,vllm-b"], str(problems))
    row = pod_balance.balance_row({"concurrency": 8}, "service",
                                  pod_balance.parse_endpoints("vllm-a=10.0.0.1:8000,"
                                                              "vllm-b=10.0.0.2:8000"),
                                  {}, {}, {"vllm-a", "vllm-b"}, 0.0)
    parsed = suite.split_kv(pod_balance.pod_balance_line(row))
    check("split_kv reads the unreachable reason back as one value",
          parsed.get("reason") == "pod_unreachable:vllm-a,vllm-b"
          and parsed.get("verdict") == "INVALID", str(parsed))


def format_checks() -> None:
    """POD_LEVEL and POD_BALANCE lines must never parse as a suite table row."""
    import pod_balance
    import suite

    rows = [level_row({"a": (60, 600), "b": (60, 500)}),
            level_row({"a": (60, 650), "b": (60, 500)}, concurrency=512),
            level_row({"a": (60, 600), "b": (40, 400), "c": (0, 0)}, routing="pods"),
            level_row({"a": (64, 640)}, concurrency=1)]
    lines = [line for row in rows
             for line in pod_balance.pod_level_lines(row) + [pod_balance.pod_balance_line(row)]]
    regexes = {name: getattr(suite, name) for name in (
        "ROW_THROUGHPUT", "ROW_LATENCY", "ROW_QPS", "ROW_TRACE", "ROW_SHAPE", "ROW_FILL",
        "ROW_SUCCESS")}
    matched = [f"{name}: {line}" for line in lines
               for name, pattern in regexes.items() if pattern.search(line)]
    check(f"{len(lines)} POD_LEVEL and POD_BALANCE lines match none of the 7 suite row regexes",
          bool(lines) and not matched, "; ".join(matched))


def ready_endpoint_checks() -> None:
    """ready_endpoints merges slices, keeps ready pods once each, and refuses a two-port slice."""
    import launcher
    entries, reason = launcher.ready_endpoints(SLICES_FIXTURE)
    check("ready_endpoints merges two slices, drops the not-ready pod and the duplicate address",
          entries == ["vllm-a=10.0.0.11:8000", "vllm-b=10.0.0.12:8000", "vllm-d=10.0.0.14:8000"]
          and reason == "", f"{entries} {reason!r}")
    entries, reason = launcher.ready_endpoints(TWO_PORT_SLICES_FIXTURE)
    check("ready_endpoints refuses a slice with more than one port",
          entries == [] and "2 ports" in reason, f"{entries} {reason!r}")


def static_checks() -> None:
    """Endpoint, counter, verdict, unreachable-pod, line-format and EndpointSlice checks."""
    print("static checks:")
    endpoint_checks()
    counter_checks()
    verdict_checks()
    unreachable_checks()
    format_checks()
    ready_endpoint_checks()


def free_port() -> int:
    """Ask the OS for an unused port, so a check never collides with a dev server."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_mock(port: int, **env: str) -> subprocess.Popen:
    """Launch mock_server.py as a child and wait until /v1/models answers through it."""
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).parent / "mock_server.py")],
        env={**os.environ, "MOCK_PORT": str(port), "MOCK_MODEL_ID": "mock-model", **env},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1):
                return proc
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError("mock server exited during startup")
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("mock server did not become ready within 15s")


def stop(procs: list[subprocess.Popen]) -> None:
    """Kill every child mock and reap it."""
    for proc in procs:
        proc.kill()
        proc.wait()


def run_throughput(port: int, endpoints: str, sweep: str, num_requests: int,
                   routing: str = "service") -> tuple[int, str]:
    """Run main.py throughput against one port with POD_ENDPOINTS set: (exit code, stdout)."""
    env = {**os.environ, **CHECK_ENV,
           "VLLM_API_URL": f"http://127.0.0.1:{port}/v1",
           "POD_ENDPOINTS": endpoints,
           "THROUGHPUT_ROUTING": routing,
           "CONCURRENCY_SWEEP": sweep,
           "NUM_REQUESTS": str(num_requests)}
    done = subprocess.run(
        [sys.executable, str(Path(__file__).parent / "main.py"), "throughput"],
        env=env, capture_output=True, text=True, timeout=600)
    return done.returncode, done.stdout


def start_proxy(ports: list[int]) -> tuple[subprocess.Popen, int]:
    """Start a proxy mock seeded with PROXY_SEED in front of the mocks: (process, its port)."""
    proxy_port = free_port()
    proxy = start_mock(proxy_port, MOCK_PROXY_BACKENDS=",".join(f"127.0.0.1:{p}" for p in ports),
                       MOCK_PROXY_SEED=str(PROXY_SEED))
    return proxy, proxy_port


def through_proxy(ports: list[int], endpoints: str, routing: str = "service") -> tuple[int, str]:
    """Run one level of 32 through a fresh proxy seeded with PROXY_SEED, so every run splits alike.

    Under pod routing the proxy stays the configured endpoint, but the workers bypass it.
    """
    proxy, proxy_port = start_proxy(ports)
    try:
        return run_throughput(proxy_port, endpoints, "32", 64, routing)
    finally:
        stop([proxy])


def kv_lines(stdout: str, kind: str) -> list[dict[str, str]]:
    """Every `kind key=value ...` line of a harness run, split into dicts."""
    import suite
    return [suite.split_kv(line) for line in stdout.splitlines() if line.startswith(kind + " ")]


def tail_ratio(stdout: str) -> float:
    """The summary table's p99/p50 for the run's only level, or 0 when no row parsed."""
    import suite
    rows = [suite.ROW_THROUGHPUT.match(line) for line in stdout.splitlines()]
    rows = [row for row in rows if row]
    if len(rows) != 1:
        return 0.0
    p50, p99 = float(rows[0].group(4)), float(rows[0].group(5))
    return p99 / p50 if p50 else 0.0


def endpoint_list(ports: list[int], leave_out: str = "") -> str:
    """The POD_ENDPOINTS value naming each mock as mock-<i>, without the one named leave_out."""
    return ",".join(f"mock-{i}=127.0.0.1:{port}" for i, port in enumerate(ports)
                    if f"mock-{i}" != leave_out)


def imbalance_checks(ports: list[int]) -> str:
    """Service-style routing through the proxy splits the level unevenly; return the busiest pod."""
    code, out = through_proxy(ports, endpoint_list(ports))
    balance = kv_lines(out, "POD_BALANCE")
    levels = kv_lines(out, "POD_LEVEL")
    success = kv_lines(out, "REQUEST_SUCCESS")
    split = {pod["pod"]: int(pod["requests"]) for pod in levels}
    ratio = tail_ratio(out)
    print(f"        (for the record: requests per pod {split}, p99/p50={ratio:.2f}, "
          f"POD_BALANCE {balance[0] if balance else 'missing'})")
    check("the harness exits 0 with accounting on", code == 0, f"exit {code}")
    check("Service-style routing reproduces the imbalance: verdict=IMBALANCED",
          [b.get("verdict") for b in balance] == ["IMBALANCED"], str(balance))
    check("the level's p99/p50 is at least 1.5, like the DP8 file", ratio >= 1.5,
          f"p99/p50={ratio:.2f}")
    ok = int(success[0]["ok"]) if len(success) == 1 else -1
    check("the summed POD_LEVEL requests equal the REQUEST_SUCCESS ok count",
          len(split) == MOCK_COUNT and sum(split.values()) == ok,
          f"pods={len(split)} sum={sum(split.values())} ok={ok}")
    return max(split, key=split.get) if split else "mock-0"


def short_list_checks(ports: list[int], busiest: str) -> None:
    """A list that leaves out a pod with traffic undercounts, which must read INVALID."""
    code, out = through_proxy(ports, endpoint_list(ports, leave_out=busiest))
    balance = kv_lines(out, "POD_BALANCE")
    check(f"POD_ENDPOINTS naming 7 of the 8 mocks (without {busiest}) is INVALID counters_short",
          code == 0 and len(balance) == 1 and balance[0].get("verdict") == "INVALID"
          and balance[0].get("reason", "").startswith("counters_short:"),
          f"exit {code} {balance}")


def fix_checks(ports: list[int]) -> None:
    """Pod routing pins 4 workers to each mock, which removes the imbalance at the same depth."""
    code, out = through_proxy(ports, endpoint_list(ports), routing="pods")
    balance = kv_lines(out, "POD_BALANCE")
    fill = kv_lines(out, "CONCURRENCY_FILL")
    ratio = tail_ratio(out)
    level = balance[0] if len(balance) == 1 else {}
    token_spread = float(level.get("token_spread", "nan").replace("-", "nan"))
    print(f"        (for the record: p99/p50={ratio:.2f}, "
          f"POD_BALANCE {level or 'missing'})")
    check("pod routing exits 0", code == 0, f"exit {code}")
    check("pod routing removes the imbalance: verdict=ok with active=8",
          level.get("verdict") == "ok" and level.get("active") == str(MOCK_COUNT), str(balance))
    check("pod routing's token spread is at most 1.05", token_spread <= 1.05,
          f"token_spread={level.get('token_spread')}")
    check("pod routing's p99/p50 is at most 1.2", 0 < ratio <= 1.2, f"p99/p50={ratio:.2f}")
    check("pod routing still peaks at 32 in flight: CONCURRENCY_FILL peak=32",
          [f.get("peak") for f in fill] == ["32"], str(fill))


def dead_port_checks(port: int) -> None:
    """A pod on a dead port is INVALID at every level, and no level after the first reads at all."""
    endpoints = f"live=127.0.0.1:{port},dead=127.0.0.1:{free_port()}"
    code, out = run_throughput(port, endpoints, "2,4,8", 16)
    balance = kv_lines(out, "POD_BALANCE")
    check("a dead-port pod is INVALID with reason=pod_unreachable:dead at all 3 levels",
          code == 0 and len(balance) == 3
          and all(b.get("verdict") == "INVALID" and b.get("reason") == "pod_unreachable:dead"
                  for b in balance), f"exit {code} {balance}")
    later = [b.get("read_s") for b in balance[1:]]
    check("every level after the first has read_s=0",
          len(later) == 2 and all(float(read_s or "nan") == 0 for read_s in later), str(later))


def wire_checks() -> None:
    """Drive the real throughput harness against local mocks."""
    print("wire checks (8 mocks behind a seeded per-connection proxy):")
    mocks: list[subprocess.Popen] = []
    try:
        ports = []
        for _ in range(MOCK_COUNT):
            ports.append(free_port())
            mocks.append(start_mock(ports[-1], **MOCK_ENV))
        busiest = imbalance_checks(ports)
        fix_checks(ports)
        short_list_checks(ports, busiest)
        dead_port_checks(ports[0])
    finally:
        stop(mocks)


def run_suite(ports: list[int], flag: str, out_dir: Path) -> tuple[int, Path | None]:
    """Run main.py suite through a fresh proxy, all mocks listed: (exit code, result file)."""
    proxy, proxy_port = start_proxy(ports)
    try:
        done = subprocess.run(
            [sys.executable, str(Path(__file__).parent / "main.py"), "suite", *SUITE_ARGS,
             "--endpoint", f"http://127.0.0.1:{proxy_port}/v1",
             "--pod-endpoints", endpoint_list(ports), flag, "--out-dir", str(out_dir)],
            capture_output=True, text=True, timeout=600)
    finally:
        stop([proxy])
    files = sorted(out_dir.glob("*.txt"))
    return done.returncode, files[0] if len(files) == 1 else None


def aggregate_rows(text: str) -> int:
    """How many level rows the AGGREGATE table holds, read between it and REQUEST SUCCESS."""
    table = text.split("AGGREGATE", 1)[-1].split("REQUEST SUCCESS", 1)[0]
    return len(re.findall(r"(?m)^\s+\d+(\s+[0-9.]+){4}$", table))


def without_pod_lines(text: str) -> str:
    """The file without its two opt-in lock lines and its PER-POD BALANCE section."""
    lines = text.splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith("PER-POD BALANCE")]
    if heads:
        end = next((i for i in range(heads[0], len(lines)) if not lines[i]), len(lines))
        lines = lines[:heads[0] - 1] + lines[end:]
    return "\n".join(line for line in lines if not line.startswith(OPT_IN_LOCK_LINES)) + "\n"


def bench_recap():
    """Import scripts/bench_recap.py, the one reader of result-file content."""
    import config
    scripts = str(config.PROJECT_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import bench_recap as module
    return module


def recap_values(text: str) -> dict:
    """What every bench_recap.py reader takes from a result file."""
    return {name: getattr(bench_recap(), name)(text) for name in RECAP_READERS}


def suite_file_checks(code: int, path: Path | None, label: str) -> str:
    """Both suite runs exit 0 and write one file whose AGGREGATE table bench_recap.py reads."""
    text = path.read_text() if path else ""
    check(f"the {label} suite run exits 0 and writes one result file", code == 0 and bool(path),
          f"exit {code} file={path}")
    check(f"the {label} file has six AGGREGATE rows and bench_recap.c512_row() reads 512",
          aggregate_rows(text) == 6 and bench_recap().c512_row(text) is not None,
          f"rows={aggregate_rows(text)} c512={bench_recap().c512_row(text)}")
    return text


def suite_service_checks(ports: list[int], out_dir: Path) -> None:
    """--pod-accounting through the proxy: IMBALANCED, and invisible to every bench_recap reader."""
    code, path = run_suite(ports, "--pod-accounting", out_dir / "service")
    text = suite_file_checks(code, path, "--pod-accounting")
    stripped = without_pod_lines(text)
    check("every bench_recap.py reader reads the Service-routed file as if it had no pod lines",
          "PER-POD" not in stripped and recap_values(text) == recap_values(stripped),
          f"{recap_values(text)} != {recap_values(stripped)}")
    check("the Service-routed file shows IMBALANCED in its PER-POD BALANCE section",
          any(line.startswith("  conc=") and "verdict=IMBALANCED" in line
              for line in text.split("PER-POD BALANCE", 1)[-1].splitlines()),
          "no IMBALANCED row")


def suite_spread_checks(ports: list[int], out_dir: Path) -> None:
    """--spread-pods: a -podspread file whose lock records pod routing."""
    code, path = run_suite(ports, "--spread-pods", out_dir / "spread")
    text = suite_file_checks(code, path, "--spread-pods")
    check("the spread file's name contains -podspread-corpus-",
          bool(path) and "-podspread-corpus-" in path.name, str(path))
    check("the spread file's lock says routing: pods",
          bool(re.search(r"(?m)^\s+routing\s+:\s+pods\b", text)), "no routing: pods lock line")


def suite_wire_checks() -> None:
    """Drive main.py suite against local mocks, once Service-routed and once pod-routed."""
    print("suite wire checks (corpus sweep, 8 mocks behind a seeded per-connection proxy):")
    mocks: list[subprocess.Popen] = []
    try:
        ports = []
        for _ in range(MOCK_COUNT):
            ports.append(free_port())
            mocks.append(start_mock(ports[-1], **SUITE_MOCK_ENV))
        with tempfile.TemporaryDirectory(prefix="verify-balance-") as scratch:
            suite_service_checks(ports, Path(scratch))
            suite_spread_checks(ports, Path(scratch))
    finally:
        stop(mocks)


def main() -> int:
    """Run all checks; exit nonzero if any FAILED."""
    static_checks()
    wire_checks()
    suite_wire_checks()
    print(f"\n{_passed} passed, {_failed} failed")
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
