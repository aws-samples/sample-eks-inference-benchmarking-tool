"""Per-pod accounting for a closed-loop level served by several vLLM pods behind one Service. In
kube-proxy's iptables mode a ClusterIP Service picks a pod uniformly at random for each new TCP
connection, with no round-robin, and connection tracking keeps that connection on that pod. A
level's keep-alive connections can therefore split unevenly across pods while the summary table
reports only the node total. This module reads each pod's vLLM counters over HTTP before and after
a level, outside the measured window, and turns the difference into per-pod POD_LEVEL lines and one
POD_BALANCE verdict per level.

Each check returns (problems, notes) and balance_row() only concatenates them. A problem makes the
level's accounting INVALID; a note is an imbalance finding that leaves it valid. A pod whose read
fails joins the caller's unreachable set and is never read again by that caller."""
import asyncio
import ipaddress
import math
import re
import time
from typing import NamedTuple

import aiohttp

import config
from stats import parse_prometheus

# ---------------------------------------------------------------------------- #
#                                  CONSTANTS                                   #
# ---------------------------------------------------------------------------- #
GENERATION_TOKENS = "vllm:generation_tokens_total"
REQUEST_SUCCESS = "vllm:request_success_total"
# The finished_reason counted as aborted, apart from completed requests.
ABORT_REASON = "abort"
COUNTER_KEYS = ("requests", "aborted", "output_tokens")
# Upper bound on one /metrics read.
FETCH_TIMEOUT_S = 10.0
# Wall-clock limit on the settled snapshot, reads included.
SETTLE_LIMIT_S = 10.0
# Pause between re-reads while a pod's counters lag the client's count.
SETTLE_INTERVAL_S = 0.5
# Largest relative gap allowed between summed pod output tokens and the client's sum.
TOKEN_TOLERANCE = 0.01
# A DNS-1123 subdomain, the form Kubernetes allows for a pod name.
POD_NAME = re.compile(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*")
POD_NAME_MAX = 253
PORT = re.compile(r"[0-9]{1,5}")

# Problems make a level INVALID; notes are imbalance findings that leave it valid.
Findings = tuple[list[str], list[str]]
# Pod name to (counters, reason); counters is None, with a reason, when a counter is missing.
Snapshot = dict[str, tuple[dict | None, str]]


class Pod(NamedTuple):
    """One Service endpoint, named for its pod and reachable at base_url without the Service."""
    name: str
    base_url: str


# ---------------------------------------------------------------------------- #
#                                  ENDPOINTS                                   #
# ---------------------------------------------------------------------------- #
def valid_address(host: str) -> bool:
    """True for a bare IPv4 or IPv6 address with no zone index."""
    if "%" in host:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def entry_problem(name: str, host: str, port: str) -> str:
    """Name what is wrong with one endpoint's parts, or return "" when nothing is."""
    if len(name) > POD_NAME_MAX or not POD_NAME.fullmatch(name):
        return f"the name {name!r} is not a DNS-1123 subdomain"
    if not valid_address(host):
        return f"the address {host!r} is not an IP address"
    if not PORT.fullmatch(port) or not 1 <= int(port) <= 65535:
        return f"the port {port!r} is not an integer from 1 to 65535"
    return ""


def parse_entry(entry: str) -> Pod:
    """Turn one name=ip:port entry into a Pod, raising ValueError that names the entry."""
    name, _, target = entry.partition("=")
    host, _, port = target.rpartition(":")
    bare = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    problem = entry_problem(name, bare, port)
    if problem:
        raise ValueError(f"bad pod endpoint {entry!r}: {problem}; expected name=ip:port")
    url_host = f"[{bare}]" if ":" in bare else bare
    return Pod(name, f"http://{url_host}:{port}")


def parse_endpoints(csv: str) -> list[Pod]:
    """Parse a name=ip:port,... list into Pods; an empty string means no accounting."""
    if not csv:
        return []
    pods = [parse_entry(entry) for entry in csv.split(",")]
    names = [pod.name for pod in pods]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"pod endpoint names repeat: {','.join(repeated)}")
    return pods


# ---------------------------------------------------------------------------- #
#                                   COUNTERS                                   #
# ---------------------------------------------------------------------------- #
def read_counters(metrics: str) -> tuple[dict | None, str]:
    """Sum one pod's counters across engines: (counters, "") or (None, the missing counter)."""
    samples = parse_prometheus(metrics)
    present = {name for name, _, _ in samples}
    missing = [name for name in (GENERATION_TOKENS, REQUEST_SUCCESS) if name not in present]
    if missing:
        return None, f"missing_counter:{','.join(missing)}"
    finished = [(labels.get("finished_reason"), value)
                for name, labels, value in samples if name == REQUEST_SUCCESS]
    return {
        "requests": round(sum(value for reason, value in finished if reason != ABORT_REASON)),
        "aborted": round(sum(value for reason, value in finished if reason == ABORT_REASON)),
        "output_tokens": round(sum(value for name, _, value in samples
                                   if name == GENERATION_TOKENS)),
    }, ""


async def fetch_metrics(session, pod: Pod, timeout_s: float = FETCH_TIMEOUT_S) -> tuple[str, str]:
    """GET one pod's /metrics: (text, "") on success, ("", the reason) on any failure."""
    try:
        async with session.get(f"{pod.base_url}/metrics",
                               timeout=aiohttp.ClientTimeout(total=timeout_s)) as response:
            if response.status != 200:
                return "", f"http_{response.status}"
            return await response.text(), ""
    except Exception as exc:
        return "", type(exc).__name__


async def snapshot(session, pods: list[Pod], unreachable: set[str],
                   timeout_s: float = FETCH_TIMEOUT_S) -> Snapshot:
    """Read every pod not in unreachable in parallel, adding each pod whose read fails to it."""
    live = [pod for pod in pods if pod.name not in unreachable]
    reads = await asyncio.gather(*(fetch_metrics(session, pod, timeout_s) for pod in live))
    failed = {pod.name: error for pod, (_, error) in zip(live, reads) if error}
    for name, error in sorted(failed.items()):
        print(f"  pod {name}: /metrics read failed ({error}); not read again this run")
    unreachable.update(failed)
    return {pod.name: read_counters(text) for pod, (text, error) in zip(live, reads) if not error}


def counters_settled(before: Snapshot, after: Snapshot, client_ok: int) -> bool:
    """True once the pods account for every successful request, or waiting cannot help."""
    deltas, problems = level_deltas(before, after)
    return bool(problems) or sum(d["requests"] for d in deltas.values()) >= client_ok


async def settled_snapshot(session, pods: list[Pod], before: Snapshot, client_ok: int,
                           unreachable: set[str]) -> Snapshot:
    """Re-read until the counters catch up with the client, a read fails, or SETTLE_LIMIT_S ends."""
    deadline = time.monotonic() + SETTLE_LIMIT_S
    while True:
        after = await snapshot(session, pods, unreachable,
                               max(deadline - time.monotonic(), 0.01))
        if unreachable or counters_settled(before, after, client_ok) \
                or time.monotonic() + SETTLE_INTERVAL_S >= deadline:
            return after
        await asyncio.sleep(SETTLE_INTERVAL_S)


def pod_delta(name: str, start: tuple[dict | None, str],
              end: tuple[dict | None, str]) -> tuple[dict | None, list[str]]:
    """One pod's counter change over a level, or None with the reason it cannot be trusted."""
    missing = sorted({f"{reason}@{name}" for counters, reason in (start, end) if counters is None})
    if missing:
        return None, missing
    delta = {key: end[0][key] - start[0][key] for key in COUNTER_KEYS}
    if min(delta.values()) < 0:
        return None, [f"counter_reset:{name}"]
    return delta, []


def level_deltas(before: Snapshot, after: Snapshot) -> tuple[dict[str, dict], list[str]]:
    """Per-pod counter changes for every pod in both snapshots, and why any pod was left out."""
    deltas: dict[str, dict] = {}
    problems: list[str] = []
    for name in sorted(before.keys() & after.keys()):
        delta, found = pod_delta(name, before[name], after[name])
        problems += found
        if delta is not None:
            deltas[name] = delta
    return deltas, problems


# ---------------------------------------------------------------------------- #
#                                    CHECKS                                    #
# ---------------------------------------------------------------------------- #
def complete(deltas: dict[str, dict], pods: list[Pod]) -> bool:
    """True when every pod has a trusted delta, which every whole-node comparison needs."""
    return all(pod.name in deltas for pod in pods)


def check_reachable(unreachable: set[str]) -> Findings:
    """Every pod marked unreachable invalidates the level, named in one whitespace-free reason."""
    if not unreachable:
        return [], []
    return [f"pod_unreachable:{','.join(sorted(unreachable))}"], []


def check_client_agreement(deltas: dict[str, dict], pods: list[Pod], client_ok: int,
                           client_tokens: int) -> Findings:
    """The pods' summed counters must match what the client saw, or something else hit them."""
    if not complete(deltas, pods):
        return [], []
    served = sum(d["requests"] for d in deltas.values())
    tokens = sum(d["output_tokens"] for d in deltas.values())
    return [reason for reason, failed in (
        (f"counters_short:{served}/{client_ok}", served < client_ok),
        (f"counters_over:{served}/{client_ok}", served > client_ok),
        (f"tokens_mismatch:{tokens}/{client_tokens}",
         abs(tokens - client_tokens) > TOKEN_TOLERANCE * client_tokens),
    ) if failed], []


def check_idle_pods(deltas: dict[str, dict], pods: list[Pod], expected_active: int,
                    routing: str) -> Findings:
    """A pod that should be active but served nothing: imbalance via the Service, a fault when pinned."""
    if not complete(deltas, pods):
        return [], []
    idle = expected_active - sum(1 for d in deltas.values() if d["requests"] > 0)
    if idle <= 0:
        return [], []
    reason = f"idle_pods:{idle}"
    return ([reason], []) if routing == "pods" else ([], [reason])


def spread(values: list[int], expected_active: int) -> float | None:
    """Busiest over least busy among the expected_active busiest pods; inf when one served nothing."""
    busiest = sorted(values, reverse=True)[:expected_active]
    if not busiest or len(busiest) < expected_active:
        return None
    return busiest[0] / busiest[-1] if busiest[-1] else math.inf


def spread_figures(deltas: dict[str, dict], expected_active: int) -> dict:
    """The level's active pod count and its request and output-token spreads."""
    return {
        "active": sum(1 for d in deltas.values() if d["requests"] > 0),
        "request_spread": spread([d["requests"] for d in deltas.values()], expected_active),
        "token_spread": spread([d["output_tokens"] for d in deltas.values()], expected_active),
    }


def check_spread(figures: dict) -> Findings:
    """An output-token spread above POD_SPREAD_LIMIT is the imbalance this module exists to report."""
    token_spread = figures["token_spread"]
    if token_spread is None or token_spread <= config.POD_SPREAD_LIMIT:
        return [], []
    return [], [f"token_spread>{config.POD_SPREAD_LIMIT}"]


# ---------------------------------------------------------------------------- #
#                                   VERDICT                                    #
# ---------------------------------------------------------------------------- #
def level_verdict(problems: list[str], notes: list[str], pod_count: int, client_ok: int,
                  expected_active: int) -> tuple[str, str]:
    """Reduce a level's findings to (verdict, reason); reasons hold no whitespace."""
    if problems:
        return "INVALID", ";".join(problems)
    if pod_count == 1:
        return "single-pod", "-"
    if client_ok < config.POD_MIN_REQUESTS * expected_active:
        return "few-requests", f"requests_per_pod<{config.POD_MIN_REQUESTS}"
    if notes:
        return "IMBALANCED", ";".join(notes)
    return "ok", "-"


def balance_row(level: dict, routing: str, pods: list[Pod], before: Snapshot, after: Snapshot,
                unreachable: set[str], read_s: float) -> dict:
    """Build one level's balance row from its summary row, both snapshots and their read time."""
    client_ok = level.get("successful", 0)
    deltas, delta_problems = level_deltas(before, after)
    expected_active = min(level["concurrency"], len(pods))
    figures = spread_figures(deltas, expected_active)
    results = [
        check_reachable(unreachable),
        (delta_problems, []),
        check_client_agreement(deltas, pods, client_ok, level.get("output_tokens", 0)),
        check_idle_pods(deltas, pods, expected_active, routing),
        check_spread(figures),
    ]
    problems = [p for found, _ in results for p in found]
    notes = [n for _, seen in results for n in seen]
    verdict, reason = level_verdict(problems, notes, len(pods), client_ok, expected_active)
    return {
        "concurrency": level["concurrency"],
        "routing": routing,
        "pods": len(pods),
        "expected_active": expected_active,
        **figures,
        "read_s": read_s,
        "window_s": level.get("total_time", 0.0),
        "verdict": verdict,
        "reason": reason,
        "per_pod": [{"pod": pod.name, **deltas[pod.name]} for pod in pods if pod.name in deltas],
    }


# ---------------------------------------------------------------------------- #
#                                  REPORTING                                   #
# ---------------------------------------------------------------------------- #
def pod_level_lines(row: dict) -> list[str]:
    """One machine-parsable POD_LEVEL line per pod with a trusted delta."""
    window = row["window_s"]
    return [f"POD_LEVEL concurrency={row['concurrency']} pod={pod['pod']} "
            f"requests={pod['requests']} output_tokens={pod['output_tokens']} "
            f"tokens_per_sec={pod['output_tokens'] / window if window > 0 else 0.0:.1f} "
            f"aborted={pod['aborted']}"
            for pod in row["per_pod"]]


def spread_text(row: dict, key: str) -> str:
    """A spread figure as printed, or "-" when the verdict carries none."""
    value = row[key]
    if value is None or row["verdict"] in ("INVALID", "single-pod"):
        return "-"
    return f"{value:.3f}"


def pod_balance_line(row: dict) -> str:
    """The machine-parsable POD_BALANCE line for one level."""
    return (f"POD_BALANCE concurrency={row['concurrency']} routing={row['routing']} "
            f"pods={row['pods']} expected_active={row['expected_active']} "
            f"active={row['active']} request_spread={spread_text(row, 'request_spread')} "
            f"token_spread={spread_text(row, 'token_spread')} read_s={row['read_s']:.2f} "
            f"verdict={row['verdict']} reason={row['reason']}")


def print_balance_warning(rows: list[dict]) -> None:
    """Name the levels whose pods split the work unevenly, or whose accounting failed."""
    flagged = [r for r in rows if r["verdict"] in ("IMBALANCED", "INVALID")]
    if not flagged:
        return
    print()
    print("=" * 72)
    print("PER-POD BALANCE — levels whose pods did not share the work evenly, or could not be read.")
    print()
    for row in flagged:
        print(f"  concurrency={row['concurrency']:<6} verdict={row['verdict']:<11} "
              f"reason={row['reason']}")
    print()
    print(f"  IMBALANCED: the busiest pod produced more than {config.POD_SPREAD_LIMIT}x the output")
    print("    tokens of the least busy one, or a pod that should have been active served")
    print("    nothing. The busiest pod sets the level's end time.")
    print("  INVALID: the per-pod counters cannot be trusted for this level, so it reports no")
    print("    spread. The reason names the pod or the counter that failed.")
    print("=" * 72)
