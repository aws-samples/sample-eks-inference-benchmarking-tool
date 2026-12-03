"""Regression checks for per-pod accounting, runnable without a GPU or a cluster. A Kubernetes
Service picks a pod once per TCP connection, so a closed-loop level's keep-alive connections can
split unevenly across vLLM replicas while the node total hides it. pod_balance.py reads each pod's
counters around a level and reports the spread. These checks cover the parts that must not drift:
endpoint validation, because the list travels through an unquoted bash expansion in the Job; the
counter sums, which must ignore aborted requests and the _created series; the verdict thresholds;
skipping a pod after its first failed read; and the line formats, which must never match a suite
row regex. Static checks only, with no network."""
import asyncio
import sys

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


def static_checks() -> None:
    """Endpoint, counter, verdict, unreachable-pod and line-format checks. No network."""
    print("static checks:")
    endpoint_checks()
    counter_checks()
    verdict_checks()
    unreachable_checks()
    format_checks()


def main() -> int:
    """Run all checks; exit nonzero if any FAILED."""
    static_checks()
    print(f"\n{_passed} passed, {_failed} failed")
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
