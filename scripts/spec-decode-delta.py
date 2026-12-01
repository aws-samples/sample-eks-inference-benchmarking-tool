#!/usr/bin/env python3
"""Report speculative-decoding counter deltas from two Prometheus snapshot directories."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

METRIC = re.compile(
    r"^(vllm:spec_decode_[^{\s]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)$"
)


def read_snapshot(path: pathlib.Path) -> dict[str, float]:
    """Sum speculative-decoding samples with the same name in one snapshot."""
    totals: dict[str, float] = {}
    for line in path.read_text().splitlines():
        match = METRIC.match(line.strip())
        if match:
            name, raw = match.groups()
            totals[name] = totals.get(name, 0.0) + float(raw)
    if not totals:
        raise ValueError(f"no vllm:spec_decode_* samples in {path}")
    return totals


def read_snapshots(directory: pathlib.Path) -> dict[str, dict[str, float]]:
    """Read every pod snapshot in a directory, keyed by filename."""
    if not directory.is_dir():
        raise ValueError(f"not a snapshot directory: {directory}")
    files = sorted(directory.glob("*.prom"))
    if not files:
        raise ValueError(f"no .prom snapshots in {directory}")
    return {path.name: read_snapshot(path) for path in files}


def counter_deltas(
    before: dict[str, dict[str, float]], after: dict[str, dict[str, float]]
) -> dict[str, float]:
    """Subtract each matching pod's counters and reject missing pairs or resets."""
    missing_files = sorted(set(before) - set(after))
    extra_files = sorted(set(after) - set(before))
    if missing_files or extra_files:
        raise ValueError(
            f"snapshot files do not match: missing after={missing_files}, extra after={extra_files}"
        )
    totals: dict[str, float] = {}
    for filename, before_metrics in before.items():
        after_metrics = after[filename]
        missing = sorted(set(before_metrics) - set(after_metrics))
        if missing:
            raise ValueError(f"{filename} after snapshot is missing counters: {missing}")
        for name, value in before_metrics.items():
            delta = after_metrics[name] - value
            if delta < 0:
                raise ValueError(f"{filename} counter reset between snapshots: {name}={delta}")
            totals[name] = totals.get(name, 0.0) + delta
    return totals


def named_delta(deltas: dict[str, float], fragment: str) -> float:
    """Return one unambiguous counter delta selected by a metric-name fragment."""
    matches = {name: value for name, value in deltas.items() if fragment in name}
    if len(matches) != 1:
        raise ValueError(f"expected one {fragment!r} counter, found {sorted(matches)}")
    return next(iter(matches.values()))


def report(deltas: dict[str, float]) -> dict:
    """Build the machine-readable delta and draft-acceptance report."""
    accepted = named_delta(deltas, "num_accepted_tokens")
    drafted = named_delta(deltas, "num_draft_tokens")
    if drafted <= 0:
        raise ValueError(f"draft-token delta must be positive, got {drafted}")
    if accepted > drafted:
        raise ValueError(
            f"accepted-token delta cannot exceed draft-token delta: {accepted} > {drafted}"
        )
    return {
        "accepted_tokens_delta": accepted,
        "draft_tokens_delta": drafted,
        "draft_acceptance": accepted / drafted,
        "counter_deltas": dict(sorted(deltas.items())),
    }


def main() -> int:
    """Parse snapshot directories and print their speculative-decoding delta as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=pathlib.Path)
    parser.add_argument("after", type=pathlib.Path)
    args = parser.parse_args()
    try:
        result = report(counter_deltas(read_snapshots(args.before), read_snapshots(args.after)))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
