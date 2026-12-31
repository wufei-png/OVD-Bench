"""Rebuild path03 occupancy from private counters without publishing host records."""

import hashlib
import json
import sys
from pathlib import Path

from endpoint_cpu import interference
from endpoint_trace import read_trace
from endpoint_path import calls as schedule_calls, history


def review(folder):
    receipt = json.loads(Path("results/path03/receipt.json").read_text())
    for name, sha in receipt["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    calls = list(
        map(json.loads, (folder / "aa01/calls.jsonl").read_text().splitlines())
    )
    schedule = schedule_calls("aa", history()[:80, 0])
    if len(calls) != 731 or any(
        any(row[k] != v for k, v in next(schedule).items()) for row in calls
    ):
        raise ValueError("partial A/A schedule")
    print(
        "calls, warm-ups, smoke activities",
        len(calls),
        sum(c["slot"] < 0 for c in calls),
        len(read_trace(folder / "smoke")),
    )
    samples = list(map(json.loads, (folder / "monitor.jsonl").read_text().splitlines()))
    groups = receipt["groups"]
    deltas = []
    for prior, current in zip(samples, samples[1:]):
        metric = interference(prior, current, groups, 100)
        if metric != current.get("interference"):
            raise ValueError("counter replay")
        if metric is None:
            continue
        usage = [
            b - a
            for a, b in zip(
                prior["own_cpu"]["usage"], current["own_cpu"]["usage"], strict=True
            )
        ]
        if min(usage) < 0:
            raise ValueError("accounting reset")
        deltas.append(usage)
    for window in (deltas, deltas[-3:]):
        totals = list(map(sum, zip(*window, strict=True)))
        print(len(window), "intervals, total ns", sum(totals))
        for group in groups:
            ns = sum(totals[c] for c in group)
            print(group, ns, 100 * ns / sum(totals))
    for row in samples[-3:]:
        print(row["interference"])


if __name__ == "__main__":
    review(Path(sys.argv[1]))
