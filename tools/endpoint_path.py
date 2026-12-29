"""Endpoint discovery schedule and offline time analysis. All raw times are ns."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PUBLIC = Path(__file__).resolve().parents[1] / "results/endpoints"
TAGS = ("yoloe", "yoloe26")
TIMES_SHA = "853960a235a7a1677c5829437fb370337693fb3af0ad14f870ab32ab07d502fb"


def history():
    path = PUBLIC / "times.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TIMES_SHA:
        raise ValueError("endpoint01 timing manifest changed")
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64)


def historical_check():
    data = history()
    for tag, start in zip(TAGS, (2, 4), strict=True):
        times = data[:, start:start + 2] / 1e6
        windows = times[:4960].reshape(62, 80, 2)
        gap = np.abs(np.diff(np.percentile(windows, 95, axis=1))).ravel()
        print(tag, "pooled P50/P95", np.percentile(times, [50, 95]),
              "absolute gap >0.20", (gap > .20).sum(), "/62",
              "gap median/P95", np.percentile(gap, [50, 95]), "first", gap[0])


def paired_groups(blocks, cycle=0):
    for repeat in range(2):
        for index, block in enumerate(blocks):
            order = "BA" if (index + repeat + cycle) % 2 else "AB"
            for arm in order:
                yield repeat, block, arm


def schedule(mode):
    if mode == "aa":
        for cycle in range(3):
            for tag in (TAGS[::-1] if cycle % 2 else TAGS):
                for repeat, block, arm in paired_groups(range(2), cycle):
                    yield tag, cycle, repeat, block, arm
    elif mode == "trace":
        for repeat in range(2):
            for tag in (TAGS[::-1] if repeat else TAGS):
                for block in range(2):
                    yield tag, 0, repeat, block, "A"
    else:
        raise ValueError(mode)


def calls(mode, ids):
    for tag, cycle, repeat, block, arm in schedule(mode):
        for slot in range(-3, 40):
            image = int(ids[40 * block + (slot + 3 if slot < 0 else slot)])
            yield dict(tag=tag, cycle=cycle, repeat=repeat, block=block,
                       arm=arm, slot=slot, image=image)


def headroom(requests):
    """Each request supplies (endpoint_ns, exclusive [start,end,name] slices)."""
    totals, costs = [], {}
    for index, (total, spans) in enumerate(requests):
        if type(total) is not int or total <= 0:
            raise ValueError("Endpoint duration")
        totals.append(total)
        previous = 0
        for start, end, name in sorted(spans):
            if (type(start) is not int or type(end) is not int
                    or not previous <= start < end <= total or not name):
                raise ValueError("Overlapping or invalid critical-path slices")
            if name not in costs:
                costs[name] = np.zeros(len(requests), dtype=np.int64)
            costs[name][index] += end - start
            previous = end
    base = np.percentile(totals, 95)
    return {name: float(base - np.percentile(totals - cost, 95)) / 1e6
            for name, cost in costs.items()}


def paired_interval(ns):
    """Arm x round x block x request. Preserve pairing and round dependence."""
    if ns.shape != (2, 2, 123, 40) or ns.dtype.kind != "i" or np.any(ns <= 0):
        raise ValueError("Incomplete confirmation")
    rng = np.random.default_rng(12901)

    def saving(values):
        ref, change = np.percentile(values, 95, axis=(1, 2, 3))
        return (ref - change) / 1e6

    draws = [saving(ns[:, :, rng.integers(123, size=123)]) for _ in range(10000)]
    return saving(ns), np.percentile(draws, [2.5, 97.5])


def stability(values):
    # Linear P95. Compare in ns before converting to reporting units.
    pooled = np.percentile(values, 95, axis=(1, 3))
    gap = pooled[:, 0] - pooled[:, 1]
    drift = np.diff(np.percentile(values, 95, axis=(2, 3)), axis=1).ravel()
    unstable = any(np.count_nonzero(abs(x) > 200000) >= 2 for x in (gap, drift))
    return dict(round_p95_ms=np.percentile(values / 1e6, 95, axis=3).tolist(),
                cycle_gap_ms=(gap / 1e6).tolist(), round_shift_ms=(drift / 1e6).tolist(),
                stable=not unstable)


def analyze(folder, slices=None):
    receipt = json.loads((folder / "complete.json").read_text())
    mode = receipt["mode"]
    log = (folder / "calls.jsonl").read_bytes()
    if hashlib.sha256(log).hexdigest() != receipt["sha256"]:
        raise ValueError("Log digest")
    ids = history()[:, 0]
    if slices is not None:
        if mode != "trace":
            raise ValueError("Attribution requires traces")
        evidence = json.loads(slices.read_text())
        if evidence["sha256"] != receipt["sha256"]:
            raise ValueError("Wrong trace")
        audited = iter(evidence["requests"])
    data = {tag: np.empty((3, 2, 2, 80), np.int64) for tag in TAGS}
    traces = {(tag, repeat): [] for tag in TAGS for repeat in range(2)}
    for key, line in zip(calls(mode, ids), log.splitlines(), strict=True):
        row = json.loads(line)
        if (any(row[k] != v for k, v in key.items())
                or type(row["ns"]) is not int or not 0 < row["ns"] <= row["caller_ns"]):
            raise ValueError(key)
        if mode == "trace":
            names = ["ort", "sync"]
            names += ["numpy", "ranked_rows"] if key["tag"] == "yoloe26" else ["select", "nms"]
            spans = row["spans"]
            if ([span[2] for span in spans] != names
                    or [s[0] for s in spans] != [0] + [s[1] for s in spans[:-1]]
                    or spans[-1][1] != row["ns"]):
                raise ValueError("Host timeline")
            headroom([(row["ns"], spans)])
        elif row["spans"]:
            raise ValueError("Instrumented A/A")
        if row["slot"] < 0:
            continue
        tag, repeat = row["tag"], row["repeat"]
        if mode == "aa":
            index = row["block"] * 40 + row["slot"]
            data[tag][row["cycle"], repeat, "AB".index(row["arm"]), index] = row["ns"]
        else:
            if slices is not None:
                record = next(audited, None)
                if not record or record["key"] != key:
                    raise ValueError("Attribution coverage")
                spans = record["spans"]
            traces[tag, repeat].append((row["ns"], spans))
    if mode == "trace":
        if slices is not None and list(audited):
            raise ValueError("Extra attribution")
        label = "exclusive" if slices is not None else "host envelope only"
        for key, requests in traces.items():
            print(key, label, "ms", headroom(requests))
        return
    report = {tag: stability(values) for tag, values in data.items()}
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return all(entry["stable"] for entry in report.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--slices", type=Path)
    args = parser.parse_args()
    if args.folder:
        if analyze(args.folder, args.slices) is False:
            raise SystemExit(2)
    else:
        historical_check()
