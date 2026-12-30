"""Validate and compare the three discovery phases at identical request keys."""
import argparse
import json
from pathlib import Path

import numpy as np
from endpoint_path import TAGS, analyze

LIMIT_NS = 200000


def read(folder, mode, gpu_trace):
    receipt = json.loads((folder / "complete.json").read_text())
    if receipt["mode"] != mode or receipt["gpu_trace"] is not gpu_trace:
        raise ValueError("Phase identity")
    if analyze(folder) is False:
        raise ValueError("Unstable A/A")
    rows = [json.loads(line) for line in (folder / "calls.jsonl").read_text().splitlines()]
    end = 0
    for row in rows:
        if type(row["start_ns"]) is not int or row["start_ns"] < end:
            raise ValueError("Phase chronology")
        end = row["start_ns"] + row["ns"]
    return receipt, rows


def index(rows):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in ("tag", "repeat", "block", "image", "cycle", "arm", "slot"))
        if key in result:
            raise ValueError("Duplicate request")
        result[key] = row
    return result


def differences(reference, instrumented):
    shift = float(np.percentile(instrumented, 95) - np.percentile(reference, 95))
    delta = instrumented - reference
    return dict(p95_shift_ms=shift / 1e6,
                paired_ms=dict(zip(("p05", "p50", "p95"),
                                   (np.percentile(delta, [5, 50, 95]) / 1e6).tolist())),
                paired_mean_ms=float(delta.mean() / 1e6), shift_ns=shift)


def compare(aa, host, gpu):
    baseline, traced, profiled = map(index, (aa, host, gpu))
    output = {}
    for tag in TAGS:
        repeats = []
        for repeat in range(2):
            keys = sorted(k for k in traced if k[:2] == (tag, repeat))
            if len(keys) != 86:
                raise ValueError("Trace coverage")
            by_arm = {}
            left, right = [], []
            for key in keys:
                h, g = traced[key], profiled[key]
                references = [baseline[key[:4] + (cycle, arm, key[-1])]
                              for cycle in range(3) for arm in "AB"]
                if any((r["candidates"], r["final_bytes"]) != (h["candidates"], h["final_bytes"])
                       for r in [g, *references]):
                    raise ValueError("Phase output identity")
                if key[-1] < 0:
                    continue
                left.append(h["ns"])
                right.append(g["ns"])
                for i, r in enumerate(references):
                    by_arm.setdefault((i // 2, "AB"[i % 2]), []).append(r["ns"])
            h, g = np.array(left), np.array(right)
            comparisons = []
            cycle_shifts = []
            for cycle in range(3):
                arms = [np.array(by_arm[cycle, arm]) for arm in "AB"]
                cycle_shifts.append(differences(np.concatenate(arms), np.tile(h, 2))["shift_ns"])
                for arm, a in zip("AB", arms, strict=True):
                    comparisons.append(dict(cycle=cycle, arm=arm, **differences(a, h)))
            repeats.append(dict(host_vs_aa=comparisons, cycle_p95_shift_ms=[x/1e6 for x in cycle_shifts],
                                host_shift_ns=float(np.median(cycle_shifts)),
                                gpu_vs_host=differences(h, g)))
        output[tag] = repeats
    return output


def exceeds(report):
    for repeats in report.values():
        for shifts in ([r["host_shift_ns"] for r in repeats],
                       [r["gpu_vs_host"]["shift_ns"] for r in repeats]):
            if all(abs(x) > LIMIT_NS for x in shifts):
                return True
    return False


def evaluate(folders):
    phases = [read(folder, mode, trace) for folder, mode, trace in
              zip(folders, ("aa", "trace", "trace"), (False, False, True), strict=True)]
    first = phases[0][0]
    for receipt, _ in phases[1:]:
        if any(receipt[k] != first[k] for k in ("device", "seal", "placement")):
            raise ValueError("Phase environment drift")
    for (_, left), (_, right) in zip(phases, phases[1:]):
        if left[-1]["start_ns"] + left[-1]["ns"] > right[0]["start_ns"]:
            raise ValueError("Phase order")
    report = compare(*(rows for _, rows in phases))
    return dict(models=report, perturbation_stop=exceeds(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs=3, type=Path)
    result = evaluate(parser.parse_args().folders)
    print(json.dumps(result, indent=2))
    raise SystemExit(2 if result["perturbation_stop"] else 0)
