"""Reduce the sealed CPU pilot to public per-treatment evidence."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def encode(values):
    return "|".join(map(str, values))


def events(ref, obs, i):
    if ref.keys() != obs.keys():
        raise ValueError("GT eligibility changed")
    changes = []
    for key in sorted(ref):
        before, after = ref[key][i], obs[key][i]
        if before != after:
            changes.append(f"{key}:{before}>{after}")
    return encode(changes)


def reduce_case(row, obs, name, t, plan):
    changes = obs["changes"]
    first = next(iter(changes["maximum"]), None)
    sites = obs["first_sites"]
    witness = [first, *sites[0]] if len(sites) == 1 else []
    guess = plan["t"]
    predicted = guess is not None and t > guess
    issues = []
    if bool(first) != predicted:
        issues.append("crossing")
    if name.endswith("_high") and plan["sites"] != [witness]:
        issues.append("location")
    if not first and (obs["output"] or any(changes.values())):
        issues.append("bypass")
    if first:
        if not sites or any(b <= first for b in changes["visual"] + changes["active"]):
            issues.append("upstream")
    ref = row["ref"]
    return dict(
        image=row["id"],
        case=name,
        t=t,
        estimate=guess,
        predicted_sites=encode("/".join(map(str, s)) for s in plan["sites"]),
        predicted_change=int(predicted),
        **{k: encode(v) for k, v in changes.items()},
        direct_wins=encode(b["wins"] for b in obs["blocks"]),
        excess=encode(b["excess"] for b in obs["blocks"]),
        first_count=len(sites),
        unique_site=encode(witness),
        output=encode(obs["output"]),
        gt50=events(ref["gt"], obs["gt"], 0),
        gt75=events(ref["gt"], obs["gt"], 1),
        fp50=obs["fp"][0] - ref["fp"][0],
        fp75=obs["fp"][1] - ref["fp"][1],
        issues=encode(issues),
    )


def summarize(records):
    fixed = [r for r in records if r["case"].endswith(("_p01", "_p10", "_end"))]
    for label, predict in (
        ("mask", lambda r: bool(r["predicted_change"])),
        ("constant .10", lambda r: r["t"] > 0.1),
        ("constant .05", lambda r: r["t"] > 0.05),
    ):
        counts = Counter((bool(r["maximum"]), predict(r)) for r in fixed)
        print(
            label,
            "TP FP TN FN",
            counts[True, True],
            counts[False, True],
            counts[False, False],
            counts[True, False],
        )
    high = [r for r in records if r["case"].endswith("_high")]
    print(
        "first blocks at upper side", Counter(r["maximum"].split("|")[0] for r in high)
    )
    print(
        "discrepancies",
        [(r["image"], r["case"], r["issues"]) for r in records if r["issues"]],
    )
    by_case = {}
    for row in records:
        counts = by_case.setdefault(row["case"], Counter())
        for key in ("maximum", "sigmoid", "feature"):
            counts[key] += bool(row[key])
        counts.update(filter(None, row["output"].split("|")))
        for field in ("gt50", "gt75"):
            for event in filter(None, row[field].split("|")):
                before, after = event.split(":")[1].split(">")
                kind = (
                    "loss" if after == "-1" else "gain" if before == "-1" else "switch"
                )
                counts[field + "_" + kind] += 1
    for name, counts in by_case.items():
        print(name, dict(counts))


def report(run, dest):
    seal = (run / "predictions.jsonl").read_bytes()
    if hashlib.sha256(seal).hexdigest() != (run / "seal").read_text().strip():
        raise ValueError("Prediction seal")
    predictions = list(map(json.loads, seal.splitlines()))
    if len(predictions) != 32 or len({r["id"] for r in predictions}) != 32:
        raise ValueError("Development sample")
    records = []
    with (run / "observations.jsonl").open() as source:
        for row in predictions:
            control = dict(t=None, sites=[])
            cases = dict(repeat=("", control), mean=("", control))
            for direction, plan in row["plans"].items():
                for tag, t in plan["tests"].items():
                    cases[direction + "_" + tag] = (t, plan)
            for name, (t, plan) in cases.items():
                obs = json.loads(next(source))
                if (obs["id"], obs["case"]) != (row["id"], name):
                    raise ValueError("Treatment order")
                records.append(reduce_case(row, obs, name, t, plan))
        if next(source, None) is not None:
            raise ValueError("Extra treatment")
    times = np.loadtxt(run / "seconds.csv", delimiter=",")
    if times.shape != (32 + len(records), 2):
        raise ValueError("Timing coverage")
    print("seconds, reference and total", times[:32].sum(0), times.sum(0))
    summarize(records)
    with dest.open("x", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    report(args.run, args.dest)
