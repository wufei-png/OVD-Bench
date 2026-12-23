"""Score saved candidates and reproduce pairwise build comparisons from CSVs."""

import argparse
from contextlib import redirect_stdout
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from postprocess import nms
from rebuilds import build_order, configuration, schedule, settings
from study_report import KEYS, difference, read, summarize_pairs, write


def pairs(model, count, plans):
    order = ("opt5", "opt80", "static", "mask")
    ordered = sorted(plans, key=lambda plan: (order.index(plan.split("-")[1]), plan))
    for reference, variant in combinations(ordered, 2):
        yield model, "trt16", count, reference, variant


def named_tactics(root):
    rows = []
    for _, count, plans in settings():
        for plan in plans:
            dump = json.loads((root / f"{plan}-{count}.json").read_text())
            for layer in dump["Layers"]:
                if layer.get("TacticName"):
                    rows.append(
                        dict(
                            plan=plan,
                            k=count,
                            layer=layer["Name"],
                            layer_type=layer["LayerType"],
                            tactic=layer["TacticName"],
                            value=layer.get("TacticValue", ""),
                        )
                    )
    return rows


def score(root):
    from quality import evaluate, ground_truth
    from vocabulary import IDS

    data = Path("../80")
    names = sorted(path.stem for path in (data / "images").glob("*.jpg"))
    if len(names) != 128 or IDS != tuple(range(80)):
        raise ValueError("Expected COCO128 and PROMPTS=80")
    with redirect_stdout(sys.stderr):
        truth = ground_truth(
            argparse.Namespace(images=data / "images", labels=data / "labels"), names
        )
    differences, scores = [], []
    for model, count, plans in settings():
        with np.load(root / f"{model}-{count}.npz") as archive:
            arrays = dict(archive)
        for key in pairs(model, count, plans):
            reference, variant = key[-2:]
            for name in names:
                differences.append(
                    dict(
                        zip(KEYS, key, strict=True),
                        image=name,
                        **difference(
                            arrays[f"{reference}-{name}"], arrays[f"{variant}-{name}"]
                        ),
                    )
                )
        if count == 80:
            for plan in plans:
                boxes = {name: nms(arrays[f"{plan}-{name}"]) for name in names}
                with redirect_stdout(sys.stderr):
                    values = evaluate(truth, boxes)
                scores.append(
                    dict(
                        plan=plan,
                        k=count,
                        **dict(
                            zip(
                                ("ap", "ap50", "ap75"),
                                np.round(values * 100, 5),
                                strict=True,
                            )
                        ),
                    )
                )
    write(root / "images.csv", differences)
    write(root / "ap.csv", scores)


def validate_builds(builds):
    hashes = {}
    for index, (plan, row) in enumerate(zip(build_order(), builds, strict=True), 1):
        expected = dict(order=index, **configuration(plan))
        if any(row[key] != str(value) for key, value in expected.items()):
            raise ValueError(f"Unexpected build, expected {expected}")
        for field, key in (("graph", "graph"), ("text", "model"), ("plan", "plan")):
            digest = row[field + "_sha256"]
            if (
                len(bytes.fromhex(digest)) != 32
                or hashes.setdefault((field, row[key]), digest) != digest
            ):
                raise ValueError(f"Inconsistent {field} for {plan}")


def summarize(images, calls, tactics):
    comparisons = (key for setting in settings() for key in pairs(*setting))
    agreement = summarize_pairs(comparisons, images)
    names = sorted({row["image"] for row in images})
    counts = {}
    for row in images:
        for field, extra in (("reference", "lost"), ("variant", "added")):
            key = row[field], row["k"], row["image"]
            value = int(row["shared"]) + int(row[extra])
            if counts.setdefault(key, value) != value:
                raise ValueError(f"Inconsistent candidate count for {key}")
    calls = iter(calls)
    latency, samples = [], {}
    for model, count, plans in settings():
        times = {plan: [] for plan in plans}
        for repeat, name, position, plan in schedule(names, plans):
            row = next(calls, None)
            expected = dict(
                plan=plan,
                k=count,
                repeat=repeat,
                image=name,
                position=position,
                candidates=counts[plan, str(count), name],
            )
            if not row or any(
                row[key] != str(value) for key, value in expected.items()
            ):
                raise ValueError(f"Unexpected call, expected {expected}")
            elapsed = float(row["ordered_us"])
            if not 0 < elapsed < np.inf:
                raise ValueError(row)
            times[plan].append(elapsed)
        for plan in sorted(plans):
            values = np.array(times[plan]) / 1000
            samples[plan, str(count)] = values
            median, tail = np.percentile(values, [50, 95])
            latency.append(
                dict(
                    model=model,
                    plan=plan,
                    k=count,
                    calls=len(values),
                    p50_ms=round(median, 4),
                    p95_ms=round(tail, 4),
                )
            )
    if next(calls, None) is not None:
        raise ValueError("Extra calls")
    layers = {key: {} for key in samples}
    for row in tactics:
        key = row["plan"], row["k"]
        if key not in layers or row["layer"] in layers[key] or not row["tactic"]:
            raise ValueError(row)
        layers[key][row["layer"]] = row["tactic"], row["value"]
    for row in agreement:
        keys = [(row[field], row["k"]) for field in ("reference", "variant")]
        left, right = (samples[key] for key in keys)
        before, after = (layers[key] for key in keys)
        common = before.keys() & after.keys()
        if not common:
            raise ValueError(f"No shared named tactics for {keys}")
        row.update(
            paired_median_ms=round(np.median(right - left), 4),
            variant_faster=int((right < left).sum()),
            shared_layers=len(common),
            changed_tactics=sum(before[name] != after[name] for name in common),
        )
    return agreement, latency


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--summarize", action="store_true", help="Use public CSVs only")
    args = parser.parse_args()
    root = args.root
    validate_builds(read(root / "builds.csv"))
    if not args.summarize:
        score(root)
        write(root / "tactics.csv", named_tactics(root))
    agreement, latency = summarize(
        read(root / "images.csv"), read(root / "calls.csv"), read(root / "tactics.csv")
    )
    write(root / "agreement.csv", agreement)
    write(root / "latency.csv", latency)
