"""Build compact public evidence from the paired run and the diagnostic pilot."""

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from paired import MODELS, SETTINGS, SIZES, contrasts, digest, require, table
from paired_audit import check_tables, read
from val_timing import validate


def paired(rows, left, right):
    return [row for row in rows if row["reference"] == left and row["variant"] == right]


def examples(run, output, traces):
    selected, reversals, strata = [], [], []
    for first, second in contrasts():
        if first.family != "A":
            continue
        left, right = first.name, second.name
        events = paired(traces, left, right)
        by_annotation = defaultdict(list)
        for event in events:
            by_annotation[event["annotation"]].append(event)
        flips = [
            rows
            for rows in by_annotation.values()
            if len({row["transition"] for row in rows}) == 2
        ]
        if flips:
            reversals.extend(flips[0])
        images = read(run / "agreement" / f"{left}_{right}.csv")
        classes = defaultdict(list)
        for row in images:
            loss, gain = int(row["loss50"]), int(row["gain50"])
            if loss or gain or int(row["final_ordered"]):
                kind = (
                    "both"
                    if loss and gain
                    else "loss"
                    if loss
                    else "gain"
                    if gain
                    else "stable"
                )
                classes[kind].append(row)
        for kind in ("loss", "gain", "both", "stable"):
            group = classes[kind]
            strata.append(
                dict(
                    reference=left,
                    variant=right,
                    stratum=kind,
                    images=len(group),
                    reversing_annotations=len(flips),
                )
            )
            for row in group[:3]:
                selected.append(
                    dict(
                        reference=left,
                        variant=right,
                        stratum=kind,
                        **{
                            field: row[field]
                            for field in (
                                "image",
                                "loss50",
                                "gain50",
                                "final_ids",
                                "disagree",
                            )
                        },
                    )
                )
    table(output / "strata.csv", strata)
    table(output / "examples.csv", selected)
    if reversals:
        table(output / "reversals.csv", reversals)
    table(
        output / "primary_events.csv",
        [
            row
            for row in traces
            if row["reference"] == "A1-world-ort32-mask"
            and row["variant"].endswith("-zero_control")
            and row["cutoff"] == "0.15"
            and row["iou"] == "0.5"
        ],
    )
    stages = Counter(
        tuple(
            row[key]
            for key in ("reference", "variant", "cutoff", "iou", "transition", "stage")
        )
        for row in traces
    )
    table(
        output / "stages.csv",
        (
            dict(
                reference=left,
                variant=right,
                cutoff=cutoff,
                iou=iou,
                transition=direction,
                stage=stage,
                count=count,
            )
            for (left, right, cutoff, iou, direction, stage), count in sorted(
                stages.items()
            )
        ),
    )


def controls(pilot, output):
    rows = read(pilot / "controls.csv")
    require(
        Counter(row["control"] for row in rows)
        == dict(slot=256, neighbors=256, **{"no-op": 448}),
        "Control coverage",
    )
    require(
        all(row["raw_changed"] == row["candidates_changed"] == "0" for row in rows),
        "Control drift",
    )
    probes = read(pilot / "probe.csv")
    require(
        len(probes) == 384 and all(row["identical"] == "1" for row in probes),
        "Probe drift",
    )
    table(output / "probe.csv", probes)
    placements = []
    for path in sorted(pilot.glob("*-placement.json")):
        nodes = Counter(json.loads(path.read_text()).values())
        placements.append(
            dict(
                group=path.name.removesuffix("-placement.json"),
                cuda=nodes["CUDAExecutionProvider"],
                cpu=nodes["CPUExecutionProvider"],
            )
        )
    require(len(placements) == 9, "Missing profiles")
    table(output / "placement.csv", placements)


def quality(run, pilot, output):
    check_tables(run)
    controls(pilot, output)
    shutil.copyfile(run / "identity.json", output / "identity.json")
    counts = read(run / "counts.csv")
    for row in read(run / "agreement.csv"):
        left, right = row["reference"], row["variant"]
        require(int(row["images"]) == 5000, left)
        cells = [
            item
            for item in paired(counts, left, right)
            if item["category"] == "0" and item["cutoff"] == "0.15"
        ]
        require(len(cells) == 2, right)
        for cell in cells:
            suffix = str(round(float(cell["iou"]) * 100))
            require(
                row["loss" + suffix] == cell["L"]
                and row["gain" + suffix] == cell["G"]
                and sum(
                    int(row["gt" + suffix + "_" + flags])
                    for flags in ("00", "01", "10", "11")
                )
                == int(cell["loss_images"])
                + int(cell["gain_images"])
                - int(cell["both_images"]),
                (left, right, suffix),
            )
    audit = [row for path in sorted(run.glob("audit-*.csv")) for row in read(path)]
    require(
        len(audit) == 50 and {row["setting"] for row in audit} == set(SETTINGS),
        "Audit coverage",
    )
    require(
        sum(int(row["calls"]) for row in audit) == 222500
        and sum(int(row["images"]) for row in audit) == 250000,
        "Run size",
    )
    ap = read(run / "scores/ap.csv")
    require(len(ap) == 224, "AP coverage")
    for row in audit:
        name = row["setting"]
        current = next(
            item
            for item in ap
            if item["setting"] == name
            and item["cutoff"] == "0.15"
            and item["scope"] == "main"
        )
        require(
            abs(float(row["ap"]) - float(current["ap"])) < 1e-6
            and int(row["kept_valid"])
            == int(current["boxes"]) - int(current["clipped_empty"]),
            name,
        )
        for file, expected in json.loads(
            (run / "scores" / (name + ".done")).read_text()
        ).items():
            require(digest(run / "scores" / file) == expected, file)
    table(output / "audit.csv", audit)
    table(output / "ap.csv", ap)
    hits = {row["setting"]: row for row in read(run / "floor_hits.csv")}
    floor = read(run / "floor.csv")
    for row in floor:
        extra = hits[row["setting"]]
        require(
            all(row[key] == extra[key] for key in ("new50", "new75")), row["setting"]
        )
        row.update(extra)
        if any(int(value) for key, value in extra.items() if key.startswith("new")):
            row["flag"] = 1
    table(output / "floor.csv", floor)
    examples(run, output, read(run / "traces.csv"))
    for name in (
        "counts",
        "agreement",
        "ap_delta",
        "hybrids",
        "exchanges",
        "exchange_examples",
        "gaps",
        "traces",
        "suppressors",
    ):
        shutil.copyfile(run / (name + ".csv"), output / (name + ".csv"))


def telemetry(path):
    records = []
    processes = set()
    blocks = re.split(r"(?m)^(?=\d{19}$)", path.read_text())
    for index, block in enumerate(blocks):
        if not block:
            continue
        lines = block.splitlines()
        if len(lines) < 4 and index == len(blocks) - 1:
            break
        require(len(lines) in (4, 5), lines[0])
        fields = [field.strip() for field in lines[3].split(",")]
        require(len(fields) == 13 and fields[8:10] == ["Not Active"] * 2, fields)
        if len(lines) == 5:
            processes.add(int(lines[4].split(",")[0]))
            records.append(
                [float(lines[1].split()[0])]
                + [float(fields[index]) for index in (2, 3, 4, 5, 6, 7, 10, 11, 12)]
            )
    require(len(processes) == 1 and records, path)
    for name, values in zip(
        (
            "load1",
            "limit_w",
            "graphics_mhz",
            "memory_mhz",
            "pcie_gen",
            "lanes",
            "temperature_c",
            "power_w",
            "memory_mib",
            "utilization_pct",
        ),
        zip(*records),
    ):
        yield dict(
            model=path.stem,
            metric=name,
            samples=len(values),
            minimum=min(values),
            median=np.median(values),
            maximum=max(values),
        )


def budgets(run, output):
    calls = read(run / "timing.csv")
    memory = read(run / "memory.csv")
    require(
        len(memory) == 18
        and sum(int(row["calls"]) for row in calls if row["stage"] == "nms_end")
        == 52500,
        "Timing coverage",
    )
    counts = [
        row
        for row in read(output / "counts.csv")
        if row["iou"] == "0.5" and row["category"] == "0" and row["cutoff"] == "0.15"
    ]
    agreement = read(output / "agreement.csv")
    changes = read(output / "ap_delta.csv")
    ids = [int(row["image"]) for row in read(output / "images.csv")]
    table(
        output / "calls.csv",
        (
            dict(model=model, **row)
            for model in MODELS
            for row in validate(run, model, ids)
        ),
    )
    for name in ("timing", "timing_delta", "memory", "trends"):
        shutil.copyfile(run / (name + ".csv"), output / (name + ".csv"))
    for model in MODELS:
        candidates = []
        for size in SIZES:
            left, right = (f"B80-{model}-trt16-{batch}" for batch in (1, size))
            sample = [
                row
                for row in memory
                if row["model"] == model and int(row["batch"]) == size
            ]
            require(len(sample) == 3, "Incomplete memory repeats")
            for row in sample:
                path = run / "memory" / f"{model}-{size}-{row['repeat']}.json"
                raw = json.loads(path.read_text())
                samples = np.asarray(raw["samples"], dtype=np.int64)
                active = samples[samples[:, 0] <= raw["stamps"]["end"]]
                spacing = np.diff(samples[:, 0]) / 1e6
                require(
                    len(set(samples[:, 3]) - {0}) == 1
                    and samples[0, 3] == 0
                    and spacing.min() > 0
                    and np.median(spacing) == float(row["median_ms"])
                    and spacing.max() == float(row["max_ms"])
                    and active[:, 1].max() / 2**20 == float(row["peak"])
                    and active[:, 2].max() / 2**20 == float(row["process_peak"])
                    and float(row["peak"]) - float(row["idle"])
                    == float(row["adjusted"]),
                    path,
                )
            speed = next(
                row
                for row in calls
                if row["model"] == model
                and int(row["batch"]) == size
                and row["stage"] == "nms_end"
            )
            loss = float(paired(counts, left, right)[0]["loss"]) if size > 1 else 0
            rate = float(paired(agreement, left, right)[0]["rate"]) if size > 1 else 0
            delta = float(paired(changes, left, right)[0]["delta"]) if size > 1 else 0
            candidates.append(
                dict(
                    model=model,
                    batch=size,
                    ips=float(speed["ips"]),
                    p95_ms=float(speed["p95"]),
                    peak_mib=max(float(row["peak"]) for row in sample),
                    ap_loss=max(0, -delta),
                    loss=loss,
                    disagreement=rate,
                )
            )
        axes = np.array(
            [
                [
                    -row["ips"],
                    row["p95_ms"],
                    row["peak_mib"],
                    row["ap_loss"],
                    row["loss"],
                    row["disagreement"],
                ]
                for row in candidates
            ]
        )
        for row, point in zip(candidates, axes):
            dominated = np.any(
                np.all(axes <= point, axis=1) & np.any(axes < point, axis=1)
            )
            yield dict(**row, pareto=int(not dominated))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--telemetry", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    quality(args.run, args.pilot, args.output)
    if not args.quality_only:
        table(args.output / "budgets.csv", budgets(args.run, args.output))
        if args.telemetry:
            table(
                args.output / "telemetry.csv",
                (
                    row
                    for model in MODELS
                    for row in telemetry(args.telemetry / (model + ".telemetry"))
                ),
            )
