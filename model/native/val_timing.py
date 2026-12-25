"""Verify the complete paired timing schedule before computing block intervals."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from paired import MODELS, SIZES, assignment, require, table


def validate(run, model, ids):
    folder = run / ("time-" + model)
    require(
        {path.name for path in folder.glob("*.json")}
        == {f"{index}.json" for index in range(125)},
        folder,
    )
    for block in range(125):
        calls = iter(json.loads((folder / f"{block}.json").read_text()))
        for repeat in range(3):
            shift = (block + repeat) % 3
            order = SIZES[::-1] if block % 2 else SIZES
            for position, size in enumerate(order[shift:] + order[:shift]):
                for first in range(block * 40, block * 40 + 40, size):
                    row = next(calls)
                    require(
                        (
                            row["block"],
                            row["round"],
                            row["position"],
                            row["batch"],
                            row["ids"],
                        )
                        == (block, repeat, position, size, ids[first : first + size])
                        and 0 < row["ordered"] <= row["nms_end"],
                        row,
                    )
                    yield row
        require(next(calls, None) is None, "Extra timing calls")


def summarize(values, size):
    return dict(
        ips=size / values.mean() * 1000,
        p50=np.percentile(values, 50),
        p95=np.percentile(values, 95),
    )


def bootstrap(values, width, draws):
    generator = np.random.Generator(np.random.PCG64(11603))
    output = {size: [] for size in SIZES}
    for start in range(0, draws, 64):
        count = min(draws - start, 64)
        indices = generator.integers(125 // width, size=(count, 125 // width))
        for size, series in values.items():
            sampled = series.reshape(125 // width, -1)[indices].reshape(count, -1)
            output[size].append(
                np.column_stack(
                    (size / sampled.mean(1) * 1000, np.percentile(sampled, 95, axis=1))
                )
            )
    return {size: np.concatenate(rows) for size, rows in output.items()}


def timing(run, draws=10000):
    ids = [item["id"] for item in assignment(run)]
    estimates, comparisons, trends = [], [], []
    for model in MODELS:
        calls = list(validate(run, model, ids))
        require(len(calls) == 26250, model)
        for stage in ("ordered", "nms_end"):
            values = {}
            for size in SIZES:
                selected = [row for row in calls if row["batch"] == size]
                series = (
                    np.array([row[stage] for row in selected]).reshape(125, 3, -1) / 1e6
                )
                values[size] = series
                estimates.append(
                    dict(
                        model=model,
                        stage=stage,
                        batch=size,
                        calls=series.size,
                        **summarize(series, size),
                    )
                )
                for field in ("round", "position", "block"):
                    keys = np.array([row[field] for row in selected])
                    for key in np.unique(keys):
                        sample = series.ravel()[keys == key]
                        trends.append(
                            dict(
                                model=model,
                                stage=stage,
                                batch=size,
                                field=field,
                                index=key,
                                total_ms=sample.sum(),
                                **summarize(sample, size),
                            )
                        )
            if stage != "nms_end":
                continue
            for width in (1, 5):
                sampled = bootstrap(values, width, draws)
                for left, right in combinations(SIZES, 2):
                    before, after = values[left], values[right]
                    ratio = sampled[right][:, 0] / sampled[left][:, 0]
                    tail = sampled[right][:, 1] - sampled[left][:, 1]
                    comparisons.append(
                        dict(
                            model=model,
                            reference=left,
                            variant=right,
                            width=width,
                            wins=np.sum(after.sum((1, 2)) < before.sum((1, 2))),
                            ratio=before.sum() / after.sum(),
                            low=np.percentile(ratio, 2.5),
                            high=np.percentile(ratio, 97.5),
                            delta_p95=np.percentile(after, 95)
                            - np.percentile(before, 95),
                            delta_low=np.percentile(tail, 2.5),
                            delta_high=np.percentile(tail, 97.5),
                        )
                    )
    table(run / "timing.csv", estimates)
    table(run / "timing_delta.csv", comparisons)
    table(run / "trends.csv", trends)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    timing(parser.parse_args().run)
