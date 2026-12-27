"""Validate the timed schedule and estimate endpoint payload, not PCIe traffic."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from generation_run import TAGS, schedule
from paired import digest, require, table, write_json


def traffic(tag, candidates, final_bytes):
    require(
        tag in TAGS and final_bytes % 28 == 0 and 0 <= final_bytes <= 28 * candidates,
        "Invalid final rows",
    )
    if tag == "yoloe26":
        require(candidates <= 300 and final_bytes == 28 * candidates, "Ranked cutoff")
        return 300 * 6 * 4, 300 * 6 * 4
    require(candidates <= 33600, "Location count")
    return 84 * 33600 * 4, 4 + 28 * candidates


def summary(values):
    return dict(
        mean=float(np.mean(values)),
        p50=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


def association(counts, times):
    latency = times.mean(axis=0)
    require(np.array_equal(counts[0], counts[1]), "Candidate drift")
    count = counts[0]
    groups = []
    for low, high in (
        (0, 0),
        (1, 9),
        (10, 49),
        (50, 99),
        (100, 256),
        (257, 257),
        (258, 33600),
    ):
        mask = (count >= low) & (count <= high)
        if mask.any():
            groups.append(
                dict(
                    interval=[low, high],
                    images=int(mask.sum()),
                    ms=summary(latency[mask]),
                )
            )
    correlation = None
    if np.ptp(count) and np.ptp(latency):
        correlation = float(np.corrcoef(count.ravel(), latency.ravel())[0, 1])
    return dict(pearson=correlation, by_count=groups)


def paired(times):
    delta = times[1] - times[0]

    def stats(index):
        left, right = [
            np.percentile(endpoint[:, index], [50, 95]) for endpoint in times
        ]
        return np.array(
            [
                *left,
                *right,
                *(right - left),
                *np.percentile(delta[:, index], [50, 95]),
                delta[:, index].mean(),
            ]
        )

    rng = np.random.default_rng(117)
    population = np.arange(125)
    draws = [stats(rng.choice(population, 125)) for _ in range(2000)]
    intervals = np.percentile(draws, [2.5, 97.5], axis=0).T
    keys = (
        "v8_p50",
        "v8_p95",
        "26_p50",
        "26_p95",
        "diff_p50",
        "diff_p95",
        "delta_p50",
        "delta_p95",
        "delta_mean",
    )
    return {
        key: [float(value), *bounds.tolist()]
        for key, value, bounds in zip(keys, stats(population), intervals, strict=True)
    }


def analyze(folder, items):
    complete = json.loads((folder / "complete.json").read_text())
    require(
        complete["calls"] == 21500
        and complete["timing"] == digest(folder / "timing.jsonl"),
        "Timing seal",
    )
    with (folder / "geometry-0.15.csv").open() as stream:
        quality = {int(row["image"]): row for row in csv.DictReader(stream)}
    require(len(quality) == len(items) == 5000, "Missing image pairs")
    values = np.empty((2, 2, 125, 40, 5), np.int64)
    with (folder / "timing.jsonl").open() as stream:
        for repeat, block, tag in schedule():
            for slot in range(-3, 40):
                row = json.loads(next(stream))
                image = items[40 * block + (slot if slot >= 0 else slot + 3)]["id"]
                require(
                    (repeat, block, tag, slot, image)
                    == tuple(
                        row[key] for key in ("round", "block", "tag", "slot", "image")
                    )
                    and row["ns"] > 0,
                    "Timing order",
                )
                count, final = row["candidates"], row["host_bytes"]
                raw, payload = traffic(tag, count, final)
                reference = quality[image]
                require(
                    (count, final)
                    == (
                        int(
                            reference[
                                "v8_candidates" if tag == TAGS[0] else "ranked_final"
                            ]
                        ),
                        28
                        * int(
                            reference["v8_final" if tag == TAGS[0] else "ranked_final"]
                        ),
                    ),
                    "Quality vs timing",
                )
                if slot >= 0:
                    values[TAGS.index(tag), repeat, block, slot] = (
                        row["ns"],
                        count,
                        raw,
                        payload,
                        final,
                    )
        require(not stream.read(), "Extra calls")
    table(
        folder / "times.csv",
        (
            dict(
                image=item["id"],
                block=index // 40,
                v8_a=left[0],
                v8_b=left[1],
                ranked_a=right[0],
                ranked_b=right[1],
            )
            for index, (item, left, right) in enumerate(
                zip(
                    items,
                    *values[..., 0].reshape(2, 2, -1).transpose(0, 2, 1),
                    strict=True,
                )
            )
        ),
    )
    times = values[..., 0] / 1e6
    output = dict(ms=paired(times))
    for index, tag in enumerate(TAGS):
        data = values[index]
        require(np.array_equal(data[0, ..., 1:], data[1, ..., 1:]), "Size drift")
        output[tag] = dict(association=association(data[..., 1], times[index]))
        for column, field in enumerate(
            ("candidates", "raw_bytes", "payload_estimate", "final_bytes"), 1
        ):
            output[tag][field] = summary(data[0, ..., column])
    diff = values[1, 0, ..., 3] - values[0, 0, ..., 3]
    output["payload_26_vs_v8"] = dict(
        smaller=int((diff < 0).sum()),
        equal=int((diff == 0).sum()),
        larger=int((diff > 0).sum()),
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    items = json.loads(Path("manifest.json").read_text())["images"]
    write_json(folder / "latency.json", analyze(folder, items))
