"""Check complete three-way runs and summarize per-image paired differences."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from rows import COUNTS, DENSITIES, ORDERS, payload


def load(path, synthetic):
    groups = defaultdict(dict)
    with path.open() as file:
        for row in csv.DictReader(file):
            n = int(row["candidates"])
            k, r, pos = (int(row[f]) for f in ("k", "round", "position"))
            m, sample = row["mode"], row["sample"]
            if (
                k not in COUNTS
                or m not in ORDERS[0]
                or not 0 <= pos < 3
                or not 0 <= r < (18 if synthetic else 6)
                or not 0 <= n <= 33600
                or int(row["bytes"]) != payload(m, k, n)
                or (synthetic and int(sample) != n)
            ):
                raise ValueError(row)
            group = groups[k, sample, r]
            if m in group or any(
                (a["candidates"], a["boxes"]) != (row["candidates"], row["boxes"])
                for a in group.values()
            ):
                raise ValueError(row)
            for field in ["filter_us"] if synthetic else ["filter_us", "total_us"]:
                t = float(row[field])
                if not np.isfinite(t) or t <= 0:
                    raise ValueError(row)
            if not synthetic and (
                not 0 <= int(row["boxes"]) <= n
                or float(row["total_us"]) < float(row["filter_us"])
            ):
                raise ValueError(row)
            group[m] = row
    samples = sorted({s for _, s, _ in groups})
    size = len(DENSITIES) if synthetic else 128
    if len(samples) != size or (synthetic and set(map(int, samples)) != set(DENSITIES)):
        raise ValueError("Incomplete input set")
    for k in COUNTS:
        for sample in samples:
            orders = []
            for r in range(18 if synthetic else 6):
                group = groups[k, sample, r]
                if len(group) != 3 or {int(x["position"]) for x in group.values()} != {
                    0,
                    1,
                    2,
                }:
                    raise ValueError((k, sample, r))
                orders.append(
                    tuple(sorted(group, key=lambda m: int(group[m]["position"])))
                )
            if any(orders.count(order) != (3 if synthetic else 1) for order in ORDERS):
                raise ValueError("Unbalanced execution order")
    return groups


def summarize(path, synthetic):
    groups = load(path, synthetic)
    rng = np.random.default_rng(27773)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "k",
            "density",
            "stage",
            "pairs",
            "full_p50",
            "selected_p50",
            "mapped_p50",
            "full_p95",
            "selected_p95",
            "mapped_p95",
            "selected_wins_vs_mapped",
            "paired_p50_selected_minus_mapped",
            "median_image_delta",
            "lo95",
            "hi95",
            "median_image_full_minus_selected",
            "full_minus_selected_lo95",
            "full_minus_selected_hi95",
        ]
    )
    for k in COUNTS:
        for n in DENSITIES if synthetic else [None]:
            keys = sorted(
                key for key in groups if key[0] == k and (n is None or int(key[1]) == n)
            )
            for field in ["filter_us"] if synthetic else ["filter_us", "total_us"]:
                t = np.array(
                    [
                        [float(groups[key][m][field]) for key in keys]
                        for m in ("contiguous", "selected", "mapped")
                    ]
                )
                diff = t[1] - t[2]
                paired = [""] * 6
                if not synthetic:
                    # Each image contributes once, averaging its six orderings.
                    paired = []
                    indices = rng.integers(128, size=(10000, 128))
                    for delta in (diff, t[0] - t[1]):
                        means = delta.reshape(-1, 6).mean(axis=1)
                        draws = np.median(means[indices], axis=1)
                        interval = np.quantile(draws, [0.025, 0.975])
                        paired.extend(np.round([np.median(means), *interval], 3))
                writer.writerow(
                    [
                        k,
                        n,
                        field,
                        len(keys),
                        *np.round(np.median(t, axis=1), 3),
                        *np.round(
                            np.quantile(t, 0.95, axis=1, method="inverted_cdf"), 3
                        ),
                        int(np.sum(diff < 0)),
                        round(np.median(diff), 3),
                        *paired,
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    summarize(args.path, args.synthetic)
