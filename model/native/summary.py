"""Check complete T4 comparison CSVs and summarize wall times."""
import csv
from collections import defaultdict
from math import ceil, isfinite
from statistics import median
import argparse


def summarize(path, rounds, per_variant_counts=False):
    samples = defaultdict(dict)
    counts = defaultdict(dict)
    images = set()
    checks = defaultdict(list)
    with open(path) as file:
        for row in csv.DictReader(file):
            name, image = row["variant"], row["sample"]
            i = int(row["round"])
            t, n = float(row["us"]), int(row["candidates"])
            if not isfinite(t) or t <= 0 or not 0 <= i < rounds:
                raise ValueError(row)
            images.add(image)
            group = name if per_variant_counts else "shared"
            if (image, i) in samples[name] or counts[group].setdefault(image, n) != n:
                raise ValueError(row)
            samples[name][image, i] = t
            if "same_ids" in row:
                checks[name].append(row)
    if len(images) != 128 or any(len(x) != rounds*128 for x in samples.values()):
        raise ValueError("Incomplete comparison")
    for group, values in counts.items():
        print(path, group, "median candidates", median(values.values()))
    for key, measurements in samples.items():
        values = sorted(measurements.values())
        print(key, len(values), "median us", round(median(values), 3),
              "p95 us", values[ceil(.95*len(values))-1])

        if checks[key]:
            rows = checks[key]
            same = [row for row in rows if row["same_ids"] == "1"]
            print("  matching ordered IDs", len(same), "exact", sum(int(row["exact"]) for row in rows))
            if same:
                for field in ("max_score_delta", "max_coord_delta"):
                    print(" ", field, max(float(row[field]) for row in same))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("rounds", type=int)
    parser.add_argument("--per-variant-counts", action="store_true",
                        help="allow different precision modes to keep different candidates")
    args = parser.parse_args()
    summarize(args.path, args.rounds, args.per_variant_counts)
