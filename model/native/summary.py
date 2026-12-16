"""Check complete T4 comparison CSVs and summarize wall times."""
import csv
from collections import defaultdict
from math import ceil, isfinite
from statistics import median
import sys


def summarize(path, rounds):
    samples = defaultdict(dict)
    counts = {}
    checks = defaultdict(list)
    with open(path) as file:
        for row in csv.DictReader(file):
            name, image = row["variant"], row["sample"]
            i = int(row["round"])
            t, n = float(row["us"]), int(row["candidates"])
            if not isfinite(t) or t <= 0 or not 0 <= i < rounds:
                raise ValueError(row)
            if (image, i) in samples[name] or counts.setdefault(image, n) != n:
                raise ValueError(row)
            samples[name][image, i] = t
            if "same_ids" in row:
                checks[name].append(row)
    if len(counts) != 128 or any(len(x) != rounds*128 for x in samples.values()):
        raise ValueError("Incomplete comparison")
    print(path, "median candidates", median(counts.values()))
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
    summarize(sys.argv[1], int(sys.argv[2]))
