"""Evaluate just person, holding the class and annotations fixed across sets."""

import argparse
import csv
import contextlib
from pathlib import Path
import sys

import numpy as np

from quality import evaluate, ground_truth
from vocabulary import IDS

if __name__ == "__main__":
    if IDS != (0,):
        raise ValueError("Run with PROMPTS=1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("../80/images"))
    parser.add_argument("--labels", type=Path, default=Path("../80/labels"))
    args = parser.parse_args()
    with open("person.csv", "w") as dest:
        w = csv.writer(dest, lineterminator="\n")
        w.writerow(
            [
                "model",
                "set",
                "images",
                "changed_ids",
                "crossings",
                "max_score_change",
                "max_box_change",
                "boxes",
                "AP",
                "AP50",
                "AP75",
            ]
        )
        for model in ("world", "yoloe"):
            with open(f"{model}-sensitivity.csv") as f:
                data = list(csv.DictReader(f))
            samples = sorted(set(r["sample"] for r in data))
            if len(samples) != 128:
                raise ValueError("Expected 128 images")
            with contextlib.redirect_stdout(sys.stderr):
                gt = ground_truth(args, samples)
                with np.load(model + "-person.npz") as z:
                    for key in ("1", "5", "20", "40", "80", "alternate", "reverse"):
                        rows = {i: z[key + "_" + i] for i in samples}
                        ref = "5" if key in ("alternate", "reverse") else "1"
                        changed = sum(
                            set(rows[i][:, 0]) != set(z[ref + "_" + i][:, 0])
                            for i in samples
                        )
                        stats = [r for r in data if r["set"] == key]
                        if len(stats) != len(samples):
                            raise ValueError("Incomplete group")
                        scores = evaluate(gt, rows)
                        w.writerow(
                            [
                                model,
                                key,
                                len(rows),
                                changed,
                                sum(int(x["crossings"]) for x in stats),
                                max(float(x["max_person_score_delta"]) for x in stats),
                                max(float(x["max_box_delta"]) for x in stats),
                                sum(map(len, rows.values())),
                                *(round(100 * x, 4) for x in scores),
                            ]
                        )
