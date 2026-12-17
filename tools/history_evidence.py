"""Extract operator placement and candidate ID changes without exporting tensors."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from postprocess import nms


def placement(path):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["step", "operator", "provider", "input_shapes", "output_shapes"])
    events = [
        o["args"]
        for o in json.loads(path.read_text())
        if o.get("args", {}).get("provider")
    ]
    if not events:
        raise ValueError("No runtime provider assignments")
    for step, a in enumerate(events):
        writer.writerow(
            [
                step,
                a["op_name"],
                a["provider"],
                json.dumps(a["input_type_shape"]),
                json.dumps(a["output_type_shape"]),
            ]
        )


def differences(path):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "image backend missing_ids extra_ids missing_after_nms extra_after_nms missing_near_cutoff extra_near_cutoff".split()
    )

    def changes(x, y):
        a = {tuple(r[:2]): r[2] for r in x}
        b = {tuple(r[:2]): r[2] for r in y}
        lost = a.keys() - b.keys()
        added = b.keys() - a.keys()
        return (len(lost), len(added)), (
            sum(a[i] < np.float32(0.16) for i in lost),
            sum(b[i] < np.float32(0.16) for i in added),
        )

    with np.load(path) as data:
        for name in sorted(k for k in data if k.startswith("ort32_")):
            sample = name.split("_", 1)[1]
            ref = data[name]
            for mode in ("ort16", "trt16"):
                rows = data[mode + "_" + sample]
                before, near = changes(ref, rows)
                after, _ = changes(nms(ref), nms(rows))
                writer.writerow([sample, mode, *before, *after, *near])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["placement", "differences"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    (placement if args.kind == "placement" else differences)(args.path)
