"""Check every D256 IoU for extra GT matches when lowering the score floor."""

import argparse
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from paired import SETTINGS, assignment, replay, require, table
from val_agreement import series
from val_score import evaluate, metrics, restored, suppress


def compare(run, setting, images, truth):
    categories = sorted(truth.cats)[: setting.active]
    predictions = {0.001: [], 0.0001: []}
    for index, (number, dense, labels, _, _) in enumerate(series(run, setting, images)):
        if index == 256:
            break
        for cutoff, rows in predictions.items():
            selected, _ = suppress(replay(dense, labels, cutoff))
            rows.extend(restored(selected, images[index], categories))
    expected = json.loads((run / "scores" / (setting.name + ".json")).read_text())
    matches = []
    for cutoff, rows in predictions.items():
        metric = evaluate(
            truth, [item["id"] for item in images[:256]], categories, rows
        )
        results = metrics(metric)
        saved = next(
            row
            for row in expected
            if row["scope"] == "floor" and row["cutoff"] == cutoff
        )
        require(
            all(abs(saved[key] - value) < 1e-6 for key, value in results.items()),
            setting.name,
        )
        hits = [set() for _ in range(10)]
        for record in metric.evalImgs:
            if record is None:
                continue
            ids = np.array(record["gtIds"])
            for group, detected in zip(hits, record["gtMatches"], strict=True):
                group.update(ids[(detected > 0) & (record["gtIgnore"] == 0)])
        matches.append(hits)
    require(
        all(old <= new for old, new in zip(*matches)), "Lower floor removed a match"
    )
    return dict(
        setting=setting.name,
        **{
            f"new{50 + 5 * index}": len(new - old)
            for index, (old, new) in enumerate(zip(*matches))
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    images = assignment(run)
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
    rows = []
    for setting in SETTINGS.values():
        with redirect_stdout(None):
            rows.append(compare(run, setting, images, truth))
        print(setting.name, flush=True)
    table(run / "floor_hits.csv", rows)
