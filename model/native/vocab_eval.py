"""COCO val2017 or a frequency-stratified LVIS subset on the same JPEGs."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from prompts import Vocabulary
from vocabulary import COCO


def dataset(name):
    path = "instances_val2017.json" if name == "coco" else "lvis_v1_val.json"
    info = json.loads(Path(path).read_text())
    cats = sorted(info["categories"], key=lambda c: c["id"])
    files = {int(p.stem): p for p in Path("val2017").glob("*.jpg")}
    if len(files) != 5000:
        raise ValueError("Expected COCO val2017")
    images = {x["id"]: x for x in info["images"] if x["id"] in files}
    if name == "lvis":
        selected = []
        for freq, n in [("r", 26), ("c", 27), ("f", 27)]:
            pool = [c for c in cats if c["frequency"] == freq]
            selected += sorted(
                pool, key=lambda c: hashlib.sha256(str(c["id"]).encode()).digest()
            )[:n]
        cats = sorted(selected, key=lambda c: c["id"])
    labels = [c["name"].replace("_", " ") for c in cats]
    ids = [c["id"] for c in cats]
    if name == "coco" and labels != list(COCO):
        raise ValueError("COCO label order mismatch")
    if len(set(labels)) != 80:
        raise ValueError(labels)
    return path, ids, labels, images, [files[i] for i in sorted(images)]


def prepare():
    _, ids, labels, images, _ = dataset("lvis")
    Path("lvis-prompts.json").write_text(json.dumps(dict(zip(ids, labels)), indent=2))
    for m in ("world", "yoloe"):
        np.save(m + "-lvis.npy", Vocabulary(m).features(labels))
    print("LVIS overlap", len(images))


def infer(name, model, suffix):
    from compare import gpu
    from open_runtime import Runtime
    from path_b import Filter
    from pipeline import run
    from quality import boxes_for_image
    from verify import preprocess

    path, ids, labels, images, files = dataset(name)
    image = gpu(preprocess(files[0]))
    detector = Runtime(model + suffix, image)
    detector.bind(np.load(model + ("-lvis" if name == "lvis" else "") + ".npy"))
    results = []
    try:
        with Filter() as w:
            output = run(files, image, detector, w, 4)
            for i, (p, rows) in enumerate(zip(files, output, strict=True)):
                for ann in boxes_for_image(rows, images[int(p.stem)]):
                    ann["category_id"] = ids[ann["category_id"] - 1]
                    results.append(ann)
                if i % 500 == 0:
                    print(name, model, i, flush=True)
    finally:
        detector.close()
    Path(f"{name}-{model}.json").write_text(json.dumps(results))


def score(name, model):
    path, ids, labels, images, files = dataset(name)
    pred = json.loads(Path(f"{name}-{model}.json").read_text())
    if name == "coco":
        from pycocotools.coco import COCO as Coco
        from pycocotools.cocoeval import COCOeval

        gt = Coco(path)
        e = COCOeval(gt, gt.loadRes(pred), "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
        result = dict(zip(["AP", "AP50", "AP75", "APs", "APm", "APl"], e.stats[:6]))
    else:
        # lvis 0.5.3 uses the old NumPy alias.
        if "float" not in np.__dict__:
            np.float = float
        from lvis import LVIS, LVISResults, LVISEval

        gt = LVIS(path)
        e = LVISEval(gt, LVISResults(gt, pred, max_dets=300), "bbox")
        e.params.img_ids = sorted(images)
        e.params.cat_ids = ids
        e.run()
        result = e.get_results()
    counts = {
        a["category_id"] for a in gt.dataset["annotations"] if a["image_id"] in images
    }
    with open(f"{name}-{model}.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["dataset", "model", "images", "represented", "predictions", *result]
        )
        w.writerow(
            [
                name,
                model,
                len(files),
                len(counts.intersection(ids)),
                len(pred),
                *[round(100 * float(x), 4) if x >= 0 else "" for x in result.values()],
            ]
        )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "score":
        score(*sys.argv[2:])
    elif sys.argv[1] == "infer":
        infer(*sys.argv[2:])
    else:
        sys.exit("Expected prepare, infer or score")
