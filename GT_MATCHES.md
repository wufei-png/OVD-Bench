# Which annotated objects changed?

This is a CPU reanalysis of the [T4 batch](BATCH_INFERENCE.md) and [padding](PADDING.md) archives from `01fb22e`. It uses COCO128 for study design. The [val2017 comparisons](ROADMAP.md) remain open.

## A small AP increase can hide a lost match

YOLOE-v8s with mixed ONNX, 80 shared prompts and B=1 → 4 went from **23.39156 to 23.40752 AP** on the 0–100 scale. The [per-image comparison](results/batch/images.csv) shows nine images with changed final IDs out of 128. Only 126 images have label files. On these, COCOeval matched 448 of 929 annotations at IoU 0.50 before the change and 447 after it.

| Image | Object | Location | IoU with the same annotation, B=1 → 4 | What changed? |
|---|---|---:|---|---|
| 623 | Person | 32987 | 0.517338 → no candidate at this location | The B=1 score was 0.153076. The location was already absent before NMS at B=4. The best remaining person IoU was 0.343962. |
| 257 | Person | 29992 | 0.752359 → 0.747343 | All 30 final IDs stayed the same. The two boxes had mutual IoU 0.986711 and the same score. The annotation lost its 0.75 match but retained its 0.50 match. |
| 532 | Bus | 32780 | 0.749758 → 0.750273 | All 13 final IDs stayed the same. This annotation gained a 0.75 match, leaving the aggregate number matched at 0.75 unchanged. |

Image 623 localizes the difference to candidate selection or earlier. The archive omits scores below 0.15, so the exact B=4 score and the numerical cause are unknown. The other two cases illustrate sensitivity to an **evaluation threshold**. A boundary crossing alone says little about the practical severity of the displacement.

## A fixed-width intervention

For YOLOv8s-worldv2, keep one active `person` embedding and 79 zero rows in the **same** ORT FP32 graph. Change only whether those zeros may enter the four attention maxima (`mask` → `zero_control`). On the 126 labeled images, person AP rose from **39.15823 to 39.22049**. Image 389 lost a match at 0.50. Images 149 and 328 gained matches at 0.75. This intervention tests the [attention path](ATTENTION.md) independently of a change in text width or an engine rebuild.

| Pair | GT IoU | Matched both | Lost | Gained | Missed both | False positives before → after |
|---|---:|---:|---:|---:|---:|---:|
| YOLOE B=1 → 4 | 0.50 | 447 | 1 | 0 | 481 | 543 → 540 |
| YOLOE B=1 → 4 | 0.75 | 316 | 1 | 1 | 611 | 674 → 670 |
| World mask → zero_control | 0.50 | 158 | 1 | 0 | 95 | 67 → 65 |
| World mask → zero_control | 0.75 | 125 | 0 | 2 | 127 | 101 → 96 |

The first two rows cover 929 annotations and the last two cover 254 people. Count an annotation once per threshold, even if a different detection wins it. A lost match is a regression relative to that annotation and threshold. AP also depends on score ranking, precision and other IoU thresholds. These selected development results do not estimate the prevalence of regressions on new data.

## Replay from local candidates

Use the [scoring environment](REPRODUCE.md#padding-and-batch-study-environment), COCO128 images and labels under `.work/80`, and the local `.npz` outputs of [the collector](model/native/precision_study.py). Set `ARCHIVES` to the candidate directory if it differs from `.work/open`. The public [AP](results/batch/ap.csv) and [agreement](results/padding/agreement.csv) summaries omit the boxes needed for this calculation. A fresh run may differ. The files used here had these SHA-256 digests.

```text
10b68fba33e7c9691d7dd62f588963e2192764f6e5fc76f01c0648c35a701fad  batch-yoloe-ort16.npz
decb912694d2ae208451d2acad16da9fb411ec660b042076ee87ba0a60c69f0b  padding-world-ort32-1.npz
```

Run from the repository root. The archive holds one winning class per retained location. Apply stable class-aware NMS at 0.45 in input coordinates and restore boxes to the original image before [COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py). Use all areas and at most 100 detections per image and category. Join on the shared ground-truth IDs generated from the label files. Detection IDs assigned by the evaluator are local to each run.

```sh
PROMPTS=80 PYTHONPATH=model:model/native python3 - <<'PY'
from argparse import Namespace
from pathlib import Path
import os
import numpy as np
from pycocotools.cocoeval import COCOeval
from pycocotools.mask import iou
from postprocess import nms
from quality import boxes_for_image, ground_truth

root = Path(".work/80")
archives = Path(os.environ.get("ARCHIVES", ".work/open"))
names = sorted(path.stem for path in (root / "images").glob("*.jpg"))
truth = ground_truth(Namespace(images=root / "images", labels=root / "labels"), names)
assert len(names) == 128 and len(truth.imgs) == 126 and len(truth.anns) == 929

def score(data, case, active):
    predictions = []
    for name in names:
        rows = nms(data[f"{case}-{name}"])
        if int(name) in truth.imgs:
            predictions.extend(boxes_for_image(rows, truth.imgs[int(name)]))
    metric = COCOeval(truth, truth.loadRes(predictions), "bbox")
    metric.params.catIds = list(range(1, active + 1))
    metric.evaluate()
    metric.accumulate()
    metric.summarize()
    print(case, "AP", round(metric.stats[0] * 100, 5))
    results = {}
    for cutoff in (0.50, 0.75):
        index = np.flatnonzero(np.isclose(metric.params.iouThrs, cutoff)).item()
        matched, false_positives = {}, 0
        for record in metric.evalImgs:
            if not record or record["aRng"] != metric.params.areaRng[0] or record["maxDet"] != 100:
                continue
            for gt_id, detection, ignore in zip(record["gtIds"], record["gtMatches"][index], record["gtIgnore"]):
                if not ignore:
                    matched[gt_id] = bool(detection)
            false_positives += int(np.sum((record["dtMatches"][index] == 0) & ~record["dtIgnore"][index]))
        results[cutoff] = matched, false_positives
    return results

for filename, active, reference, variant in [
    ("batch-yoloe-ort16.npz", 80, "1", "4"),
    ("padding-world-ort32-1.npz", 1, "mask", "zero_control"),
]:
    with np.load(archives / filename) as data:
        baseline = score(data, reference, active)
        test = score(data, variant, active)
    for cutoff, (before, old_fp) in baseline.items():
        after, new_fp = test[cutoff]
        assert before.keys() == after.keys()
        pairs = [(before[key], after[key]) for key in before]
        counts = [pairs.count(pair) for pair in [(True, True), (True, False), (False, True), (False, False)]]
        changed = [truth.anns[key]["image_id"] for key in before if before[key] != after[key]]
        print(filename, cutoff, counts, old_fp, new_fp, sorted(changed))

with np.load(archives / "batch-yoloe-ort16.npz") as data:
    for gt_id, location in [(881, 32987), (350, 29992), (723, 32780)]:
        annotation = truth.anns[gt_id]
        image_id = annotation["image_id"]
        pair = []
        for size in (1, 4):
            rows = data[f"{size}-{image_id:012d}"]
            selected = nms(rows)
            boxes = boxes_for_image(selected[selected[:, 0] == location], truth.imgs[image_id])
            if not boxes:
                print(image_id, size, "present before NMS", bool(np.any(rows[:, 0] == location)))
                continue
            assert boxes[0]["category_id"] == annotation["category_id"]
            pair.append(boxes[0]["bbox"])
            print(image_id, size, boxes[0]["score"], iou(pair[-1:], [annotation["bbox"]], [0]).item())
        if len(pair) == 2:
            print(image_id, "prediction IoU", iou(pair[:1], pair[1:], [0]).item())
PY
```
