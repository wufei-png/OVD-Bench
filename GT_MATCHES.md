# Which annotated objects changed?

This is a CPU reanalysis of the [T4 batch](BATCH_INFERENCE.md) and [padding](PADDING.md) archives from `01fb22e`. It uses COCO128 for study design. The [val2017 study](PAIRED.md) measures the same intervention on 5,000 images.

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

## Two thresholds, one person

Reapply the score cutoff **before** NMS to the same World FP32 `mask` → `zero_control` candidates at K=1, W=80. Hold GT IoU at 0.50. The denominator for losses per reference TP changes with the score cutoff. At 0.15 the loss was 1/254 of eligible people and 1/159 of those found by `mask`. Raising the cutoff to 0.151 removed the reference match itself.

| Minimum score | Mask TP | Zero control TP | Lost | Gained | FP before → after |
|---:|---:|---:|---:|---:|---:|
| 0.150 | 159 | 158 | 1 | 0 | 67 → 65 |
| 0.151 | 158 | 158 | 0 | 0 | 66 → 65 |
| 0.160 | 158 | 156 | 2 | 0 | 62 → 62 |
| 0.200 | 149 | 147 | 2 | 0 | 51 → 50 |
| 0.250 | 139 | 135 | 4 | 0 | 44 → 43 |
| 0.300 | 131 | 132 | 0 | 1 | 35 → 34 |

- **Image 389, annotation 569.** Location 29175 scored 0.150500 with IoU 0.687974 under `mask`. It was absent before NMS under `zero_control`. Its new score is unavailable.
- **Image 149, annotation 203.** At location 29993 the score fell from 0.286616 to 0.230920 while IoU rose from 0.748812 to 0.763549. At score 0.15 the person matched on both sides at IoU 0.50 and gained a match at 0.75. At score 0.25 the same person lost the 0.50 match and neither side matched at 0.75. Another person in the image (201) also lost a 0.50 match at 0.25. The four losses at that setting occurred on three images.

At **K=5** the same FP32 intervention changed [final IDs on 8/128 images](results/padding/agreement.csv) at score 0.15. None of the 2,142 locations retained on both sides before NMS changed winning class. `repeat_control` reproduced the `mask` candidate arrays on all 128 images. The archive stores only winners, so it cannot show how the runner-up scores moved.

At GT IoU 0.50 and score 0.15, TP went from 175 to 174 among 317 eligible annotations. Image 389 again lost one person, this time annotation **570** at location 29010. At score 0.30 both runs had 147 TP and 41 FP, yet image 110 lost annotation 111 and gained annotation 106.

## Replay from local candidates

Use the [scoring environment](REPRODUCE.md#padding-and-batch-study-environment), COCO128 images and labels under `.work/80`, and the local `.npz` outputs of [the collector](model/native/precision_study.py). Set `ARCHIVES` to the candidate directory if it differs from `.work/open`. The public [AP](results/batch/ap.csv) and [agreement](results/padding/agreement.csv) summaries omit the boxes needed for this calculation. A fresh run may differ. The files used here had these SHA-256 digests.

```text
10b68fba33e7c9691d7dd62f588963e2192764f6e5fc76f01c0648c35a701fad  batch-yoloe-ort16.npz
decb912694d2ae208451d2acad16da9fb411ec660b042076ee87ba0a60c69f0b  padding-world-ort32-1.npz
e0f1a9899155c7db34bf320aee385d47478d4a736dbefa24077ebe259c9fdba3  padding-world-ort32-5.npz
```

Run from the repository root. The archive supports score cutoffs ≥ 0.15. Apply stable class-aware NMS at 0.45 in input coordinates and restore boxes to the original image before [COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py). Use all areas and at most 100 detections per image and category. Generate annotation IDs once from all 80 classes in sorted image order, then restrict evaluation to the first K categories. Detection IDs assigned by the evaluator are local to each run.

In pycocotools 2.0.7, `COCO.loadRes([])` raises `IndexError`. The existing [quality](model/native/quality.py) and [COCO evaluation](model/native/vocab_eval.py) paths call `loadRes` directly. For a complete shard with zero detections, this replay indexes an empty result using the same images and categories. The check keeps all 254 people as misses, with zero TP, FP and AP. A stratum with no eligible GT has undefined AP. Require a result for every image before combining shards and computing AP once. A missing archive key must fail the replay.

```sh
PROMPTS=80 PYTHONPATH=model:model/native python3 - <<'PY'
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
import os
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools.mask import iou
from postprocess import nms
from quality import boxes_for_image, ground_truth

root = Path(".work/80")
archives = Path(os.environ.get("ARCHIVES", ".work/open"))
names = sorted(path.stem for path in (root / "images").glob("*.jpg"))
truth = ground_truth(Namespace(images=root / "images", labels=root / "labels"), names)
assert len(names) == 128 and len(truth.imgs) == 126 and len(truth.anns) == 929

def collect(data, case, minimum):
    predictions = []
    for name in names:
        raw = data[f"{case}-{name}"]
        rows = nms(raw[raw[:, 2] >= np.float32(minimum)])
        if int(name) in truth.imgs:
            predictions.extend(boxes_for_image(rows, truth.imgs[int(name)]))
    return predictions

def score(predictions, active):
    if predictions:
        detections = truth.loadRes(predictions)
    else:
        detections = COCO()
        detections.dataset = dict(truth.dataset, annotations=[])
        detections.createIndex()
    metric = COCOeval(truth, detections, "bbox")
    metric.params.catIds = list(range(1, active + 1))
    metric.evaluate()
    metric.accumulate()
    metric.summarize()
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
    return round(metric.stats[0] * 100, 5), results

with redirect_stdout(None):
    empty_ap, empty = score([], 1)
assert empty_ap == 0
for matches, false_positives in empty.values():
    assert len(matches) == 254 and not any(matches.values()) and false_positives == 0

for filename, active, reference, variant in [
    ("batch-yoloe-ort16.npz", 80, "1", "4"),
    ("padding-world-ort32-1.npz", 1, "mask", "zero_control"),
    ("padding-world-ort32-5.npz", 5, "mask", "zero_control"),
]:
    minimums = (0.15,) if active == 80 else (0.15, 0.151, 0.16, 0.20, 0.25, 0.30)
    with np.load(archives / filename) as data:
        if active == 5:
            shared = flips = identical = 0
            for name in names:
                left, right = data[f"mask-{name}"], data[f"zero_control-{name}"]
                common, first, second = np.intersect1d(left[:, 0], right[:, 0], return_indices=True)
                shared += len(common)
                flips += np.count_nonzero(left[first, 1] != right[second, 1])
                identical += np.array_equal(left, data[f"repeat_control-{name}"])
            print("K=5 shared locations, class changes, identical repeats", shared, flips, identical)
        for minimum in minimums:
            with redirect_stdout(None):
                old_ap, baseline = score(collect(data, reference, minimum), active)
                new_ap, test = score(collect(data, variant, minimum), active)
            print(filename, "minimum", minimum, "AP", old_ap, new_ap)
            for cutoff, (before, old_fp) in baseline.items():
                after, new_fp = test[cutoff]
                assert before.keys() == after.keys()
                pairs = [(before[key], after[key]) for key in before]
                counts = [pairs.count(pair) for pair in [(True, True), (True, False), (False, True), (False, False)]]
                changed = [(truth.anns[key]["image_id"], key, after[key]) for key in before if before[key] != after[key]]
                print(cutoff, "TP", sum(before.values()), sum(after.values()), "both/lost/gained/neither",
                      counts, "FP", old_fp, new_fp, "image/GT/gained", sorted(changed))

def inspect_examples(data, cases, examples):
    for gt_id, location in examples:
        annotation = truth.anns[gt_id]
        image_id = annotation["image_id"]
        pair = []
        for case in cases:
            rows = data[f"{case}-{image_id:012d}"]
            selected = nms(rows)
            boxes = boxes_for_image(selected[selected[:, 0] == location], truth.imgs[image_id])
            if not boxes:
                print(image_id, case, "present before NMS", bool(np.any(rows[:, 0] == location)))
                continue
            assert boxes[0]["category_id"] == annotation["category_id"]
            pair.append(boxes[0]["bbox"])
            print(image_id, gt_id, case, location, boxes[0]["score"], iou(pair[-1:], [annotation["bbox"]], [0]).item())
        if len(pair) == 2:
            print(image_id, "prediction IoU", iou(pair[:1], pair[1:], [0]).item())

for filename, cases, examples in [
    ("batch-yoloe-ort16.npz", ("1", "4"), [(881, 32987), (350, 29992), (723, 32780)]),
    ("padding-world-ort32-1.npz", ("mask", "zero_control"), [(569, 29175), (203, 29993)]),
    ("padding-world-ort32-5.npz", ("mask", "zero_control"), [(570, 29010)]),
]:
    with np.load(archives / filename) as data:
        inspect_examples(data, cases, examples)
PY
```
