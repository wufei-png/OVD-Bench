# Does padding preserve detections in mixed precision?

The [val2017 follow-up](PAIRED.md) separates fixed-graph controls from width changes and traces both lost and gained matches.

**Bind the true K when possible.** If World needs 80 slots, repeating an active embedding was much closer to exact K than adding zeros. It preserved every candidate record in this TensorRT build. In mixed ONNX precision, both models produced small changes that could alter the winner after NMS.

## Results on one T4

Each cell counts images out of 128 whose final `(location, class)` set differed from exact K on the same backend. At K=80 all entries were zero.

| Model | Backend | Fill | K=1 | K=5 | K=20 | K=40 |
|---|---|---|---:|---:|---:|---:|
| World | ORT FP32 | Zero | 26 | 8 | 4 | 1 |
| World | ORT FP32 | Repeat | 0 | 0 | 0 | 0 |
| World | ORT mixed | Zero | 25 | 11 | 9 | 9 |
| World | ORT mixed | Repeat | 1 | 4 | 3 | 0 |
| World | TensorRT FP16 enabled | Zero | 28 | 21 | 9 | 14 |
| World | TensorRT FP16 enabled | Repeat | 0 | 0 | 0 | 0 |
| YOLOE | ORT FP32 | Either | 0 | 0 | 0 | 0 |
| YOLOE | ORT mixed | Either | 1 | 1 | 1 | 1 |
| YOLOE | TensorRT FP16 enabled | Either | 0 | 0 | 0 | 0 |

- Both models reproduced the [earlier FP32](RUNTIME.md#a-fixed-shape-can-change-the-answer) per-image ID agreement flags before and after NMS across all 2,560 comparisons. World repeat still changed scores or coordinates on 372 image/K pairs.
- With mixed ONNX, World repeat changed final IDs on eight distinct images. The largest absolute change in a shared candidate score was 0.0332 at K=5. YOLOE's four differences were all on image 544. Every final box for repeat matched an exact-K box at IoU ≥ 0.50 in both models.
- For YOLOE, zero and repeat gave identical ordered candidate arrays at every K on all three backends. The mixed ONNX differences from exact K therefore persist with either fill.
- For World at K=1, zeros changed the final **number** of boxes on 6, 7 and 7 images for FP32, mixed ONNX and TensorRT respectively. In TensorRT, only 222 of 227 exact-K boxes matched the 225 returned with zeros.

## What the attention control shows

Within the same 80-slot World graph, masked zeros and unmasked repeats produced identical ordered candidate records in all 1,920 comparisons. With zeros as input, allowing the unused rows to enter the four maxima changed final IDs on 26, 26 and 28 images at K=1 across the three backends. This isolates an effect of the attention inputs at fixed shape.

Switching to the separate mask engine also changed results in TensorRT. Even at **K=80 with every row active**, 58 of 128 images changed final IDs and 12 changed box counts between the two plans. The corresponding ONNX graph pairs agreed exactly. The [rebuild study](REBUILDS.md) reproduced the original plans' outputs and added a static control without the mask. Rebuilding the dynamic opt5 graph alone changed final IDs on 27–34 images. Validate the plan you intend to ship.

## A tie changes the winner

On COCO image 294 with only the person prompt (K=1), World in mixed ONNX precision returned the same 14 candidate IDs for exact K and repeat. Only one box survived in each case. In the [per-image data](results/padding/images.csv), this contributes a changed final ID, zero count difference and one geometric match.

| Input | Score at 32850 | Score at 32851 | Location kept |
|---|---:|---:|---:|
| Exact K=1 | 0.7373046875 | 0.7373046875 | 32850 |
| Repeat to 80 | 0.73583984375 | 0.7373046875 | 32851 |
| Mask padded rows at all four maxima | 0.73583984375 | 0.7373046875 | 32851 |

The filter restores location order, so stable NMS favors 32850 in a tie. The two winning boxes overlap at IoU 0.9816. Masking changes which rows can win an attention maximum. It still leaves the graph computing 80 rows. The result gives no basis for attributing the small score difference to a particular kernel.

### Ties with five active prompts

At K=5, two more World mixed ONNX ties broke between **person** candidates. For each image the candidate IDs were unchanged. The earlier location won the tie at exact K. With repeat its score fell and the later location won. The last column compares the two winners in input coordinates. Neither example involves a change of class or isolates the effect of unmasking zeros.

| Image | Candidates → kept on each side | Location kept, exact → repeat | Both scores at exact K | Repeat scores in location order | Winner IoU |
|---|---:|---|---:|---|---:|
| 315 | 62 → 7 | 32931 → 32971 | 0.4921875 | 0.490234375, 0.4921875 | 0.9872 |
| 589 | 11 → 1 | 32906 → 32907 | 0.916015625 | 0.91552734375, 0.916015625 | 0.9949 |

To inspect all three examples, run from the repository root with `ARCHIVES` pointing to the local candidate directory. The original files had these SHA-256 digests.

```text
01b77bc4b26fb20f4b1473ef430279f7b8a16076fc4e8d0bfe081bc1a0b8e1a0  padding-world-ort16-1.npz
f5b1df9a3318064faff51b7476e7cf69d99e7231c929aee102eed9c8237ac46b  padding-world-ort16-5.npz
```

```sh
PYTHONPATH=model/native python3 - <<'PY'
import os
from pathlib import Path
import numpy as np
from postprocess import corners, nms

archives = Path(os.environ.get("ARCHIVES", ".work/open"))
for active, image, locations in [(1, 294, [32850, 32851]), (5, 315, [32931, 32971]), (5, 589, [32906, 32907])]:
    with np.load(archives / f"padding-world-ort16-{active}.npz") as archive:
        winners = []
        reference = archive[f"exact-{image:012d}"]
        for case in ("exact", "repeat", "mask"):
            rows = archive[f"{case}-{image:012d}"]
            kept = nms(rows)
            winner = kept[np.isin(kept[:, 0], locations)]
            scores = rows[np.isin(rows[:, 0], locations), :3]
            print(image, case, len(rows), len(kept), scores.tolist(), winner[:, 0])
            if case in ("exact", "repeat"):
                np.testing.assert_array_equal(rows[:, :2], reference[:, :2])
                assert len(winner) == 1 and len(scores) == 2
                winners.append(winner)
        boxes = corners(np.vstack(winners)).astype(float)
        overlap = np.maximum(0, boxes[:, 2:].min(axis=0) - boxes[:, :2].max(axis=0)).prod()
        print("winner IoU", overlap / ((boxes[:, 2:] - boxes[:, :2]).prod(axis=1).sum() - overlap))
PY
```

## Controlled comparisons

For each of 128 COCO128 images, use the first K of the same 80 normalized text embeddings at K = 1, 5, 20, 40 and 80. Use one image at a time, letterboxed to 1280 × 1280. Each [T4 backend](REPRODUCE.md#padding-and-batch-study-environment) runs its own exact-K reference. The [earlier FP32 comparison](RUNTIME.md#a-fixed-shape-can-change-the-answer) used a separate static graph for padding. This run uses **one dynamic graph or plan** per model and backend for all three cases.

| Input | Rows passed to the detector | Rows scanned by CUDA |
|---|---|---|
| `exact` | First K | First K |
| `zero` | First K, then zeros up to 80 | First K |
| `repeat` | First K, then copies of the first embedding up to 80 | First K |

For World, a [second graph](model/native/mask_export.py) accepts 80 rows and a shared Boolean `keep` tensor. At blocks 12, 15, 18 and 21, `Where` excludes masked logits with negative infinity before the maximum over text cues. Zero as a replacement logit can win against negative scores. See the [CPU intervention](ATTENTION.md) for the original counterexample.

| Comparison in the [agreement table](results/padding/agreement.csv) | What varies |
|---|---|
| `mask` → `zero_control` | Identical zero-padded text in the same graph. Only the four maxima regain access to the unused rows. |
| `mask` → `repeat_control` | Compare masked zeros to unmasked duplicates in the same graph at the same shape. |
| `zero` → `zero_control` and `repeat` → `repeat_control` | Same 80 rows with all logits enabled. The graph and, for TensorRT, the engine build change. |
| `exact` → `mask` | Both the shape and the graph can change. This comparison alone cannot isolate attention. |

At K=80 all treatments within each graph must return identical candidate arrays. The [collector](model/native/precision_study.py) checks all 17,280 image evaluations against NumPy using that call's raw prediction. Each location contributes its highest active score if it reaches 0.15. Ties choose the first label. Class-aware CPU NMS uses IoU 0.45.

## How to read the data

The [image rows](results/padding/images.csv) use `(location, class)` sets. `lost` and `added` count differences from the reference. `max_score_delta` is the largest absolute score change over shared candidate IDs before NMS. A blank means there were no shared IDs. `lost_nms` and `added_nms` compare final IDs. In the summary, `changed_ids`, `changed_nms` and `changed_count` count **images** with a changed candidate set, final ID set or number of final boxes, respectively. `changed_records` counts images where any of the seven fields in the ordered candidate array differed, including scores and coordinates.

`matched_iou50` counts final boxes matched one-to-one within each class. In descending test score order, take the best unused reference box at IoU ≥ 0.50 in input coordinates. Two nearby locations can trade rank while keeping the same object. These are agreement measurements. They cannot determine which result is more accurate.

## Reproduce

Use the [GPU setup](REPRODUCE.md) on a checkout with the new targets. Run `make open-padding-precision` for both models and all three backends. Keep `PROMPTS=80`. The collector selects K internally. Local candidates stay in `.work/open`, and CSVs go to `.work/open/padding`. To rebuild the published summary from the image rows alone, run

```sh
PYTHONPATH=model:model/native python3 model/native/study_report.py padding --summarize results/padding
```
