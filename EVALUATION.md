# Does adding prompts change a person detection?

On the T4 I ran the same image twice with the same embedding for "person". In one pass it was the only class. In the other it appeared alongside the other 79 COCO names. I counted how often the raw person scores crossed 0.15, then compared the location IDs left after class selection and NMS.

| Change from one prompt to 80 | YOLO-World v2 S | YOLOE v8 S |
|---|---:|---:|
| Raw person scores crossing 0.15, summed over all locations and images | 741 | 0 |
| Images with a maximum person score change above 0.05 | 80/128 | 0/128 |
| Images with a different set of final person location IDs | 61/128 | 1/128 |
| Person boxes after NMS, one prompt → 80 | 226 → 222 | 257 → 257 |
| Person AP, one prompt → 80 | 39.16 → 45.83 | 42.37 → 42.37 |

The last row holds the evaluation class fixed. It uses 126 COCO128 images with matching labels and a score cutoff of 0.15. A location ID identifies a prediction before decoding. A change of ID can mean that a neighboring candidate won NMS for the same object.

At 80 prompts YOLO-World had 1,936 person scores above or equal to the threshold. Only one of those lost the top-class decision to another label. For YOLOE, six out of 2,149 lost that decision. Most of the change in YOLO-World was already visible before the winner was selected.

There is a reason to check this for each model. In the tested Ultralytics graphs, YOLO-World feeds text into attention blocks before the detection head. YOLOE uses the text features at the head. In the latter model the box channels stayed unchanged across the sets I tested, and raw person scores changed by at most 0.000004. These results describe these checkpoints and inputs. They do not establish how every open-vocabulary model behaves.

### Controlling for class count

I also held K at five. Replacing bicycle, car and motorcycle with cat, dog and bowl changed final person IDs on 39 images with YOLO-World and one image with YOLOE. Reversing the original five labels and remapping the person index changed no final person IDs for either model.

[Person metrics](results/open/person.csv) · [YOLO-World per-image rows](results/open/world-sensitivity.csv) · [YOLOE per-image rows](results/open/yoloe-sensitivity.csv)

Run `make open-sensitivity`. In person.csv the changed_ids column uses the five-word baseline for alternate and reverse. The raw changes and crossings always use the single-word baseline.

## Larger evaluations

Both runs used TensorRT with FP16 enabled and a dynamic profile tuned at K=5, running at K=80. Input was 1280 × 1280, batch one, with class-aware NMS at IoU 0.45. I selected at most one class per location and kept scores ≥ 0.15. The threshold is the one used in the runtime study. It truncates precision-recall curves. Do not compare these numbers directly to model cards with different prompts, thresholds or image sizes.

| Benchmark | YOLO-World AP / AP50 | YOLOE AP / AP50 |
|---|---:|---:|
| All 5,000 COCO val2017 images, 80 classes | 26.64 / 41.11 | 21.42 / 34.73 |
| LVIS overlap, 4,809 images, 80 selected classes | 14.42 / 22.57 | 15.67 / 25.07 |

For COCO I used the original category IDs and COCOeval. For LVIS I used the intersection of LVIS v1 validation and COCO val2017. I sorted category IDs within each frequency group by the SHA-256 of their decimal ID. I selected the first 26 rare, 27 common and 27 frequent categories, sorted those IDs numerically, and used their names with underscores converted to spaces. This rule does not use model scores. Only 53 of the 80 selected categories had positive annotations in the intersection. I used the LVIS evaluator with its negative and non-exhaustive category handling and a 300-detection cap. This is a subset evaluation, not a full LVIS ranking.

The model ordering changed across the two evaluations. Before adopting a detector I would compare the intended vocabulary on representative labeled images. I would also rerun the comparison after changing the word list.

[COCO World](results/open/coco-world.csv) · [COCO YOLOE](results/open/coco-yoloe.csv) · [LVIS prompts](results/open/lvis-prompts.json) · [LVIS World](results/open/lvis-world.csv) · [LVIS YOLOE](results/open/lvis-yoloe.csv)

Use `make open-eval BACKEND=trt16` with the [setup instructions](OPEN.md). No evaluation images or detector weights are included.
