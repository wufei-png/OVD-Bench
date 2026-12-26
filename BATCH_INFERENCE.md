# One detector call for multiple images

For 5,000 val2017 images, paired uncertainty and isolated memory measurements, see the [v1.16 comparison](PAIRED.md#t4-batching). The timings here use the earlier COCO128 workload.

**Start with B=4 for throughput on these TensorRT plans.** Relative to B=1 it delivered 15.4% more images per second for World and 15.0% more for YOLOE. The cost was a whole-call P95 of 39.95 and 37.45 ms, before any queueing. B=1 had the lowest latency on every backend.

![Throughput and whole-call P95 for each model, backend and batch size](results/batch/batch.png)

## Through CPU NMS on a T4

Each cell gives **images/s · P95 ms per call**. Each row rotates sizes on the same inputs. Models and backends ran in separate blocks, so the paired comparisons are across columns. See [all timings](results/batch/latency.csv) for medians and the earlier stop at ordered candidates.

| Detector | Backend | B=1 | B=2 | B=4 | B=8 |
|---|---|---:|---:|---:|---:|
| World | ORT FP32 | 22.23 · 46.18 | 22.00 · 93.70 | 22.11 · 184.47 | 21.95 · 372.43 |
| World | ORT mixed | 44.40 · 23.42 | 46.48 · 44.70 | 48.38 · 84.44 | 47.73 · 169.82 |
| World | TensorRT FP16 enabled | 90.60 · 12.00 | 96.97 · 22.05 | **104.57 · 39.95** | 101.23 · 80.84 |
| YOLOE | ORT FP32 | 24.82 · 41.62 | 24.55 · 83.89 | 24.39 · 166.18 | 24.16 · 335.50 |
| YOLOE | ORT mixed | 50.87 · 20.66 | 52.79 · 39.44 | 54.54 · 74.96 | 53.19 · 152.73 |
| YOLOE | TensorRT FP16 enabled | 98.88 · 11.13 | 107.85 · 20.01 | 113.71 · 37.45 | **115.22 · 72.08** |

In all 16 paired groups, B=4 beat B=1 for both lower-precision backends on both models. B=8 beat B=4 only for YOLOE on TensorRT. There it won all 16 groups, but gained just 1.3% throughput and nearly doubled P95. FP32 throughput peaked at B=1 on both models. These comparisons use one build per plan and one T4.

## What runs together

The [exporter](model/native/vocab_export.py) varies only the leading image dimension. One invocation takes `[B,3,1280,1280]` and a single `[1,80,512]` text input shared across the batch. The output is `[B,84,33600]`. All sizes including B=1 use the same graph or plan within a model and backend. TensorRT uses one optimization profile with minimum 1, optimum 4 and maximum 8. There is one caller and one detector instance.

The [mapped CUDA filter](BATCH.md) scans each image independently with an inclusive threshold of 0.15. Class-aware CPU NMS runs serially per image at IoU 0.45. The [collector](model/native/precision_study.py) checks every image at every size against NumPy on the same raw output before timing. Timed calls must reproduce every ordered candidate, including its score and coordinates.

An [independent FP32 CPU check](results/batch/export.csv) compared the batch graph with the original single-image graph at K=80 using ONNX Runtime 1.20.2. The maximum absolute difference in raw scores and coordinates was zero for both models, all 128 images and all four batch sizes. The GPU tests below use the [T4 study environment](REPRODUCE.md#padding-and-batch-study-environment).

## What the clock includes

Split 128 COCO128 images in filename order into four blocks of 32 images. Within each block, run four rounds. Rotate the starting size of `1,2,4,8` by block plus round so that each size takes each position once per block. After binding, warm up with three calls at that size. All 32 images then contribute to the timed run. The [call log](results/batch/calls.csv) records the first filename stem of each contiguous batch.

| Stage | Start | End |
|---|---|---|
| `ordered` | Synchronized resident input, just before inference | Ordered CPU candidate arrays for all images, including GPU filtering and readback |
| `nms_end` | Same start | Completion of CPU NMS for the last image |

The two timings overlap. P50 and P95 measure **whole calls**. The mean cost per image divides summed call time by 512 images per size. Throughput divides 512 by those seconds. `faster_groups` counts how often the same 32 images in the same round took less total time than B=1, out of 16 groups. Repeated rounds reuse images. The groups are descriptive and do not represent 16 independent datasets.

The timer excludes JPEG decoding, resizing, upload, shape changes, warm-up, correctness checks and queueing to form a batch. The [JPEG pipeline](FIXED.md) includes host work and overlaps it with single-image inference. Video stream capacity requires [a separate load test](DECISIONS.md#5-measure-concurrency-and-stream-capacity).

## Accuracy and agreement

The [AP table](results/batch/ap.csv) uses COCOeval on 126 labeled images, 929 boxes and 71 represented classes. Scores are on a 0–100 scale at the stated confidence cutoff. Images 250 and 508 have no label file and still contribute to timing and agreement. This small training subset cannot establish accuracy on the full validation set.

The [agreement table](results/batch/agreement.csv) compares each B with `1` on the same backend. For lower precision it also reports `ort32-1`, the FP32 B=1 reference for that model. See [metric definitions](PADDING.md#how-to-read-the-data) and the [per-image rows](results/batch/images.csv).

| Detector | Backend | AP B=1 | AP B=2 | AP B=4 | AP B=8 | Images with changed final IDs at B=2 / 4 / 8 |
|---|---|---:|---:|---:|---:|---|
| World | ORT FP32 | 24.983 | 24.983 | 24.983 | 24.983 | 0 / 0 / 0 |
| World | ORT mixed | 25.043 | 25.044 | 25.044 | 25.050 | 16 / 16 / 14 |
| World | TensorRT FP16 enabled | 25.100 | 25.100 | 25.100 | 25.100 | 0 / 0 / 0 |
| YOLOE | ORT FP32 | 23.380 | 23.380 | 23.380 | 23.380 | 0 / 0 / 0 |
| YOLOE | ORT mixed | 23.392 | 23.402 | 23.408 | 23.412 | 8 / 9 / 14 |
| YOLOE | TensorRT FP16 enabled | 23.400 | 23.400 | 23.400 | 23.400 | 0 / 0 / 0 |

Both TensorRT plans preserved the complete B=1 candidate arrays at larger sizes. At B=1, however, TensorRT differed from ORT FP32 on final IDs in 37 World and 42 YOLOE images. Compare precision separately from batch size.

ORT FP32 kept final IDs despite small numerical differences. In mixed ONNX, World B=4 matched 828 of the 830 B=1 boxes and returned 828. YOLOE B=4 matched 987 of 991 and returned 987. AP changed by less than 0.021 points for every size relative to its own B=1. Inspect individual detections before accepting a change on this evidence.

## Reproduce

Use the [GPU setup](REPRODUCE.md) with `make open-batch`. Results go under `.work/open/batch`. Local candidate archives and per-backend timing files stay in `.work/open`. To recalculate [latency](results/batch/latency.csv) and agreement from the public CSVs, run

```sh
PYTHONPATH=model:model/native python3 model/native/study_report.py batch --summarize results/batch
python3 tools/batch_plot.py results/batch
```

AP needs the local candidates and labels. To rescore after inference, or to check the [FP32 export](model/native/check_batch_export.py) against independent single-image calls after **both** studies have exported their graphs, run in a native environment from the repository root.

```sh
export PYTHONPATH="$PWD/model:$PWD/model/native"
cd .work/open
python3 ../../model/native/study_report.py batch
python3 ../../model/native/check_batch_export.py
```
