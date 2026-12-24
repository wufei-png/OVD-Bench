# YOLO-World on a T4 with all 80 COCO classes

I timed three ways to run the official YOLOv8s-worldv2 checkpoint on all 128 COCO128 images. Median detector latency including candidate filtering was **37.77 ms in FP32, 20.79 ms in ONNX mixed precision and 10.35 ms with TensorRT FP16 enabled**. The faster paths changed some detections.

[Prompt scaling](#how-many-prompts-justify-gpu-filtering) · [Detection examples](#what-changed-in-the-boxes) · [Fresh-clone verification](VERIFICATION.md)

## Run it

```sh
git clone --branch v1.5.0 https://github.com/wufei-png/OVD-Bench.git
cd OVD-Bench
make demo
make reproduce
```

Use a Linux x86-64 machine with Docker, NVIDIA Container Toolkit, GNU Make and a CUDA GPU. The first run pulls NVIDIA's image and installs public Python packages. The demo checks the official downloads, exports the detector, compiles the kernel and writes an annotated JPEG and JSON to `.work/80/demo/ort32/`. The full run also builds a local TensorRT engine. Find your measurements, plots and report under `.work/80/`.

```sh
make doctor
make demo BACKEND=trt16 ARGS="--images samples"
make demo PROMPTS="dog,cat,person"
make study
```

For the 72-class regression, run `make regression PROMPTS=72` from a [current checkout](REPRODUCE.md#docker). GitHub now serves the v1.4.0 source archive under the OVD-Bench name, which changes the archive digest checked by v1.5.0.

Put your JPEGs under samples for the batch example. See [installation, stage commands and retry instructions](REPRODUCE.md) for native setup, GPU selection, network settings and cache behavior. [Download the official weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt) only if you want to run the converter manually.

## What the T4 measured

I used a single NVIDIA T4 on PCIe Gen3 ×16, a Xeon Gold 6252, 1280 × 1280 input, batch one and a score cutoff of 0.15. The model uses all 80 embedded prompts. Each location contributes at most one box. The first class wins ties. A mapped CUDA kernel returns the qualifying candidates and the CPU restores location order before class-aware NMS at IoU 0.45.

| Backend | P50 ms | P95 ms | Reduction vs FP32 | Boxes after NMS | AP | AP50 |
|---|---:|---:|---:|---:|---:|---:|
| ONNX Runtime FP32 | 37.77 | 40.88 | — | 835 | 25.001 | 37.470 |
| ONNX Runtime mixed FP16 | 20.79 | 23.70 | 45.0% | 831 | 25.088 | 37.570 |
| TensorRT with FP16 enabled | 10.35 | 12.37 | 72.6% | 828 | 25.080 | 37.797 |

Both ONNX paths used HEURISTIC with CUDA Graph replay. I ran each backend twice on each image after 12 warm-ups. I rotated the starting backend and reversed the order on the second round. Timing starts with a synchronized GPU input and stops with ordered candidates on the CPU, before NMS. TensorRT also selects its own tactics, so the third row includes more than a change in precision. GPU clocks varied on this shared machine.

[Latency samples](results/80/latency.csv) · [Box metrics](results/80/quality.csv) · [Reproduction record](VERIFICATION.md)

![Latency distribution, throughput, filtering and AP](results/80/report/performance.png)

### What changed in the boxes

All 128 images contributed to timing and box counts. Images 250 and 508 had no matching label file. The remaining 126 images contained 929 boxes across 71 classes. AP uses COCOeval on those images after the 0.15 score cutoff. Small differences on this subset do not establish an accuracy gain on the full validation set.

ONNX Runtime mixed FP16 matched 826 of its 831 post-NMS boxes to FP32 boxes at the same class and IoU ≥ 0.50. It retained exactly the same location/class pairs after NMS on 100 images. Before NMS, 73 of the 94 added or missing candidate IDs scored in [0.15, 0.16) on the side that kept them.

TensorRT with FP16 enabled matched 821 of its 828 post-NMS boxes to FP32 boxes at the same class and IoU ≥ 0.50. It retained exactly the same location/class pairs after NMS on 78 images. Before NMS, 109 of the 156 added or missing candidate IDs scored in [0.15, 0.16) on the side that kept them.

The TensorRT builder warned about conversions near FP16 range limits. FP32 remains the default. The panels show predictions, including mistakes. Agreement concerns location and class IDs, not confidence or ground truth.

![agreement across three detectors](results/80/report/agreement.png)

[Untitled](https://www.flickr.com/photos/roosterfarm/3573516590/) by julie, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Resized, annotated and arranged side by side.

![difference across three detectors](results/80/report/difference.png)

[Large & Small](https://www.flickr.com/photos/colinbrown/5083164728/) by Colin Brown, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Resized, annotated and arranged side by side.

### Where the time went

Each full-readback CPU run copies 11,289,600 bytes before scanning contiguous class rows. A CUDA thread scans the active classes for one location. The mapped path writes candidates into page-locked host memory, reads back a four-byte count and sorts by original location on the CPU. The logical payload is 4 + 28 × candidates bytes.

| Standalone filter | P50 µs | P95 µs |
|---|---:|---:|
| Full readback and contiguous CPU scan | 2331.3 | 2645.2 |
| CUDA with per-call candidate allocation | 168.3 | 220.3 |
| CUDA with buffer reuse | 108.0 | 162.1 |
| CUDA with mapped host output | 128.8 | 159.0 |
| ONNX prototype with CPU ArgMax | 3221.0 | 3718.1 |
| ONNX tie reduction on GPU | 846.6 | 966.5 |
| ONNX Squeeze and MaxPool | 553.9 | 687.9 |

Buffer reuse had the lowest median in the filter sweep. I kept mapped output across the precision tests for a consistent comparison.

The [isolated filter](results/80/stages.csv) and [detector comparison](results/80/integrated.csv) are separate runs. With DEFAULT convolution search and no graph replay the detector median was 82.38 ms with a CPU scan, 79.50 ms with mapped CUDA and 80.14 ms with the combined ONNX graph. ONNX Runtime printed convolution fallback warnings under DEFAULT. A separate profile placed the 68 convolutions on CUDA. The prototype's ArgMax did run on the CPU.

### JPEG throughput

| Backend | Serial | Two workers | Four workers |
|---|---:|---:|---:|
| ONNX Runtime FP32 | 14.71 | 20.94 | 20.94 |
| ONNX Runtime mixed FP16 | 20.54 | 38.06 | 37.84 |
| TensorRT with FP16 enabled | 24.15 | 59.67 | 64.63 |

Images per second are computed as 256 images divided by the total time across [two passes](results/80/throughput.csv). The timer includes JPEG reads from a warm cache, decoding, letterboxing, upload, inference, copies, CPU NMS and queue drain. I reversed the worker count order in the second pass. Images still ran one at a time on the GPU. Every threaded result matched the serial run of the same backend. No video decoding or live streams were involved.

## How many prompts justify GPU filtering?

The model always computed all 80 embedded prompts. I scanned the first K score rows on the CPU or GPU. The lists are nested in [official model order](results/80/prefixes.json), so one prompt means person and five means person, bicycle, car, motorcycle and airplane. The image, text features, output shape and detector stayed fixed. Class composition and candidate density still change together in this sweep. A model that changes its class dimension at runtime could behave differently.

| K | Median candidates | Bytes returned | CPU filter µs | CUDA filter µs | CPU total ms | CUDA total ms | CUDA wins / 256 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0 | 32 | 1002.8 | 98.4 | 80.76 | 79.50 | 186 |
| 5 | 9.5 | 270 | 1088.4 | 107.2 | 80.88 | 79.34 | 201 |
| 20 | 12.0 | 340 | 1345.5 | 114.9 | 80.72 | 79.23 | 162 |
| 40 | 19.5 | 550 | 1695.7 | 134.6 | 80.96 | 78.53 | 174 |
| 72 | 32.0 | 900 | 2227.3 | 157.6 | 80.65 | 78.25 | 147 |
| 80 | 33.5 | 942 | 2365.0 | 163.0 | 81.21 | 77.79 | 162 |

Each total includes inference and the indicated filter. Wins compare whole-path times on paired inputs. Payload includes a four-byte count. The [raw sweep](results/80/study.csv) rotates the prefix order and alternates CPU and GPU. For each K I ran 256 pairs for each timed region, after two warm-up images. The integrated run uses DEFAULT cuDNN algorithm search with CUDA Graph replay. The CPU reference always copies all 10.77 MiB, even for one active row. In a [separate paired run through CPU NMS](ROWS.md), copying only the box rows and first K score rows cut the K=1 transfer to 0.64 MiB. The filter-only crossover moved down to between 1,024 and 2,048 survivors in the density sweep.

![Prompt count, return payload and controlled density](results/80/report/prompts.png)

Adding classes also changes which objects can qualify. I controlled for that by generating tensors with precisely 0, 32, 512, 8,192 or 33,600 surviving locations, all in class zero. For each density, the same locations were used across K. I ran 12 paired measurements per cell after four warm-ups. The [summary](results/80/scan-summary.csv) includes P50, P95, payload size and paired GPU wins.

With 32 survivors, full-readback CPU time divided by GPU time was 10.4 at one prompt and 14.0 at 80. When all 33,600 locations qualified the ratios were 0.57 at one prompt, 0.99 at 40 and 1.15 at 80. A ratio below one favors the CPU. The GPU path has to return and reorder every record in the dense case.

Against full readback on COCO128 the GPU won 256 of 256 filter-only pairs at K=1 and 256 at K=80. The ratios of median CPU to GPU filtering times were 10.2 and 14.5. With inference included, the corresponding median reductions were 1.6% and 4.2%. The detector work stays fixed. Small changes in its timing can exceed the cost of scanning extra rows. These numbers cannot tell us how a smaller detector head would scale.

## Regression and earlier results

The scan-only K=72 case above still uses 80 embedded classes. For the following test I rebuilt [v1.4.0](https://github.com/wufei-png/OVD-Bench/tree/v1.4.0) and compared it with this release using the first 72 prompts and eight zero feature rows. The raw graphs were identical. All 384 per-image candidate arrays matched exactly. This configuration covers 64 represented categories and 857 labeled boxes.

| Median ms | v1.4.0 | v1.5.0 |
|---|---:|---:|
| ONNX Runtime FP32 | 37.24 | 37.57 |
| ONNX Runtime mixed FP16 | 20.43 | 20.72 |
| TensorRT with FP16 enabled | 10.37 | 10.44 |

The [old](results/72/legacy.csv) and [new](results/72/latency.csv) runners were timed in separate passes with the same locally built plans. The small shifts are descriptive. I did not set a performance pass threshold.

[Original 72-class T4 experiments](HISTORY.md) · [GTX 1060 on PCIe ×1](GTX1060.md) · [Reproduction details](VERIFICATION.md)

See [image credits and usage limits](NOTICE.md). Code is distributed under [AGPL-3.0](LICENSE). See the [upstream model terms](https://www.ultralytics.com/license). Photographs retain their individual licenses. The repository contains no weights, TensorRT plans or private runner.
