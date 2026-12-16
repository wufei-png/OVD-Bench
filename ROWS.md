# How much does copying fewer score rows help?

[The question from @pderrenger](https://github.com/orgs/ultralytics/discussions/27773#discussioncomment-20455652) exposed a weakness in my [first comparison](FIXED.md#how-many-prompts-justify-gpu-filtering). Even when I wanted only the person class, the CPU path copied scores for all 80 classes. The four box rows and the person scores sit next to each other in memory. One pinned copy can fetch all five rows.

**At K=1, copying 0.64 MiB instead of 10.77 MiB saved 1.010 ms per image in the paired comparison.** Mapped filtering still had a small lead of 0.137 ms through CPU NMS, about 0.3% of the total. The prefix CPU path finished first in 358 of 768 head-to-head comparisons with mapped filtering. For a person-only application that already has CPU postprocessing, I would try the smaller copy first. At K=80 the paired lead for mapped filtering grew to 2.765 ms.

## COCO128, detector through CPU NMS

Times are in milliseconds. The first three latency columns are medians. Positive paired differences mean the first path took longer. Brackets show 95% bootstrap intervals.

| K | Prefix MiB | Full CPU | Prefix CPU | Mapped GPU | Full − prefix | Prefix − mapped |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.64 | 44.669 | 43.687 | 43.545 | 1.010 [0.887, 1.115] | 0.137 [0.016, 0.216] |
| 5 | 1.15 | 44.672 | 43.695 | 43.429 | 1.004 [0.865, 1.106] | 0.298 [0.127, 0.417] |
| 20 | 3.08 | 44.829 | 43.987 | 43.250 | 0.812 [0.693, 0.888] | 0.745 [0.661, 0.898] |
| 40 | 5.64 | 44.907 | 44.373 | 42.934 | 0.565 [0.449, 0.696] | 1.441 [1.270, 1.547] |
| 80 | 10.77 | 45.389 | 45.375 | 42.507 | -0.016 [-0.111, 0.152] | 2.765 [2.686, 2.944] |

The two CPU modes perform the same copy at K=80. Their difference gives a useful check on timing noise. All 11,520 timed calls matched the NumPy reference exactly before and after NMS.

## COCO128, readback and filtering only

These medians in milliseconds come from inside the same calls. Counts are surviving locations per image before NMS.

| K | Median count | Max count | Full CPU | Prefix CPU | Mapped GPU |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 115 | 1.065 | 0.223 | 0.129 |
| 5 | 9.5 | 136 | 1.177 | 0.351 | 0.129 |
| 20 | 12 | 195 | 1.486 | 0.775 | 0.139 |
| 40 | 19.5 | 220 | 1.894 | 1.385 | 0.154 |
| 80 | 33.5 | 224 | 2.658 | 2.664 | 0.178 |

Mapped filtering was faster in every filter-only pair. At K=1 even the busiest image had just 115 surviving locations. The ordering was less consistent once detector variability entered the comparison. Read across each row to compare paths. The detector always computes the same 80 scores per location, so the decline in mapped total latency down the table should not be interpreted as a benefit of scanning more rows.

![Paired latency differences on COCO128 and the one-class synthetic sweep](results/rows/rows.png)

## What each path does

The official YOLOv8s-worldv2 detector computes scores for all 80 COCO classes. K selects the first K rows in [checkpoint order](results/80/prefixes.json) after inference. This experiment leaves the FP32 output shape at `[1,84,33600]`. [Changing the detector's vocabulary](RUNTIME.md) is a separate experiment.

- **Full CPU** (`contiguous`) copies all 84 rows into pinned host memory, then scans the first K score rows.
- **Prefix CPU** (`selected`) uses the same allocation and CPU loop. One synchronous copy transfers only `(4 + K) × 33,600 × 4` bytes. This assumes a contiguous prefix. Scattered class IDs could require extra transfers or a gather.
- **Mapped GPU** (`mapped`) runs one CUDA thread per location. Passing records go directly to mapped host memory. The CPU reads the count and sorts by location before NMS. The logical payload is 4 bytes per image plus 28 bytes per survivor. Payload excludes PCIe protocol overhead.

## Why survivor count matters

I also held the candidate count fixed while varying K. For each count I placed scores of 0.5 at random locations in class zero and set all other scores to zero. Every K saw the same locations at that density. These timings cover **readback and filtering only**. Each cell has 18 runs per path after four warm-ups. The table brackets the first change in which path had the lower median.

| K | Full CPU overtook mapped between | Prefix CPU overtook mapped between |
|---:|---:|---:|
| 1 | 16,800–33,600 | 1,024–2,048 |
| 5 | 16,800–33,600 | 4,096–8,192 |
| 20 | 16,800–33,600 | 16,800–33,600 |
| 40 | 16,800–33,600 | 16,800–33,600 |
| 80 | No crossing observed | No crossing observed |

At K=1 and 32 survivors, full CPU, prefix CPU and mapped GPU took 966, 160 and 70 µs respectively. At 2,048 survivors the prefix took 207 µs against 241 µs mapped and won 13 of 18 pairs. The mapped path has to write and sort more records as density rises. The CPU transfer size stays fixed for each K.

Treat these as sampled ranges. At K=20 and 16,800 survivors, for example, the prefix lost by just 4.5 µs on marginal medians and won 10 of 18 pairs. The synthetic sweep cannot locate a detector-through-NMS crossover.

## How I measured

I used one NVIDIA T4 on a shared Xeon Silver 4216 host. The GPU was reserved for this run. The link reported **PCIe Gen3 ×16** throughout sampling. The container had a four-CPU limit. Clocks were unlocked. The driver was 570.133.07. I used Python 3.10.12, NumPy 1.26.4, Pillow 11.3.0 and ONNX Runtime GPU 1.20.2 with CUDA Graph replay and HEURISTIC cuDNN search. I compiled the filters with NVCC 12.1.105, GCC 9.4, `-O3 -arch=sm_75` and host `-march=haswell`. The default build uses the local CPU target. The exported graph matched the original FP32 graph (SHA-256 `ebc41087525a6e9698db96b76cff69d3f43c2ad328ae33dc0cc026a501e224ad`). The earlier sweep used a different host, convolution settings and timing boundary. All comparisons here use the new run.

For each of 128 COCO128 images I ran all six path orders once per K after two warm-up images. Each timed call starts with the same resident 1280 × 1280 image, batch one, reruns the detector, synchronizes, filters at score ≥ 0.15 and applies the same stable class-aware CPU NMS at IoU 0.45. JPEG decoding, resizing, input upload and correctness checks are outside the timer. The filter timer starts after detector synchronization and ends when ordered CPU records are ready.

The [raw timings](results/rows/real.csv) and [summary](results/rows/real-summary.csv) use microseconds. P50 and nearest-rank P95 describe each path separately. For paired estimates I averaged the six differences for each image and took the median across images. The 95% percentile intervals resample 128 images with replacement 10,000 times (seed 27773). They describe variation across these images on this run. They cannot account for changing machines or rerunning on another day. The summary also reports the median of all 768 individual paired differences and win counts.

## Reproduce

Follow the [Docker prerequisites](REPRODUCE.md) and choose an idle GPU.

```sh
git clone --branch v1.10.0 https://github.com/wufei-png/yolo-world-candidate-filter.git
cd yolo-world-candidate-filter
make rows
```

Find the CSVs and plot under `.work/80/`. The command reuses eligible export and compile caches and reruns both timing sweeps. To check the published data without a GPU, use a Python environment with the [CPU check dependencies](.github/workflows/check.yml).

```sh
export PYTHONPATH=model:model/native
python3 -m unittest test_core.RowReadbackTests
python3 tools/plot_rows.py results/rows
```

[Density timings](results/rows/density.csv) · [Density summary](results/rows/density-summary.csv) · [Benchmark](model/native/rows.py) · [Summary code](model/native/rows_summary.py) · [CUDA and CPU implementation](model/native/filter.cu)
