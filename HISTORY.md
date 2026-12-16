This page records the 72-class v1.4.0 experiments. For the current 80-class benchmark see the [release report](README.md). For the original scripts use [the historical source](https://github.com/wufei-png/yolo-world-candidate-filter/tree/v1.4.0).

# YOLO-World on an NVIDIA T4 from FP32 to TensorRT

On the same 128 COCO128 images, my fastest previous FP32 configuration took a median of 37.25 ms per image. Switching to a mixed-precision ONNX graph brought that down to 20.16 ms. TensorRT with FP16 enabled took 9.83 ms. Both half-precision paths beat FP32 on every paired run, but they did change some detections.

[Build and run the comparison](model/native/PRECISION.md) · [Convert the official checkpoint](model/README.md) · [CUDA filter](model/native/filter.cu) · [Earlier GTX 1060 experiment](GTX1060.md)

## Detector latency

I reran the FP32 baseline with cuDNN HEURISTIC and CUDA Graph replay. All three paths used YOLOv8s-worldv2, the same embedded prompts, a single 1280 × 1280 image, FP32 device input and output buffers and the same mapped CUDA filter. Each location contributes at most one candidate at a threshold of 0.15. I used the first 72 COCO classes and zero-padded the last eight text feature rows.

| Backend | Median ms | P95 ms | Median reduction |
|---|---:|---:|---:|
| ONNX Runtime FP32 | 37.247 | 40.404 | — |
| ONNX Runtime mixed FP16 | 20.164 | 23.948 | 45.9% |
| TensorRT 8.6 with FP16 enabled | 9.828 | 12.230 | 73.6% |

The [latency CSV](model/native/latency.csv) covers two rounds per image after 12 warm-ups per backend. I rotated the starting backend and reversed each image's order on the second pass. The timer runs from a synchronized GPU input through detector inference to ordered CPU candidates. It excludes upload, preprocessing, graph capture, engine building and NMS. The two ONNX runs used the same runtime settings. TensorRT chose its own tactics and layer precisions. The comparison measures the combined effect of those choices.

## What changed in the boxes

I ran class-aware greedy NMS at IoU 0.45. For a direct comparison, I matched detections in descending score order to unused FP32 boxes of the same class at IoU ≥ 0.50. The last column measures agreement with FP32, independently of the labels.

| Backend | Candidates | After NMS | AP | AP50 | Matched FP32 boxes |
|---|---:|---:|---:|---:|---:|
| ONNX Runtime FP32 | 5,631 | 787 | 24.649 | 37.388 | 787 |
| ONNX Runtime mixed FP16 | 5,626 | 787 | 24.648 | 37.490 | 778 |
| TensorRT with FP16 enabled | 5,609 | 790 | 24.759 | 37.645 | 779 |

TensorRT lost 80 candidate IDs and added 58 relative to FP32. Of those 138 differences, 102 had a score in [0.15, 0.16) on the side that kept the candidate. After NMS, the sets of location and class IDs differed on 40 of 128 images. The TensorRT builder warned about subnormal values, underflow and clipping to the largest finite FP16 value. I did not isolate the effect of each conversion.

The [box counts](model/native/quality.csv) cover all 128 images. AP uses the 126 with matching label files, 857 boxes and 64 represented categories among the 72 prompts. I used COCOeval with IoU thresholds 0.50 to 0.95 after applying the score cutoff. This small, thresholded evaluation does not establish an accuracy gain or guarantee equivalent results elsewhere. I keep FP32 as the default.

## Throughput from JPEG to CPU NMS

I ran the same 128 JPEGs in filename order with serial processing, then with two and four preprocessing threads. One thread ran GPU inference, while another handled CPU NMS. Each backend processed one image at a time on the GPU. Every pipelined output matched that backend's serial results in order. The four-worker run also matched NMS applied to the separately saved candidates.

| Backend | Serial | Two workers | Four workers |
|---|---:|---:|---:|
| ONNX Runtime FP32 | 14.61 | 20.99 | 21.02 |
| ONNX Runtime mixed FP16 | 19.55 | 37.23 | 37.26 |
| TensorRT with FP16 enabled | 23.31 | 56.90 | 59.80 |

These are images per second, calculated as 256 images divided by the combined time of [two runs](model/native/throughput.csv) per setting. I reversed worker counts in the second run. The timer covers file reads, decoding, letterboxing, upload, inference, candidate copies, NMS and draining the queue. Files were cached. I excluded JSON serialization and did not test a video stream.

The best aggregate result was TensorRT with four workers. Its two runs reached 64.22 and 55.95 images/s. Two workers reached 58.99 and 54.95 images/s. I'd start with two workers and measure on the target host before adding more. In a [preliminary run](model/native/initial-throughput.csv), CPU-side times varied substantially. I switched to reusable input buffers, checked all 128 preprocessed tensors against the original routine and repeated the full comparison. I can't attribute the difference between runs to buffer reuse alone.

## Earlier FP32 experiments

I first moved candidate filtering to the GPU while keeping NMS on the CPU. Then I changed cuDNN settings. The following tests were separate runs on the same shared T4. GPU clocks and workload order varied. Use the baseline within each comparison. The 42.89 ms measurement below and the 37.25 ms measurement above use the same FP32 settings in different runs.

### Detector settings on the T4

I kept the same FP32 model, native mapped filter and fixed GPU input and output addresses. I changed the cuDNN convolution search setting and tested CUDA Graph replay of the detector separately. Each variant ran on all 128 images twice after 12 warm-up runs. The timer includes inference and filtering. It excludes graph capture, upload and NMS.

| cuDNN search | CUDA Graph | Median ms | P95 ms | Median reduction vs DEFAULT |
|---|---|---:|---:|---:|
| DEFAULT | Off | 51.635 | 53.433 | — |
| DEFAULT | On | 51.340 | 53.260 | 0.57% |
| HEURISTIC | Off | 43.343 | 45.083 | 16.06% |
| HEURISTIC | On | 42.889 | 44.349 | 16.94% |

HEURISTIC accounted for most of the improvement. Graph replay saved another 0.45 ms at the median with HEURISTIC in this run. I would try the convolution setting first. Both are opt-in. The CLI keeps DEFAULT and leaves graph replay off.

In the [four-way test](model/native/runtime4.csv), DEFAULT with graph replay returned exactly the same ordered records as DEFAULT without replay in all 256 comparisons. Both HEURISTIC variants kept every location and class ID in order. The largest score change was 0.00003481 and the largest coordinate change was 0.003052 pixels in the padded input. Only 6 of 256 comparisons per HEURISTIC variant matched in every field. A score closer to the threshold could change which candidates survive on other images.

I repeated the [two-way test](model/native/final2.csv) after changing the workspace to allocate buffers on demand. DEFAULT took 50.665 ms and HEURISTIC took 42.316 ms at the median, a 16.48% reduction. Execution order mattered. HEURISTIC won 133 of 256 pairs. Comparing runs in the same position, the medians were 41.88 vs 36.01 ms when run first and 51.78 vs 43.78 ms when run second. Each ran first once per image. GPU clocks varied. The timings below come from separate experiments, so the percentage gains should not be added together.

[Run the detector settings comparison](model/native/README.md#compare-runtime-settings) · [Try the optional settings](model/native/README.md#choose-a-detector-configuration)

## What crosses PCIe

I used all 128 COCO128 images, batch one, 1280 × 1280 FP32 input and the first 72 COCO prompts embedded in the official checkpoint. The remaining eight text feature rows are zero. Each location contributes at most one box. The maximum active score must be at least 0.15. The first class wins ties.

The raw tensor is [1,84,33600], or 11,289,600 bytes. Between 0 and 217 locations per image qualified, with a median of 32.5. Each candidate takes seven FP32 values for the location index, class ID, score and four coordinates. That works out to a median of 910 bytes of records. The native kernel also reads back a four-byte count. These are logical payloads, excluding bus overhead.

A CUDA thread scans the classes for one location. Qualifying threads reserve slots with an atomic counter, so their results can arrive in any order. The CPU sorts by original location before handing the records to the caller. In the fastest native filter the GPU writes directly to mapped, page-locked host memory. Reading the count waits for the kernel to finish. There is no second copy call for the records.

## Where the time went

I timed two different operations. The filter test starts with detector output on the GPU. The detector test starts with a preprocessed image on the GPU and includes inference. Both stop when the CPU has ordered candidates. The table reports medians in milliseconds. Each row ran on the same images. Each column comes from a separate run.

| Implementation | What changed | Filter only | Detector + filter |
|---|---|---:|---:|
| CPU copy | Full readback, extra host copy, scan each location | 7.938 | 58.286 |
| CPU strided | Remove the extra host copy | 5.598 | 55.344 |
| CPU contiguous | Scan one class row at a time | 2.383 | 52.962 |
| CUDA allocate | Scan on GPU, allocate count and records per call | 0.160 | 51.628 |
| CUDA reuse | Keep both buffers across calls | 0.100 | 50.910 |
| CUDA pinned | Copy records to page-locked memory | 0.094 | — |
| CUDA mapped | Write records directly into mapped host memory | 0.084 | 50.758 |
| ONNX prototype | ArgMax ran on CPU | 3.054 | 53.882 |
| ONNX v1.0 | Resolve class ties on GPU after filtering | 0.843 | 51.146 |
| ONNX Squeeze | Remove batch dimension without a full Gather | 0.723 | — |
| ONNX v1.1 | Pool over all 72 classes at each location | 0.534 | 50.158 |

A dash means I only tested the filter. The native paths reuse the detector output buffer throughout. The allocation row measures per-call allocation of the count and candidate records alone. The ONNX paths use a separate combined graph for each detector variant.

The CPU changes alone cut the detector median by 9.1%. Comparing GPU filtering with the **contiguous CPU scan** gives a more useful estimate of its incremental value. In this run the native mapped path reduced median latency by 4.2% and the combined ONNX v1.1 graph by 5.3%.

## A second run with three paths

I ran the three paths again for [four rounds](model/native/repeat.csv) after 12 warm-up passes each. Each round includes all 128 images. Times are medians in milliseconds, pooled across 512 runs per path in the last row.

| Round | Contiguous CPU | Mapped CUDA | ONNX v1.1 |
|---|---:|---:|---:|
| 1 | 52.667 | 49.883 | 50.653 |
| 2 | 53.576 | 50.811 | 50.643 |
| 3 | 53.724 | 50.544 | 51.557 |
| 4 | 53.709 | 51.073 | 50.985 |
| All | 53.517 | 50.593 | 50.816 |

Relative to the contiguous CPU baseline, the two GPU paths saved 5.5% and 5.0% respectively. The combined graph had the lowest median in the nine-way run. Native CUDA led in the repeat. I would use the combined graph for a new ONNX Runtime integration and the native kernel if the raw tensor is already on the GPU. I wouldn't choose between them on a fraction of a millisecond from one run.

## Changes that didn't pay off

I tried a second pass to recover the class only for qualifying locations. It took 0.103 ms with mapped output. Tracking four independent maxima and merging them took 0.090 ms with 256 threads per block and 0.118 ms with 128. None beat the simple mapped kernel on these inputs. Denser workloads may behave differently.

The ONNX prototype exposed a different problem. In an ONNX Runtime 1.17.1 profile, ArgMax ran on CPU and copied 72 × 33,600 scores (9,676,800 bytes) back to the host. The revised graph finds qualifying locations first and assigns higher priority to earlier classes on ties. The v1.1 standalone profile placed all 25 executed nodes on CUDA. Pooling across classes was slower on my [separate CPU test](model/results/README.md), so the CPU export keeps ReduceMax.

## Original FP32 test conditions and limits

I used an NVIDIA T4, a Xeon Gold 6252 and ONNX Runtime 1.17.1 with the CUDA provider. An idle worker also occupied GPU memory. GPU clocks varied during the tests. I rotated the order of variants for each image and reversed it on the following round. The [filter sweep](model/native/filter.csv) ran six rounds after 24 warm-up passes per variant. The [nine-way detector comparison](model/native/detector.csv) ran two rounds after six warm-ups. I kept every timed sample.

With DEFAULT, all outputs in the original filter and detector comparisons matched a NumPy scan of the saved T4 detector outputs, including indices, class IDs, scores, coordinates and order. The checks cover candidate selection before NMS. They do not measure model accuracy. Timers exclude preprocessing, upload, binding setup, verification, NMS and video I/O. These results cannot predict video FPS.

My [earlier GTX 1060 replay](GTX1060.md) used a separate text encoder, a PCIe Gen3 ×1 link and a standalone C++ benchmark. Its median payload of 340 bytes included a count and 12 records. I would not use the timing difference between those runs to rank the GPUs.
