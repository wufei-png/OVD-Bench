# Filtering YOLO-World candidates before CPU NMS on an NVIDIA T4

I wanted to keep non-maximum suppression (NMS) on the CPU. My YOLOv8s-worldv2 detector returned 10.77 MiB per image, and most of that data never reached NMS. Would moving the score scan to the GPU still help on a T4 with a full PCIe Gen3 ×16 link?

On 128 COCO128 images, I measured a median of 53.52 ms per image with a contiguous CPU scan, 50.59 ms with a native CUDA filter and 50.82 ms with a combined ONNX graph in a four-round repeat. Both GPU paths saved roughly 5% including inference. The faster of the two changed between runs.

[Run the T4 tests](model/native/README.md) · [Convert the official checkpoint](model/README.md) · [CUDA kernel](model/native/filter.cu) · [Earlier GTX 1060 experiment](GTX1060.md)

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

## Test conditions and limits

I used an NVIDIA T4, a Xeon Gold 6252 and ONNX Runtime 1.17.1 with the CUDA provider. The T4 shared memory with an idle process. GPU clocks varied during the tests. I rotated the order of variants for each image and reversed it on the following round. The [filter sweep](model/native/filter.csv) ran six rounds after 24 warm-up passes per variant. The [nine-way detector comparison](model/native/detector.csv) ran two rounds after six warm-ups. I kept every timed sample.

All recorded outputs matched a NumPy scan of the saved T4 detector outputs, including indices, class IDs, scores, coordinates and order. The checks cover candidate selection before NMS. They do not measure model accuracy. Timers exclude preprocessing, upload, binding setup, verification, NMS and video I/O. These results cannot predict video FPS.

My [earlier GTX 1060 replay](GTX1060.md) used a separate text encoder, a PCIe Gen3 ×1 link and a standalone C++ benchmark. Its median payload of 340 bytes included a count and 12 records. I would not use the timing difference between those runs to rank the GPUs.
