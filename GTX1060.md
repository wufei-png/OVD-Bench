# How GPU filtering cut the median YOLO-World output transfer from 10.77 MiB to 340 bytes on COCO128

I wanted to keep non-maximum suppression (NMS) on the CPU. Did I need to copy all 33,600 predictions back from the GPU first?

I compared copying the full tensor with filtering on the GPU for all 128 images in COCO128. I used YOLOv8s-worldv2 at 1280 × 1280 with 72 active prompts. At a score threshold of 0.15, the median candidate count was 12. Returning those 12 records and a count took 340 bytes. Both paths gave me the same candidates in the same order on every image.

## Try it

[Run the CUDA benchmark](REPRODUCE.md) to test the two paths below. To use the filter in ONNX Runtime, [convert the official checkpoint locally](model/README.md) or [download the filter alone](https://github.com/wufei-png/yolo-world-candidate-filter/releases/tag/v1.1.0). The ONNX version uses standard operators. Its local conversion uses embedded prompts and produced a different median of 32.5 candidates. The timings below come from the standalone CUDA benchmark. See the [ONNX Runtime measurements](model/results/README.md) for v1.0.0 vs v1.1.0 on CPU and CUDA.

## What the CPU receives

The FP32 output has shape [1,84,33600]. Each location has four box coordinates and 80 class scores. I used the first 72 COCO class names and ignored the last eight scores. Both paths keep at most one class per location. The highest score must be at least 0.15, and ties go to the first class.

The CPU reference copies all 11,289,600 bytes into pinned host memory and scans one contiguous class row at a time. The CUDA kernel assigns one thread per location. Each thread finds the highest active score and uses an atomic counter to reserve a slot if the candidate qualifies.

The count takes four bytes. Each candidate takes 28 bytes for its location index, class ID, score and four coordinates. So 12 candidates cost 4 + 12 × 28 = 340 bytes, excluding PCIe protocol overhead.

I kept the location index because GPU threads can append candidates in any order. Sorting by that index on the CPU restores the reference order, which matters if a later stable sort encounters equal scores.

| Across 128 images | Min | Median | P95 | Max |
|---|---:|---:|---:|---:|
| Candidates | 0 | 12 | 63 | 97 |
| Bytes returned after filtering | 4 | 340 | 1,768 | 2,720 |

## Why the link matters

My desktop GTX 1060 ran at PCIe Gen3 ×1 under load. The CPU path took a median of 14,410 µs. The median for the full copy alone was 13,724 µs. I would measure that copy first on any other machine, especially one with a wider link.

| Host wall time in µs | Median | P95 | Max |
|---|---:|---:|---:|
| A · full copy and CPU scan | 14,410 | 14,563 | 14,971 |
| Full copy alone, included in A | 13,724 | 13,819 | 14,016 |
| B · GPU scan, readback and CPU sort | 85 | 100 | 1,572 |

I generated the tensors offline with ONNX Runtime on the CPU. For each pair, I uploaded the same tensor once and waited for the upload to finish before starting either timer. Both paths reused their buffers. I stopped each timer when the CPU had the ordered candidates.

Path B includes resetting the counter, launching the kernel, reading the count, copying any candidates into ordinary host memory and sorting them on the CPU. The timings exclude allocation, upload, preprocessing, inference, NMS, correctness checks and video I/O. They cannot predict video throughput.

After 32 warm-up pairs, I replayed each image ten times, five with A first and five with B first. I pooled all 1,280 pairs and used nearest-rank P95. The GPU path took a median of 88 µs when it ran second and 83 µs when it ran first. I kept all samples, including the 1,572 µs maximum. The GPU also drove the display, but I do not know what caused that spike.

## How candidate count affects timing

I built synthetic tensors with eight different candidate counts. Here are five of them, with the median time over ten pairs for each. When all 33,600 locations qualify, path B returns 940,804 bytes and takes 2,043 µs. I timed the whole path, so I cannot separate the cost of copying the records from the cost of sorting them.

| Candidates | A (µs) | B (µs) |
|---:|---:|---:|
| 0 | 14,307 | 84 |
| 128 | 14,325 | 92 |
| 2,048 | 14,359 | 221 |
| 8,192 | 14,376 | 591 |
| 33,600 | 14,504 | 2,043 |

## Scope and prior work

The ordered candidate records matched byte for byte in all 1,280 pairs. I also checked the counts independently with NumPy. Synthetic cases covered empty and full outputs, class ties, scores immediately below, at and above 0.15, ignored slots and the last location.

These checks cover the tested finite FP32 tensors, one image at a time. I did not measure detection accuracy or test other shapes, multi-label decoding or the boxes after NMS.

[ONNX Runtime I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html) can keep detector outputs on the GPU in a live pipeline. The [YOLO-World deployment options](https://github.com/AILab-CVC/YOLO-World/blob/master/docs/deploy.md) include exporting a model with NMS. I only compared the two ways of getting candidates back to the CPU here. I did not benchmark fused NMS.

[Run the experiment](REPRODUCE.md) · [CUDA source](replay.cu) · [Image measurements](coco.csv) · [Density sweep](density.csv) · [Statistics](stats.py)
