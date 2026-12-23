# Checking batched candidate selection

Can eight images share a CUDA launch and still give the same detections as eight independent scans? The [mapped filter](model/native/filter.cu) gives each image its own counter, output space and sort. Location IDs start at zero in every image. Apply CPU NMS separately, even when two images have identical boxes.

This check starts with raw predictions. For one detector invocation with multiple images see [batched inference](BATCH_INFERENCE.md). The [JPEG pipeline](FIXED.md) overlaps CPU work with one single-image inference at a time.

## Reproduce

Use the [GPU setup](REPRODUCE.md) with a checkout containing `model/native/batch_check.py`. The v1.12.0 tag predates this check.

```sh
make batch-check
```

This compiles the filter and checks synthetic inputs without downloading weights or images. Docker still installs the Python environment. With Python 3.10, NumPy, ONNX Runtime GPU, its CUDA and cuDNN libraries, `nvcc` and one visible GPU, use `make batch-check NATIVE=1`.

For real inputs, `make verify PROMPTS=72` also groups the saved COCO128 outputs in filename order, eight at a time. `make verify` uses all 80 classes. To replay existing 72-class outputs with a native installation, run from the repository root.

```sh
export PYTHONPATH="$PWD/model:$PWD/model/native"
make batch-check NATIVE=1 PROMPTS=72
(cd .work/72 && PROMPTS=72 python3 ../../model/native/batch_check.py --raw raw)
```

Each `.bin` holds one finite FP32 `[1,84,33600]` prediction. Use the same ordered vocabulary that produced the files. The last batch may be short.

## What the check catches

The [fixture](model/native/batch_check.py) puts four different outputs side by side and mirrors their scores in the next four images. Box centers identify the image. All boxes in an image coincide. With seven active classes the first four results are

| Image index | Input | Candidates | Kept `(location, class)` in NMS order |
|---:|---|---:|---|
| 0 | One score just below the cutoff, a tie at the cutoff and a higher score at the last location | 2 | `(33599, 6)`, `(1, 0)` |
| 1 | No active score qualifies | 0 | Empty |
| 2 | Every location qualifies for the last active class | 33,600 | `(0, 6)` |
| 3 | Three equal scores for the first class | 3 | `(0, 0)` |

The last two images exercise stable tie breaking after atomic appends. The first image keeps both boxes because they have different classes. With one active class only the higher score survives. In padded inputs every inactive score is 1. Reading those rows or using the active count as the image stride breaks the comparison.

The check cycles batch sizes 8, 1, 4, 3, 2, 7, 5, 6 on one workspace. It tests 1, 7, 72 and 80 active rows at cutoffs 0.05, 0.15 and 0.5. Each prefix runs with exactly that many rows and again with 80 slots, counting the 80-row case once. That gives 168 batches. All seven fields must equal the [NumPy scan](model/verify.py) in order, before and after [class-aware NMS](model/native/postprocess.py) at IoU 0.45.

All 168 passed on a GTX 1060 6 GB with both the 72- and 80-class builds and on the T4 with the 80-class build. Compute Sanitizer memcheck reported zero errors for the 80-class GTX 1060 run.

## Earlier four-image check

On a GTX 1060 6 GB with driver 535.183.01 and CUDA 12.1, both the 72- and 80-class builds passed all 84 batches. Compute Sanitizer memcheck reported zero errors on the 80-class synthetic run. The 72-class build also matched on 128 COCO128 images in 32 batches.

For that replay I regenerated the predictions one image at a time on CPU with ONNX Runtime 1.17.1 and the [72-class checkpoint export](HISTORY.md) (raw ONNX SHA-256 `cbbbfd1932518dffdbf3aba2afbcb7a800ead7f75ef5feb54670bcf0a3347870`). I uploaded them with ONNX Runtime GPU 1.20.2 and used NumPy 1.26.4. Both sides used the same predictions. This establishes filter agreement.

## Use an existing device output

Pass a synchronized, contiguous, finite FP32 CUDA `OrtValue` of shape `[B,4+C,33600]` on device 0. The [Python wrapper](model/native/path_b.py) accepts `1 ≤ B ≤ 8`, `1 ≤ active ≤ C ≤ 80` and a common inclusive cutoff in `[0,1]`. The kernel reads only the first `active` scores. Skipping rows here cannot undo a [padding effect inside the detector](ATTENTION.md).

```python
from path_b import Filter
from postprocess import nms

with Filter() as workspace:
    candidates = workspace.select_batch(output, active=7, threshold=0.15)
    detections = [nms(rows) for rows in candidates]
```

Keep the producer and its output alive through the call. Use one workspace per caller. The candidate arrays borrow mapped memory until the next call or close. Copy them before queueing them for another worker. Use each image's own vocabulary mapping and letterbox transform when returning detections.

The first batch call reserves `8 × 33,600 × 28 = 7,526,400` bytes of mapped host memory and eight device counters. The logical result size is `4 × B + 28 × total candidates` bytes. The single-image entry points allocate no batch buffers. See [deployment checks](DECISIONS.md#5-measure-concurrency-and-stream-capacity) before comparing worker pools.
