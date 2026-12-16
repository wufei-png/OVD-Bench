# Add candidate filtering to YOLOv8s-worldv2

For FP16, TensorRT and overlapped JPEG processing on a T4, follow the [precision and pipeline guide](native/PRECISION.md). It uses the raw detector export from the steps below.

For the FP32 T4 benchmark, use the [native CUDA guide](native/README.md). Its [cuDNN and CUDA Graph options](native/README.md#choose-a-detector-configuration) run the raw detector and the mapped filter. They require no change to the weights.

The [ONNX release](https://github.com/wufei-png/yolo-world-candidate-filter/releases/tag/v1.1.0) contains two ONNX filters and their checksums. Neither includes detector weights. If you want a detector that takes an image and returns candidates, use the local conversion below. The script downloads nothing from this project at runtime.

Choose the graph for your inference provider. The examples below use the default graph. It also runs on CPU for a quick check.

| Target | Standalone filter | Local conversion |
|---|---|---|
| CUDA | candidate-filter-72.onnx | python export.py yolov8s-worldv2.pt --raw |
| CPU | candidate-filter-72-cpu.onnx | python export.py yolov8s-worldv2.pt --raw --cpu |

The CPU option writes yolov8s-worldv2-coco72-1280-compact-cpu.onnx. Substitute that filename in the image examples for CPU inference. The default graph uses MaxPool, which was slower on my CPU. See the [paired measurements and CSVs](results/README.md).

## Convert the official checkpoint

Run these commands from a Linux shell with Python 3.12. The export runs on CPU. I used Python 3.12.11 and the package versions below. Allow room for the Python dependencies, the checkpoint and two ONNX files of about 50 MiB each.

```sh
git clone --branch v1.4.0 https://github.com/wufei-png/yolo-world-candidate-filter.git
cd yolo-world-candidate-filter/model
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ultralytics==8.4.23 onnx==1.23.0 onnxruntime==1.30.0 numpy==2.4.3
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt -o yolov8s-worldv2.pt
python export.py yolov8s-worldv2.pt --raw
```

The converter verifies the [official checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt) SHA-256 before loading it. It fixes the vocabulary to the first 72 embedded COCO prompts, zeros the remaining eight feature rows and exports at opset 17. There is no retraining. This version takes an image alone. It does not accept new text prompts at runtime.

Use yolov8s-worldv2-coco72-1280-compact.onnx in your application. The optional --raw flag also writes yolov8s-worldv2-coco72-1280-raw.onnx for comparison. Both use the same prompt features. The [Ultralytics license terms](https://www.ultralytics.com/license) apply to the upstream model. See [LICENSE](LICENSE) for the AGPL-3.0 text for the converter.

## Try an image

The following example uses one image from [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/). Run it in the same directory. The verifier compares every ordered candidate against a NumPy scan of the raw detector output.

```sh
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o coco128.zip
unzip -jo coco128.zip '*.jpg' -d images
python verify.py yolov8s-worldv2-coco72-1280-compact.onnx images/000000000009.jpg --raw-model yolov8s-worldv2-coco72-1280-raw.onnx
```

For all 128 images, replace the image name with `images/*.jpg`. To run just the compact detector, use the following example.

```sh
python - <<'PY'
import json
from verify import preprocess, session
s = session("yolov8s-worldv2-coco72-1280-compact.onnx", cuda=False)
labels = json.loads(s.get_modelmeta().custom_metadata_map["labels"])
x = preprocess("images/000000000009.jpg")
rows = s.run(["candidates"], {"images": x})[0]
for index, label, score, cx, cy, w, h in rows[:5]:
    print(int(index), labels[int(label)], float(score), cx, cy, w, h)
PY
```

The input is a single RGB FP32 image, [1,3,1280,1280], scaled to [0,1] with centered letterboxing. Each output row contains the original location index, class ID, score, center x, center y, width and height. All seven fields are FP32. Indices and class IDs are zero-based. Coordinates refer to the padded input. The result can have shape [0,7]. Apply your own NMS and undo the padding and scale before drawing boxes on the source image.

## Use only the filter

If you already have a compatible raw output, you can skip the detector export. From the model directory, the smoke test only needs NumPy and ONNX Runtime.

```sh
base=https://github.com/wufei-png/yolo-world-candidate-filter/releases/download/v1.1.0
curl -fLO "$base/candidate-filter-72.onnx"
curl -fLO "$base/candidate-filter-72-cpu.onnx"
curl -fLO "$base/SHA256SUMS"
sha256sum -c SHA256SUMS
python verify.py candidate-filter-72.onnx
python verify.py candidate-filter-72-cpu.onnx
```

Pass raw .bin paths after the ONNX file to check your own tensors. To build the filter from source with the export dependencies installed, run `python filter_head.py` for CUDA or `python filter_head.py --cpu` for CPU. The detector converter uses the same CandidateFilter class directly.

The input named output0 must be finite FP32 [1,84,33600], with four center-format coordinates and 80 class scores per location. The filter takes the maximum of the first 72 scores, keeps scores at or above 0.15 and resolves ties in favor of the lowest class ID. It returns candidates in location order. The ONNX output has shape [N,7], so the row count comes from the shape. The CUDA benchmark transfers a separate four-byte count.

For GPU use, keep the raw tensor on the device. Passing a NumPy array between two sessions already incurs a host transfer. Use the combined export or [I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html). Install a compatible GPU build of ONNX Runtime in place of the CPU package and add --cuda to verify.py. The verifier selects the DEFAULT cuDNN convolution algorithm search mode for both sessions. Other algorithms can introduce small rounding differences across independent detector runs.

## What I checked

- The default standalone graph matched NumPy on all 128 original tensors plus empty, threshold/tie and full cases with ONNX Runtime 1.30.0 CPU and 1.17.1 CUDA.
- The CPU variant passed the same standalone checks on CPU. I checked five images with its combined detector on CPU.
- On a T4 with a Gen3 ×16 link the compact detector and native CUDA path both matched the NumPy reference on all 128 COCO128 images. See the [T4 measurements](../README.md) for the paired runs.
- The locally converted default compact detector matched a NumPy scan of the locally converted raw detector on all 128 COCO128 images with the CUDA provider on a GTX 1060. I also checked five images on CPU. The comparison includes indices, IDs, scores and coordinates before NMS.
- The official checkpoint's embedded prompts gave a median of 32.5 candidates over 128 images. The [original replay](../GTX1060.md) used a separate text encoder and had a median of 12. The two sets of inputs differ. The replay's 340 bytes and latency measurements describe the C++/CUDA implementation alone.

In ONNX Runtime 1.17.1 my first graph ran ArgMax on the CPU, copying the 72 × 33,600 scores to the host. The current graph gathers only qualifying columns, gives higher priority to earlier classes on ties and reduces those priorities. A profile of the standalone filter placed all 25 executed nodes on CUDA on this machine. Check placement on your own runtime. On the T4, the [standalone filter sweep](native/filter.csv) measured 0.534 ms for the ONNX v1.1 graph and 0.084 ms for the mapped CUDA kernel at the median. Those numbers exclude the detector.
