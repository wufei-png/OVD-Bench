# Export the official COCO detector

The [Make targets](../REPRODUCE.md) do the conversion for you. If you want to run the exporter directly, start in the repository root with Python 3.10 and the [release environment](../REPRODUCE.md#native-setup).

```sh
make fetch NATIVE=1
cd model
python export.py ../.work/yolov8s-worldv2.pt --raw
python export.py ../.work/yolov8s-worldv2.pt --cpu
python filter_head.py
python filter_head.py --cpu
python verify.py candidate-filter-80.onnx
python verify.py candidate-filter-80-cpu.onnx
python verify.py yolov8s-worldv2-coco80-1280-compact.onnx ../.work/80/images/000000000009.jpg --raw-model yolov8s-worldv2-coco80-1280-raw.onnx
```

The exporter checks the [official checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt) digest before loading it. The default vocabulary is all 80 COCO classes. To reproduce a prefix or a selection, set PROMPTS in the environment for **every** command, including verification. The manual exporter names files by count, so run different lists of the same length in separate directories. The Make workflow isolates them automatically.

| Output | Intended use |
|---|---|
| raw.onnx | Full predictions for the native [CUDA filter](native/README.md) or [precision experiments](native/PRECISION.md) |
| full-v11.onnx | Detector plus standard ONNX filter, with dynamic candidate count |
| v11.onnx | Standalone ONNX filter without weights |
| squeeze.onnx | Standalone CPU variant with ReduceMax |

These are the names in the Make output directory. The manual converter names detector files yolov8s-worldv2-coco80-1280 with a -raw, -compact or -compact-cpu suffix. The standalone exporter uses candidate-filter-80 with an optional -cpu suffix. The [v1.1 downloads](https://github.com/wufei-png/yolo-world-candidate-filter/releases/tag/v1.1.0) are only for the earlier 72-class experiment.

## Interfaces

The detector takes one RGB FP32 image in [1,3,1280,1280] format, scaled to [0,1] with centered letterboxing and padding value 114 before scaling. The raw tensor is FP32 [1,84,33600]. Its first four rows encode center-format boxes and the remaining 80 rows hold class scores. The filter checks the active prefix. A custom list changes the ordering of the embedded features at export time. It does not accept new text at inference time.

For each location the filter takes the first maximum among active classes, keeps scores ≥ 0.15 and returns rows in ascending location order. The output is FP32 [N,7], including [0,7] for no candidates. The fields are location, zero-based local class index, score, center x, center y, width and height in padded input pixels. See dataset.json for the corresponding COCO indices. The combined graph stops before NMS. The high-level demo runs NMS and maps its JSON boxes back to source coordinates.

Passing a NumPy output to a second session already moves predictions to the CPU. Use the combined graph or [ONNX Runtime I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html) to keep the raw tensor on the GPU. See the [historical measurements](results/README.md) for the GPU MaxPool and CPU ReduceMax tradeoff.

The [Ultralytics license terms](https://www.ultralytics.com/license) apply to the upstream model. See [LICENSE](LICENSE) for the converter.
