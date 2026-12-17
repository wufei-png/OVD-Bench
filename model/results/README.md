# ONNX Runtime on a GTX 1060

These are the original v1.0.0 and v1.1.0 measurements. See the [T4 comparison](../../HISTORY.md) for the native CUDA path and the combined ONNX graph.

The standalone filter took about half as long in v1.1.0. With YOLOv8s-worldv2 inference included, the median saving was about half a millisecond per image. The detector still accounts for most of the time.

| Timed region | Pairs | v1.0.0 median | v1.1.0 median | Median change | P95, old → new |
|---|---:|---:|---:|---:|---:|
| [Filter](filter.csv) | 1,280 | 0.907 ms | 0.447 ms | −50.74% | 0.969 → 0.512 ms |
| [Detector plus filter](detector.csv) | 256 | 67.508 ms | 66.989 ms | −0.77% | 67.997 → 67.451 ms |

I used ONNX Runtime 1.17.1 with the CUDA provider on a desktop GTX 1060 6 GB (PCIe Gen3 ×1 under load). A is v1.0.0 and B is v1.1.0. Each pair shares one GPU input. The timer covers the Python I/O binding run through output synchronization with the ordered candidates on the CPU. It excludes file access, preprocessing, upload, binding setup, NumPy checks, NMS and video I/O. I kept all samples and used nearest-rank P95. Percentages compare the unrounded medians. These measurements are specific to this runtime and hardware.

- **Filter**. I used the 128 [original tensors](../../outputs.sha256) from a separate text encoder. After 32 warm-up pairs, each input ran ten times, five in each order. B was faster in 1,278 pairs. Running order mattered. The median fell by 54.1% with A first and by 44.9% with B first. Both versions matched a NumPy reference on every run.
- **Detector plus filter**. I used the official checkpoint's embedded prompts and all 128 COCO128 images. After ten warm-up pairs, each image ran twice with the order reversed. B was faster in 247 pairs. Both versions returned identical ordered records in all 256 pairs. The prompt features differ from the filter test, so subtracting the two rows would give a misleading estimate of inference time.

## What changed

The original prototype ran ArgMax on the CPU and transferred 72 × 33,600 FP32 scores (9,676,800 bytes) back to the host. v1.0.0 had already removed that transfer. It resolves ties on the GPU by giving the first matching class the highest priority.

v1.1.0 keeps that rule. Squeeze removes the single batch dimension in place of a Gather over the whole input. A 72 × 1 MaxPool then computes the maximum across the active classes at each location without pooling across neighboring boxes. The score threshold, output order and [N,7] format are unchanged.

I also isolated the first change. With Squeeze alone the median dropped from 0.917 to 0.752 ms in [512 pairs](squeeze.csv). The [earlier prototype vs v1.0.0](old.csv) took 13.898 vs 0.914 ms in 256 pairs on this narrow PCIe link. Those are separate comparisons. A profile of the v1.1.0 standalone graph placed all 25 executed nodes on CUDA, including MaxPool.

## CPU inference

MaxPool was slower on my i7-8700 with ONNX Runtime 1.30.0 and four intra-op threads. I ran two separate filter comparisons on the same 128 tensors, with 16 warm-up pairs and four rounds each. The [CUDA-oriented graph on CPU](cpu-pool.csv) increased the median from 2.222 to 7.240 ms. The [CPU variant](cpu.csv) uses Squeeze with ReduceMax and brought the median down from 2.241 to 1.509 ms (32.7%). Both comparisons start from v1.0.0. I did not time the full detector on CPU.

## Repeating the comparison

Run these commands from the model directory. Install ONNX Runtime with CUDA support for the GPU runs. The input files for the filter test are described in [the replay instructions](../../HISTORICAL_REPLAY.md). To compare detectors, use the [conversion steps](../README.md) with --raw on each tag and save the compact files as old-detector.onnx and new-detector.onnx. The detector test uses COCO128 JPEGs directly.

```sh
base=https://github.com/wufei-png/yolo-world-candidate-filter/releases/download
curl -fL "$base/v1.0.0/candidate-filter-72.onnx" -o old.onnx
curl -fL "$base/v1.1.0/candidate-filter-72.onnx" -o new.onnx
python benchmark.py old.onnx new.onnx raw/*.bin > filter-run.csv
python benchmark.py --images --rounds 2 --warmup 10 old-detector.onnx new-detector.onnx images/*.jpg > detector-run.csv
```

For the CPU test, download candidate-filter-72-cpu.onnx from v1.1.0 and run the following command.

```sh
python benchmark.py --cpu --warmup 16 --rounds 4 old.onnx candidate-filter-72-cpu.onnx raw/*.bin > cpu-run.csv
```

The script checks each pair before recording its timing. Use a completed run for statistics.
