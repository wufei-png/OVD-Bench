# Reproduce the T4 experiments

## Docker

Use Linux x86-64, GNU Make, Git, Docker and NVIDIA Container Toolkit. The image is pinned to NVIDIA's public TensorRT 24.02 release. Accept NVIDIA's applicable container terms before pulling it. The tested card was a T4 with driver 570.133.07. Expose a single GPU and keep it idle during timing. Allow several GB for downloads and intermediates, plus Docker's image storage. A first run includes engine building and can take tens of minutes.

```sh
git clone --branch v1.12.0 https://github.com/wufei-png/yolo-world-candidate-filter.git
cd yolo-world-candidate-filter
make doctor
make demo
make reproduce
make regression PROMPTS=72
```

The Dockerfile supplies the GPU toolchain. The first container invocation installs uv 0.13.16 and the [Python dependencies](requirements.txt) into an isolated target under .work. Changing the dependency files changes that target. The scripts use a CPU build of PyTorch for export and the CUDA provider for inference. The [exclude file](excludes.txt) replaces the GUI OpenCV dependency with its headless build. Docker mounts the checkout at /work and writes outputs as the caller. Use GPU=1 or a GPU UUID to select another card. Use paths inside the checkout. If Docker's default DNS cannot reach PyPI or GitHub on a trusted Linux host, add `RUN_FLAGS="--network host"` to the make commands.

```sh
make demo BACKEND=ort16 ARGS="--images samples"
make demo BACKEND=trt16 ARGS="--images samples/a.jpg samples/b.jpg"
make demo PROMPTS="dog,cat,person"
```

Use JPEGs for a directory batch. The first example expects a samples directory you create. Outputs in .work/80/demo include annotated JPEGs and JSON with class names, zero-based COCO indices, scores and clipped xyxy coordinates on the source image. The default demo uses the first example image from COCO128 and the optimized FP32 detector. The precision options change decisions near the score cutoff.

## Native setup

Use CPython 3.10 on Linux x86-64 with CUDA 12.3, cuDNN 9, TensorRT 8.6.3 headers and libraries, g++, curl, nvcc and nvidia-smi. Put shared libraries on the loader path. Set CUDA_HOME and TRT_ROOT to SDK prefixes when using nonstandard locations. The container is the reference environment.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install uv==0.13.16
uv pip install --excludes excludes.txt -r requirements.txt
make doctor NATIVE=1
make demo NATIVE=1
make reproduce NATIVE=1
```

The native launcher expects nvidia-smi to list one GPU. Use Docker for isolation on a multi-GPU machine.

## Stages and restart

| Target | Work |
|---|---|
| doctor | Check the CUDA device, Python imports and build commands |
| fetch | Download and SHA-256 check the [official checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt) and [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip), join labels by filename and write dataset.json |
| export / compile | Export FP32 graphs or compile the class-specific kernel |
| batch-check | On the main branch, compile and [check batched CUDA filtering](BATCH.md) on synthetic inputs |
| build | Prepare mixed FP16 ONNX and build a TensorRT plan locally |
| verify | Check thresholds, ties, provider placement and CPU vs CUDA selection, then time the baseline paths. The main branch also replays grouped COCO128 outputs |
| benchmark / evaluate | Compare three detectors and evaluate predictions, or repeat evaluation from candidates.npz |
| pipeline | Time cached JPEG files through CPU NMS at 0, 2 and 4 workers |
| study | Compare six active prefixes of the same 80-class output, including controlled candidate densities |
| report | Regenerate plots, side-by-side images and Markdown from the measured files |
| reproduce | Run the complete 80-class workflow |
| rows | [Pinned prefix vs full readback vs mapped filtering](ROWS.md) through CPU NMS, plus a filter-only density sweep |
| regression PROMPTS=72 | Run the 72-class benchmark and compare to the public v1.4.0 source |

Results, converted models and binaries live in .work under a separate directory for each ordered vocabulary. Supply a count for the first K classes, or a comma-separated list of exact [COCO names](model/vocabulary.py). The exporter places their corresponding checkpoint embeddings in the requested order and zeroes unused rows. The decoder reads only those rows. The graph still has 80 slots. Both `study` and `rows` keep all 80 embeddings fixed and vary the downstream scan. They require the default vocabulary. Run `make rows` separately from `make reproduce`.

Repeat the same command after a failure. Downloads retry and verify hashes. Export, compilation, engine and tensor stages reuse files only when their configuration, source and output digests match. Use `ARGS=--force` to rebuild. Benchmark stages rerun so cached timings cannot pass as new measurements. Discard stale results after an interrupted run. Do not share .work across simultaneous writers. Rebuild engines on a new machine or after changing SDKs. Load only trusted plans.

Report generation needs latency.csv, stages.csv, quality.csv, throughput.csv, candidates.npz and the matching images. The prompt chart additionally needs study.csv. Agreement means the same location/class pairs after NMS. A difference example has a changed class histogram. The renderer considers only images with [source credits](model/native/credits.json) and omits a panel if no example qualifies.

The older [GTX 1060 instructions](HISTORICAL_REPLAY.md) use a separate encoder. They are not prerequisites for any release target.

## Environment provenance

The Docker build pins the public NVIDIA container digest. It contains the CUDA compiler, cuDNN and TensorRT SDK. Python packages install on the first run inside the container rather than during image construction. The checkout, including its hidden .work directory, is mounted read-write. Do not mount untrusted model plans or caches. The native route uses the same commands with NATIVE=1 and your own toolchain. GPU tests are not part of the GitHub CPU check.

The standalone versioned ONNX filter downloads from v1.1.0 use 72 classes. Do not apply them to the 80-class results. The new exporter writes v11.onnx for the selected class count in each run directory. Nothing under .work is uploaded by the scripts.
