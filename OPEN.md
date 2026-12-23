# Switching text prompts at runtime

Start with the [Docker prerequisites](REPRODUCE.md). The open commands keep their own artifacts under .work/open. They leave the fixed COCO80 workflow available. The first run downloads the official detector, text encoder, tokenizer and COCO128. Start with one image, then change both the words and the class count on the same session.

```sh
make open-demo ARGS='--model world --words "bowl,broccoli" --words "green vegetable"'
make open-demo ARGS='--model yoloe --words "bowl,broccoli" --words "green vegetable"'
make open-demo BACKEND=ort16 ARGS='--model world --words "person,delivery truck" --images samples/street.jpg'
make open-demo BACKEND=trt16 ARGS='--model yoloe --words "person" --words "person,bicycle,car"'
```

The first two commands use the default image. Supply your own file for the street example. The demo writes images and JSON under .work/open/demo, grouped by model and backend. Each invocation reuses the same output filenames. Use distinct, comma-separated phrases. Do not pass the fixed COCO selector PROMPTS to this workflow. Text beyond the encoder context fails explicitly. A new phrase is a query, not a guarantee of a useful detection.

The demo takes images [1,3,1280,1280] and text [1,K,512]. The supported range is 1–80. Its raw output is [1,4+K,33600]. The mapped CUDA kernel reads K rows and returns ordered candidates for CPU NMS. The demo accepts any K in the range without rebuilding the model. The evaluation grid uses 1, 5, 20, 40 and 80.

YOLO-World uses CLIP ViT-B/32. YOLOE uses MobileCLIP-B(LT) and applies the model's own text adapter inside the graph. The cache keys include the encoder digest and exact phrase. Encoded rows stay in memory and on disk. The active ordered set stays on the GPU until it changes. Reordering cached words avoids text encoding but does require a new feature upload. A different K also changes the output allocation. The demo uses a single GPU and one image at a time.

After `make open-padding`, follow the [attention experiment](ATTENTION.md#reproduce) to trace YOLO-World on the CPU using the exported graph and cached embeddings.

## Experiments

```sh
make open-check
make open-ort
make open-bench
make open-deploy
make open-pair
make open-padding
make open-padding-precision
make open-batch
make open-freeze ARGS='--model world --words "bowl,a red backpack,broccoli"'
make open-profiles
make open-rebuilds
make open-sensitivity
make open-eval BACKEND=trt16
```

- open-check compares dynamic outputs with exact static shapes, permuted text and folded heads on one image. It checks YOLOE detection channels against the original segmentation model on COCO128.
- open-ort runs FP32 and mixed FP16. open-bench adds a local TensorRT engine with min/opt/max K of 1/5/80.
- open-deploy compares the dynamic model to exact-K, zero-padded 80-slot and fixed-vocabulary exports. The frozen and folded cases use K of 5 and 80.
- open-pair alternates the two detectors on each shared input. open-padding holds the vocabulary fixed while comparing zero and repeated rows with exact-length input.
- open-padding-precision compares [padding and attention masks](PADDING.md) across three backends. It keeps the same dynamic detector for exact K, zero and repeat.
- open-batch exports a [dynamic image batch](BATCH_INFERENCE.md) with 80 shared embeddings. It times both ordered candidates and the complete batch through CPU NMS.
- open-freeze exports frozen.onnx, folded.onnx and labels.json under .work/open/fixed. The two graphs take images alone. Changing the vocabulary requires a new export.
- open-profiles compares two TensorRT optimization targets (5 and 80) over the same 1–80 range. Build each engine on its target device.
- open-rebuilds makes [three independent builds per configuration](REBUILDS.md) for both optima and two static World controls. It always builds 18 new TensorRT plans. Each run gets a new `.work/open/rebuilds-<timestamp>/` directory.
- open-sensitivity keeps person in every set and separates raw scores from the single-label decision.
- open-eval downloads COCO val2017 and LVIS annotations. It evaluates the full COCO validation split and a restricted LVIS vocabulary on overlapping images. Files from another backend use the same evaluation filenames, so save them before switching.

The Docker workflow installs optional packages under .work/open/extra. For a native environment, install ftfy 6.3.1, wcwidth 0.2.13, regex 2024.11.6, tqdm 4.67.1 and lvis 0.5.3 in addition to the base dependencies. TensorRT runs also need its Python bindings. Verify the upstream terms for [Ultralytics](https://www.ultralytics.com/license), [CLIP](https://github.com/openai/CLIP), [MobileCLIP](https://github.com/apple/ml-mobileclip), [COCO](https://cocodataset.org/) and [LVIS](https://www.lvisdataset.org/). No models, text vectors, datasets or engines are distributed here.

## Files and timing boundaries

Run commands from the root of the checkout. For example, add GPU=1 to select the second GPU. For Linux hosts with Docker DNS failures, the [installation notes](REPRODUCE.md) describe the host network option. The public downloads are SHA-256 checked. Downloads and converted artifacts are cached locally. Pass --force inside ARGS to rebuild model artifacts. The data directories and TensorRT plans are machine-local. Do not publish them with benchmark results.

The ONNX input is an ordered sequence of normalized text embeddings. For COCO runs, the labels come from [the shared list](model/vocabulary.py). A custom prompt set uses the provided order. To emulate a fixed 80-slot request, add --pad zero or --pad repeat inside ARGS. The latter repeats the first embedding in inactive slots. The filter reads only the requested prefix. Neither padding option changes the fixed COCO workflow from v1.5.

The benchmark writes CSVs and NumPy arrays under .work/open. From that directory run `python3 ../../tools/open_results.py` to rebuild the original summaries and precision plot. The padding and batch studies use [study_report.py](model/native/study_report.py) and separate `padding/` and `batch/` directories. The [build comparison](model/native/rebuild_report.py) reads one complete run at a time. The stream of text features, image upload, shape binding, warm-ups, CPU reference checks and NMS are outside the detector timer. The GPU filter, record transfer and CPU restoration of location order are inside. For the dataset evaluation, predictions are converted from the padded image back to the original coordinates before scoring.

## Tested scope

I used the same NVIDIA base image and public Python packages as v1.5. On the T4 I ran the benchmark scripts in an isolated container with locally exported graphs, then tested the public command line from a separate checkout with a cache of the public assets. The original [fresh environment verification](VERIFICATION.md) covers the fixed COCO workflow only. The new large-data measurements used COCO and LVIS archives downloaded from their public hosts. The individual stages were exercised separately. A fresh end-to-end run of every open command with empty caches has not been timed.

The open study uses the two S checkpoints. YOLOE starts from the segmentation checkpoint and drops its mask outputs. It keeps the original loaded detection layers. This depends on the head layout in Ultralytics 8.4.23. The local exporter checks the head type before converting. The static file names encode the class count. A frozen head also depends on word order, so the single-vocabulary export uses a separate directory for each model and ordered list.

For a short demo, the first invocation loads the encoder and creates the detector. Use repeated --words in the same process to observe reuse. For lower-precision deployments keep the same class list and compare the per-image outputs before selecting a profile. The benchmark uses HEURISTIC without CUDA Graph replay for the dynamic ORT sessions. Earlier static timings include other graph options and are not a direct baseline.
