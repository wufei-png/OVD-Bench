# Reproduce the YOLO-World experiments

For the latest [three-backend benchmark](model/native/PRECISION.md), start with the raw model and CUDA filter. The guide covers local TensorRT engine building, FP16 conversion, box evaluation and the JPEG pipeline.

For the earlier **NVIDIA T4** FP32 results on the [front page](README.md), follow the [native CUDA and ONNX Runtime guide](model/native/README.md). It covers the official checkpoint, COCO128 image preparation, detector inference and the separate filter benchmark. For the cuDNN comparison, see [runtime settings](model/native/README.md#compare-runtime-settings). The [conversion guide](model/README.md) also shows how to use the ONNX filters on their own.

## Earlier GTX 1060 replay

The commands below reproduce the [original standalone C++ test](GTX1060.md). It used a separate text encoder and a PCIe Gen3 ×1 link. The T4 runs used the checkpoint's embedded prompts and a Gen3 ×16 link. The archived CSVs in the repository root belong to the GTX 1060 test.

## Start without weights, images or a model runtime

I ran this on Linux with a GTX 1060 6 GB driving the desktop, NVIDIA driver 535.183.01, CUDA 12.1 (nvcc 12.1.105), g++ 9.4.0 and an i7-8700. Choose the target architecture for your GPU in place of sm_61. The 128-image replay loads all the tensors into host memory, so allow about 1.4 GiB plus overhead.

```sh
nvcc -DACTIVE_CLASSES=72 -std=c++17 -O3 -arch=sm_61 -Xcompiler=-march=native replay.cu -o replay
./replay > my-density.csv
python3 stats.py
```

With no arguments, the benchmark tests eight synthetic candidate counts and writes the results to standard output. The command above saves them in my-density.csv.

The statistics script reads the archived density.csv and coco.csv next to it. It does not read my-density.csv. To summarize your own runs, copy the script to a separate directory and put both of your CSVs there under the names density.csv and coco.csv. Run Python without -O so the validation checks run.

## Replay your outputs

Pass one or more files of exactly 11,289,600 bytes each. Each file holds one contiguous little-endian FP32 tensor of shape [1,84,33600]. Rows 0–3 hold box coordinates and rows 4–75 hold active scores. The scan skips the final eight rows. Use file names without commas.

The executable first tests empty output, class ties, threshold boundaries, ignored slots and the last location. It rejects nonfinite values and files of the wrong length. A difference in counts or ordered 28-byte records stops the run. Discard any partial CSV if the process fails.

```sh
./replay raw/*.bin > my-coco.csv
PROMPTS=72 python3 check.py my-coco.csv raw
(cd raw && sha256sum -c ../outputs.sha256)
```

The first command works with any number of compatible tensors. The next two commands apply to the full COCO128 run. The Python checker uses NumPy to verify counts for 128 images and 1,280 rows. The hashes identify the exact input tensors for this replay. Model exports, CPUs and library versions can affect those hashes.

## Optional image preparation

The local image run used Python 3.10.0, numpy 1.24.4, Pillow 11.3.0, onnxruntime 1.17.1 CPU, ftfy 6.1.2 and regex 2023.12.25. Use [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) and the [OpenAI CLIP tokenizer](https://github.com/openai/CLIP/tree/main/clip) under their respective terms. Put simple_tokenizer.py and bpe_simple_vocab_16e6.txt.gz next to prepare.py. The script uses 72 literal category names, no templates, RGB centered letterbox, bilinear interpolation and 114 padding.

For the image run, supply two compatible ONNX exports. My YOLOv8s-worldv2 detector took images [1,3,1280,1280] and text_features [1,80,512] and returned output0. The preparation script expects a text encoder that takes int32 input_ids [72,77] and, if present, int64 eot_positions [72]. It reads text_embeds [72,512] and pads the last eight feature rows with zeros.

The repository omits the ONNX exports and raw tensors. You can run the synthetic benchmark without them. Regenerating the same image tensors requires matching exports and preprocessing. Timing will vary even on identical inputs.

```sh
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o coco128.zip
PROMPTS=72 python3 prepare.py detector.onnx text.onnx coco128.zip raw
```

| Input | SHA-256 |
|---|---|
| coco128.zip | 61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e |
| simple_tokenizer.py | d1b09f10ed3d1e2c343619cb98cbfacb92363dd8607526a43aa7fe2d60d15bad |
| bpe_simple_vocab_16e6.txt.gz | 924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a |
| detector.onnx | e4291b91c9bbbab715fe384e4a7415425ace583d3f45d7fba41fc5b436af5dfd |
| text.onnx | bcfd29f91dec409a050a04e560a4c9068a721246697be4cf2b0f45b677ff022b |
