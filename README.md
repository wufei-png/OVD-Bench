# YOLO-World and YOLOE with a runtime vocabulary

I compared YOLOv8s-worldv2 and YOLOE-v8s on the same T4. YOLOE was faster in 958 of 960 paired runs. YOLO-World scored higher on COCO val2017. On a frequency-stratified LVIS subset the order reversed.

Both detectors now accept text at runtime. Change the words or the number of classes without rebuilding the engine. For the original fixed COCO pipeline, use [the v1.5 report](FIXED.md) and [reproduction guide](REPRODUCE.md).

**Fixed COCO model, one active class.** Copying just the four box rows and one score row saved 1.010 ms over full CPU readback. Mapped GPU filtering led that smaller copy by only 0.137 ms through CPU NMS. At 80 classes its lead was 2.765 ms. [See the paired T4 results](ROWS.md) or run `make rows`.

## Run a detector

Use Linux x86-64, Docker with NVIDIA Container Toolkit, Git, Make and a CUDA GPU. The first run downloads the public detector, its text encoder, the tokenizer and COCO128. Allow several GB for the image, packages and weights. Use a single visible GPU.

```sh
git clone --branch v1.11.0 https://github.com/wufei-png/yolo-world-candidate-filter.git
cd yolo-world-candidate-filter
make open-demo ARGS='--model world --words "bowl,broccoli" --words "a plate of food"'
make open-demo ARGS='--model yoloe --words "bowl,broccoli" --words "a plate of food"'
```

Each command runs both vocabularies on one detector session. Find the annotated JPEGs and JSON in `.work/open/demo`. Add `BACKEND=ort16` for mixed precision or `BACKEND=trt16` to build an engine locally. The default is FP32.

[Setup and experiment commands](OPEN.md) · [T4 timings and deployment choices](RUNTIME.md) · [Prompt sensitivity and larger evaluations](EVALUATION.md)

## Which path would I use?

| Workload | Starting point |
|---|---|
| Changing vocabulary | Dynamic text input with K active rows. The output is [1,4+K,33600]. |
| Stable vocabulary | Try `make open-freeze` with your word list. Folding reduced median latency by 6–9% in the tested 5- and 80-class FP32 cases. |
| Tight latency budget | Compare TensorRT FP16 with FP32 on your data. Check scores near the threshold after building a new plan. |
| Existing fixed COCO80 app | Keep `make demo` and `make reproduce`. The dynamic experiments use a separate directory. |

**Why padding matters.** With one active YOLO-World prompt, zero padding changed post-NMS IDs on 26 of 128 images. Repeating the active embedding or excluding padding from all four attention maxima preserved the IDs on every image. [See the CPU ablation, box comparisons and reproduction steps](ATTENTION.md).

## What I measured

The earlier [fixed-slot sweep](FIXED.md#how-many-prompts-justify-gpu-filtering) varied only the decoder. The new sweep changes the detector's actual text and score dimensions. The measurements use 1, 5, 20, 40 and 80 classes. All runs use 1280 × 1280 input, batch one and a single GPU. They stop before NMS unless explicitly labeled otherwise.

![COCO128 latency for three backends](results/open/dynamic.png)

The chart shows the full 128-image sweep, with each model measured in a separate block. The [paired comparison](results/open/paired-summary.csv) alternates the models on the same inputs. Use the paired run to compare model speeds. The [evaluation report](EVALUATION.md) explains the accuracy tradeoff and why adding other words affected person detections.

The [pinned CPU readback comparison](ROWS.md) uses a fixed detector with all 80 classes. It includes no video benchmark. The [historical release](https://github.com/wufei-png/yolo-world-candidate-filter/tree/v1.5.0) remains available unchanged.

Code is distributed under [AGPL-3.0](LICENSE). See [usage limits](NOTICE.md) and the [source links](OPEN.md) for upstream terms. The repository does not redistribute model weights, text features, datasets or TensorRT plans.
