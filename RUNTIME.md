# How much does vocabulary size cost on a T4?

If I have only five prompts, should I pad them to 80, build a five-class engine or let the model take five embeddings at runtime? I tried all three with YOLOv8s-worldv2 and YOLOE-v8s.

The biggest surprise was a change in detections. With YOLO-World, padding a single embedding with zeros sometimes changed the winning boxes, even though the decoder ignored every padded score. That makes padding a model behavior question as well as a performance question.

[Try it locally](OPEN.md) · [Vocabulary sensitivity and dataset results](EVALUATION.md) · [Earlier fixed-slot study](FIXED.md) · [Pinned readback comparison](ROWS.md)

## What actually changes

In the [v1.5 study](https://github.com/wufei-png/yolo-world-candidate-filter/tree/v1.5.0) the detector always computed 80 class scores. I varied how many of those rows the downstream filter scanned. Here one detector graph per model accepts text of shape [1,K,512] and produces [1,4+K,33600]. Changing K changes the detector's classification work. The CUDA filter consumes that shape directly. Both models still process the full 1280 × 1280 image.

At K=1 the FP32 output occupies 0.64 MiB on the GPU. At K=80 it occupies 10.77 MiB. We already filter on the GPU, so neither path copies the full tensor to the host. Only qualifying records and a four-byte count come back. A 94% reduction in tensor size does not predict the reduction in detector time.

## Two small detectors

I used the official [YOLO-World S v2](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt) and [YOLOE v8 S](https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-v8s-seg.pt) checkpoints. Both are S variants with the same image size. Their architectures, parameter counts and text encoders differ. I ran the detection branch of YOLOE, skipping the mask head. I checked its [raw detection channels](results/open/mask-check.csv) against the original segmentation model on CPU on all 128 images with 80 prompts. The detections matched exactly.

I used the first K names in [COCO order](model/vocabulary.py), without templates. CLIP ViT-B/32 encoded the words for YOLO-World. MobileCLIP-B(LT) encoded them for YOLOE, followed by YOLOE's own text adapter. The prompt order is the class order. For both models I kept the first maximum per location at scores ≥ 0.15.

### Median latency in milliseconds

| K | World FP32 | World FP16 | World TRT | YOLOE FP32 | YOLOE FP16 | YOLOE TRT |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 33.37 | 18.15 | 9.62 | 31.74 | 17.27 | 8.76 |
| 5 | 34.56 | 19.73 | 9.67 | 31.86 | 17.86 | 8.75 |
| 20 | 34.98 | 19.65 | 9.93 | 31.79 | 17.29 | 8.78 |
| 40 | 36.10 | 20.87 | 10.36 | 39.14 | 20.65 | 10.98 |
| 80 | 38.21 | 21.97 | 11.10 | 34.98 | 19.64 | 10.91 |

![Latency by runtime class count](results/open/dynamic.png)

FP32 and mixed FP16 use ONNX Runtime CUDA with HEURISTIC. TRT uses TensorRT with FP16 enabled, one engine per model and a profile of 1/5/80. I ran each backend twice per image on all 128 COCO128 images after 12 warm-ups per setting. I rotated backend order and reversed it on the second pass. The timer starts with a GPU image and bound features and ends with ordered CPU candidates. It includes inference, filtering, transfer and index sorting. It excludes encoding, shape changes, image upload, NMS and video I/O.

I ran the models in separate blocks. YOLOE's 40-class FP32 P95 reached 54.41 ms, compared with 34.56 ms at 20 classes. Several backends slowed down in that block. I wouldn't attribute that spike to K alone.

I repeated the test with both models in memory, alternating them on the same image. This pass used every fourth COCO128 image in filename order, two passes, eight-image blocks and two untimed calls after each bind. I rotated the order of the K values by block and reversed it on the second pass. The table shows FP32 and TensorRT medians in milliseconds.

| K | World FP32 | YOLOE FP32 | World TRT | YOLOE TRT |
|---|---:|---:|---:|---:|
| 1 | 39.10 | 36.84 | 10.30 | 9.35 |
| 5 | 39.66 | 36.44 | 10.26 | 9.33 |
| 20 | 39.99 | 36.81 | 10.42 | 9.39 |
| 40 | 40.94 | 36.98 | 10.83 | 9.72 |
| 80 | 42.74 | 37.88 | 11.43 | 10.17 |

YOLOE was faster in 958 of 960 [paired trials](results/open/paired.csv) across all three backends. At K=80 the TensorRT medians differed by 11.1%. This was a timing test. The [larger dataset results](EVALUATION.md) changed which model I would start with for a given label set. See [paired P50 and P95](results/open/paired-summary.csv) for the mixed-precision ONNX numbers too.

[All medians and P95s](results/open/precision-summary.csv) · [World samples](results/open/world-precision.csv) · [YOLOE samples](results/open/yoloe-precision.csv)

### What if the vocabulary is fixed?

For this test I ran FP32 on every fourth image in sorted COCO128 order. The 32-image comparison uses a separate baseline. Each path saw each image twice. The exact static graph still takes text, but the number of rows is fixed at export. The frozen graph embeds the actual words. The folded graph additionally projects the classification weights and biases through those embeddings, incorporating batch normalization and logit scaling. It is valid only for that vocabulary.

| Model and K | Dynamic | Static K | Padded to 80 | Frozen | Folded |
|---|---:|---:|---:|---:|---:|
| World 5 | 40.81 | 40.89 | 44.09 | 40.99 | 38.23 |
| World 80 | 44.28 | 44.40 | 44.30 | 44.14 | 40.74 |
| YOLOE 5 | 38.32 | 38.22 | 39.35 | 37.96 | 35.11 |
| YOLOE 80 | 39.44 | 39.37 | 39.45 | 39.18 | 35.88 |

Across both models and all five K values, dynamic and exact static outputs had identical ordered candidate records for every tested image. The median times were within 1%. Fixed head folding reduced FP32 latency by 6–9% relative to dynamic in these four cases. All tested folded outputs kept the same location and class IDs. Some scores changed slightly. I would use dynamic text when the vocabulary changes frequently and try folding for a stable list.

[Deployment sweep](results/open/deployment-summary.csv) · [Output differences](results/open/deployment-changes.csv)

## A fixed shape can change the answer

For each image I supplied the first K embeddings to a dynamic ONNX model. Then I passed the same rows to a fixed 80-slot graph and filled the remaining slots in two ways. The decoder always ignored inactive slots. Here are the counts of images with the same set of (location, class) IDs as the dynamic reference, after class-aware NMS at IoU 0.45.

| K | World zero | World repeat | YOLOE zero | YOLOE repeat |
|---|---:|---:|---:|---:|
| 1 | 102/128 | 128/128 | 128/128 | 128/128 |
| 5 | 120/128 | 128/128 | 128/128 | 128/128 |
| 20 | 124/128 | 128/128 | 128/128 | 128/128 |
| 40 | 127/128 | 128/128 | 128/128 | 128/128 |
| 80 | 128/128 | 128/128 | 128/128 | 128/128 |

For YOLO-World with one class, the maximum score difference on a shared candidate was 0.460 with zero padding. Repeating the first active embedding brought it down to 0.0000141. The attention blocks use a maximum over text cues. A repeated cue does not introduce a new maximum in exact arithmetic. A zero input can create a different cue after projection. In a [separate CPU experiment](ATTENTION.md), I traced the four attention blocks and masked the padded logits before each maximum. The same 26 images changed post-NMS IDs with zero padding as in the T4 run. Six of them changed the number of boxes.

For new deployments I would bind the true K. If the engine requires 80 rows, try repeating the first embedding and masking the unused rows. Check the scores on your own inputs. The [padding study](results/open/padding-summary.csv) used FP32, and matching IDs do not guarantee identical boxes or scores. Use `make open-padding` to repeat it.

[World per image](results/open/world-padding.csv) · [YOLOE per image](results/open/yoloe-padding.csv)

The [mixed precision follow-up](PADDING.md) uses one dynamic graph per backend for exact K and both 80-row fills. Repeating a row preserved every ID in the tested TensorRT plan. With mixed ONNX, even a small change could break a tie and move the final ID.

## Should I keep a separate TensorRT plan for large vocabularies?

Both profiles allowed 1–80 classes. I built one plan at optimum 5 and another at optimum 80. At K=80, opt80 reduced the median from 12.52 to 11.53 ms for YOLO-World and from 12.64 to 12.02 ms for YOLOE. At K=5, the two plans were within 0.12 ms for both models. Each pair used the same image and text. These were separate builds and separate runs from the three-backend comparison.

I wouldn't route by K on latency alone. Switching plans at K=80 preserved the ordered pre-NMS IDs on only 19/32 images for World and 26/32 for YOLOE. This run used one build per profile. The demo defaults to opt5.

In the [follow-up with three builds per configuration](REBUILDS.md), opt80 was faster at K=80 in all nine cross-profile pairs per model. At K=5 the result depended on the World build pair and favored opt5 for YOLOE. Even with a fixed profile, rebuilding could change detections.

[Profile timings](results/open/profiles-summary.csv) · [Profile output changes](results/open/profiles-changes.csv)

## What a prompt change costs

The [CPU cache probe](results/open/cache.csv) ran once on an i7-8700. The first five prompts took 4.94 s for CLIP and 1.63 s for MobileCLIP including encoder load and checksum verification. Repeating or reversing them encoded no new rows. Replacing one phrase encoded one row and took 36 ms and 85 ms respectively. These single observations exclude GPU upload and are separate from the T4 timings. The first request after a shape change can also pay for buffer allocation and binding.

## Reproduction notes

The benchmarks ran in isolated containers on a shared T4 with PCIe Gen3 ×16 and an idle worker. I used ONNX Runtime GPU 1.20.2, TensorRT 8.6.3, CUDA 12.3 and driver 570.133.07. I built the engines locally with optimization level 1 and a 1 GiB workspace limit. TensorRT warned about FP16 range conversion and ignored a tactic heuristic unsupported on Turing. The runs do not establish that every layer ran in FP16.

ONNX exports and CPU checks used Ultralytics 8.4.23 and PyTorch 2.10.0. For a single-image CPU check, I compared the dynamic graph with exact static shapes and reversed the prompt order. Reversing the order and remapping scores gave zero difference. With ONNX Runtime 1.30.0, the largest exact-static vs dynamic raw differences were below 0.002 pixels and 0.000003 score units. [World raw check](results/open/world-raw.csv) · [YOLOE raw check](results/open/yoloe-raw.csv)

The [setup guide](OPEN.md) lists the commands and model sources. No checkpoints, embeddings or engine binaries are included.
