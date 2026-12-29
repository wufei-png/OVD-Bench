# OVD-Bench: Benchmarking Inference Performance and Prediction Consistency in Open-Vocabulary Object Detection

How much detector output should cross PCIe? What changes when you add a prompt? OVD-Bench compares YOLO-World and YOLOE on a T4 and two YOLOE deployments on an L4. It follows predictions from text embeddings through candidate selection to individual matched objects.

[Research review](REVIEW.md) · [Roadmap](ROADMAP.md) · [History](RESEARCH.md) · [Deployment guide](DECISIONS.md) · [Experiment index](EXPERIMENTS.md) · [Reproduction](REPRODUCE.md)

On one T4, [batching four images](BATCH_INFERENCE.md) raised TensorRT throughput by about 15% for both models and pushed whole-call P95 from 11–12 ms to 37–40 ms. [Repeating an embedding](PADDING.md) preserved every candidate in the tested TensorRT plans, but mixed ONNX could still break a tie.

**Rebuilding can change detections.** With identical ONNX bytes and the same TensorRT profile, World rebuilds at optimum 5 changed final IDs on 27–34 of 128 images at K=80. [Compare 18 builds](REBUILDS.md) to see when changing the profile also saved time.

Run `make open-batch`, `make open-padding-precision` or `make open-rebuilds` to reproduce these studies. `make batch-check` checks [CUDA selection](BATCH.md) without model weights. These targets postdate v1.12.0.

## Try two vocabularies

Use Linux x86-64, Git, GNU Make, Docker with NVIDIA Container Toolkit and an idle CUDA GPU. The first run downloads public assets and builds local artifacts. Allow several GB. Use `GPU=1` to select another device.

```sh
git clone https://github.com/wufei-png/OVD-Bench.git
cd OVD-Bench
make open-demo ARGS='--model world --words "bowl,broccoli" --words "a plate of food"'
make open-demo ARGS='--model yoloe --words "bowl,broccoli" --words "a plate of food"'
```

Each command reuses one detector session across both lists. Find annotated images and JSON in `.work/open/demo`. See [runtime prompts](OPEN.md) for custom words, static exports and precision options. To try the original fixed COCO80 detector and run its complete benchmark, use

```sh
make demo
make reproduce
```

The fixed workflow writes to `.work/80/`. For native installation, custom images, stage commands and cache handling see [setup](REPRODUCE.md). The [verification record](VERIFICATION.md) distinguishes clean installs from public-cache runs. The open vocabulary, smaller-copy and attention experiments run separately.

## What changed the deployment advice?

**How many old detections can a threshold save?** At .15 on L4 the 26s ORT endpoint gained 2.489 AP points, added 3.053 ms to P95 and raised FP. At the old FP budget even the best fixed cutoff per class could keep only 15,625 of 17,831 v8s hits at IoU .50. In a separate T4 padding study, excluding an encoded blank at one attention block recovered 5,271 of 5,273 lost hits. Only 483 original winning predictions returned byte for byte. [Endpoint trade-off](V1_17_RESULTS.md) · [Four-mask replication](BLANK_FULL.md) · [Post hoc retention bounds](REVIEW.md)

| Question | Result on the tested inputs | Check the evidence |
|---|---|---|
| Can a Mask pass predict when padding first matters? | On 256 VOC images and two World checkpoints it predicted all 6,144 fixed-point maximum-change outcomes. GT risk failed the joint comparison. | [Frozen test and post hoc controls](BOUNDARY_RESULTS.md) |
| Would raising the 26s cap protect old hits? | At .15 and .10 there was no extra eligible pair. At .001 preserving the first 300 and appending the tail recovered 25 of 480 persistent losses. | [Calibration](UPGRADE.md) · [L4 attribution](ATTRIBUTION.md) |
| Can a small AP change hide lost matches? | Admitting unused zero rows in World lost 51 person matches and gained 45 on val2017. AP moved by −0.021 points. | [Annotation traces and T4 batching](PAIRED.md) |
| Do the same people change across backends? | At fixed width, 60 of 96 primary changes recurred in both other executions. At a stricter GT IoU, three people changed in opposite directions across executions. | [Review and post hoc decoder replay](V1_16_REVIEW.md) |
| Which spare rows preserve the masked output? | With five active prompts, repeat and unnormalized mean preserved all active FP32 bits on 5,000 images. An encoded blank lost 5,273 matches. | [Block interventions and prospective validation](INVARIANCE.md) |
| Is the GPU filter worth it for one class? | At K=1, copying five rows saved 1.010 ms over full CPU readback. Mapped GPU filtering led the smaller copy by 0.137 ms through NMS. At K=80 that lead grew to 2.765 ms. | [Pinned readback and density](ROWS.md) |
| What matters for latency? | Fixed COCO80 medians through ordered candidates were 37.77 ms FP32, 20.79 ms mixed ONNX and 10.35 ms TensorRT. Some detections changed. | [FP32, FP16, TensorRT and JPEG throughput](FIXED.md) |
| Which model would I choose? | YOLOE-v8s was faster in 958 of 960 paired timings. YOLOv8s-worldv2 scored higher on COCO val2017. YOLOE led on a selected LVIS overlap. | [Timings](RUNTIME.md) · [Evaluation](EVALUATION.md) |
| Can I ignore unused channels? | With one person prompt, zero padding changed post-NMS IDs on 26 of 128 images. Six changed box counts. Repeating the active embedding preserved every ID in this FP32 test. | [Interventions](ATTENTION.md) · [Spatial evidence](SPATIAL.md) |

The linked studies specify cutoffs, batch sizes and timing boundaries. The T4 single-winner paths use class-aware non-maximum suppression (NMS) at IoU .45. The L4 26s endpoint can return several labels per location.

## Where the work happens

```mermaid
flowchart LR
    T["Ordered words"] --> E["CPU text encoder and cache"]
    E --> V["Runtime embeddings"]
    V --> W["World attention and head"]
    V --> Y["YOLOE-v8s head"]
    V --> A["YOLOE-26s one-to-one head"]
    I["JPEG and letterbox"] --> G["GPU image"]
    G --> W
    G --> Y
    G --> A
    A --> P["Top-300 pairs on GPU"]
    P --> H["Host cutoff"]
    G --> F["Fixed COCO detector"]
    W --> R["Device predictions"]
    Y --> R
    F --> R
    R --> M["CUDA selection and ordered records"]
    F --> O["Combined ONNX selection"]
    R --> C["Full or prefix copy and CPU scan"]
    M --> N["CPU NMS"]
    C --> N
    O --> N
    N --> J["Rescale boxes and write JSON"]
    H --> J
```

The open demo uses mapped CUDA selection. The fixed-model experiments also compare CPU scans and graph selection. The combined ONNX graph ends at ordered records. A caller can apply NMS. The [model contract](model/README.md) describes row order, ties and coordinates. The [L4 experiment](V1_17_ENDPOINTS.md) uses the ranked 26s branch and stops the timer at host-ready detections, before evaluation.

## Inspect a prediction

On image 165, a score near the left edge crossed 0.15 when I added 79 zero text rows. [Follow the scores and inspect all four attention blocks](SPATIAL.md).

![Person detections on COCO128 image 165](results/spatial/boxes-165.png)

[Photograph](https://www.flickr.com/photos/europedistrict/6886413159/) by U.S. Army Corps of Engineers Europe District, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Resized, padded and annotated.

## History and scope

The [GTX 1060 replay](GTX1060.md) and [72-class T4 experiments](HISTORY.md) used different text sources. Keep those baselines separate. The [release history](https://github.com/wufei-png/OVD-Bench/releases) and discussions on [CPU transfer size](https://github.com/orgs/ultralytics/discussions/27773) and [padding](https://github.com/orgs/ultralytics/discussions/27781) explain how the comparisons evolved.

[AGPL-3.0](LICENSE) · [Attribution and usage limits](NOTICE.md) · [Public model sources](model/native/open_setup.py). Weights, text features, full detectors and engine plans stay local. The image pipeline measurements do not cover video or concurrent streams.
