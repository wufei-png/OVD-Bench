# Choosing a deployment path

For an [L4 YOLOE upgrade](V1_17_RESULTS.md), compare complete endpoints.
26s improved AP and coverage at .15 but lost 12.6% of v8s hits at IoU .50
and raised P95 from 18.681 to 21.734 ms. It permits multiple classes per
box. Neither endpoint qualified for native interchangeability.
If thresholds can change, [post hoc five-fold threshold selection](V1_17_BUDGET.md)
found 1,125 more hits near the same overall FP count, or 3,720 fewer FP
near the same hit count. Validate each class and time the chosen policy.

If old detections must survive, set a separate retention target. At the v8s FP count the best fixed set of class cutoffs retained **87.63%** of v8s hits at .50. Of 480 persistent misses, 452 lacked a qualifying same-class box anywhere in the returned 300. For World with fixed spare slots, repeat or exclude the spares throughout attention and remove them before label competition. Masking only block 12 nearly recovered the old hit set with encoded blanks, while 483 of 5,273 lost winners returned exactly. [Retention limits](REVIEW.md) · [Exact predictions](BLANK_FULL.md#rescue-is-not-equality)

The [VOC transfer](BOUNDARY_RESULTS.md) supports empirical prediction of a first maximum change. Actual old-hit retention still needs re-matching. For YOLOE, the [class and context filters](UPGRADE.md) and [candidate intervention](ATTRIBUTION.md) failed joint protection. Keep separate prediction references for v8s and 26s. Profile their existing paths before changing execution.

Start with one FP32 reference, the exact ordered words you intend to use and representative images. Save the labels, scores and boxes. Specify whether the service budget ends at ordered candidates, CPU NMS or final output. The numbers below use 1280², batch one, a 0.15 score cutoff and one class per location. Timings are medians unless stated otherwise.

```mermaid
flowchart TD
    A{"Can the words change?"} -->|No| B["Compare frozen and folded heads"]
    A -->|Yes| C{"Can the row count change?"}
    C -->|Yes| D["Bind K active embeddings"]
    C -->|No| E["Repeat an active row if necessary and ignore duplicates"]
    B --> F{"Where are predictions?"}
    D --> F
    E --> F
    F -->|CPU| G["Contiguous scan"]
    F -->|GPU| H{"Few contiguous rows and existing CPU code?"}
    H -->|Yes| I["Pair pinned prefix with mapped GPU"]
    H -->|No| J["Try mapped filtering or combined ONNX"]
    I --> K["Check final boxes and tail latency"]
    J --> K
    G --> K
```

## 1. Pick a detector and vocabulary contract

| Requirement | First experiment | What would change the decision? |
|---|---|---|
| COCO-like classes | Start with YOLOv8s-worldv2. Thresholded COCO val AP was 26.64 vs 21.42. | YOLOE-v8s won 958/960 paired timings and led on the 80-word LVIS subset, 15.67 vs 14.42 AP. Test your own labels. |
| Words and count change | Feed normalized text features at runtime. Cache by encoder and phrase, preserve order and bind the actual K. | Include cold encoding and rebinding if users change lists often. The paired timings exclude both. |
| Fixed count, different words | Keep text as input. Compare exact static K and dynamic K. | FP32 medians differed by less than 1% in the 32-image comparison. Measure on your runtime before maintaining multiple exports. |
| Stable ordered list | Compare frozen features with folding the classification computation into weights. | Folding saved 6–9% in four FP32 comparisons. Changing the list requires re-export. |
| Fixed capacity with unused rows | For World repeat an active embedding, then discard duplicates **before** thresholding and ranking. | [On the T4](PADDING.md), repeat preserved every record in one TensorRT plan. Mixed ONNX changed final IDs on 1/128 person images with repeat and 25/128 with zeros. Check the exact build. |

[Paired timing and deployment data](RUNTIME.md) · [Dataset definitions](EVALUATION.md) · [Padding evidence](ATTENTION.md)

```sh
make open-demo ARGS='--model world --words "person" --words "person,bicycle"'
make open-demo ARGS='--model yoloe --words "person,bicycle"'
make open-demo ARGS='--model world --words "person" --pad repeat'
make open-freeze ARGS='--model world --words "person,bicycle"'
```

The fixed COCO workflow embeds the selected checkpoint rows at export. `make demo PROMPTS=1` zero-fills unused rows. It is a different input from a dynamic one-word request or scanning the person channel of a detector with all 80 embeddings. Use `make open-demo` for arbitrary phrases.

## 2. Decide what crosses PCIe

| Starting point | Choice to test | Evidence and caveat |
|---|---|---|
| Downstream code needs every class score | Keep the full tensor, preferably where its next consumer runs. | Top-one filtering discards alternatives. Multi-label decoding would need a different reference. |
| CPU already owns the output | Scan contiguous class rows or use the CPU ONNX variant. | The CUDA-oriented MaxPool path was slower in the [i7 comparison](model/results/README.md). |
| GPU output with a small contiguous prefix | Copy four coordinate rows plus K rows to a reusable pinned buffer. | On a Gen3 ×16 T4, K=1 saved 1.010 ms over full readback. Mapped filtering led by another 0.137 ms through CPU NMS. Scattered rows may require multiple copies. |
| GPU output with many classes, sparse survivors | Try mapped output and reusable device buffers side by side. | At K=80 mapped led the CPU prefix by 2.765 ms. In a separate 80-class filter test reuse beat mapped by 20.8 µs. |
| Standard ONNX operations preferred | Export the combined graph, then inspect actual node placement. | A CPU fallback can transfer intermediate scores. Combining graphs avoids an intermediate NumPy output. |

Measure the negotiated link under load. For a contiguous prefix the transfer is `(4 + K) × 33,600 × 4` bytes. For mapped records the logical payload is `4 + 28 × survivors`. Neither counts protocol overhead. A Gen3 ×1 GTX 1060 spent 13.724 ms on the full copy alone. It used different hardware and text features from the T4, so these runs cannot isolate link width.

Measure the survivor distribution **before** NMS at the production threshold. At K=1 the prefix first beat mapped between 1,024 and 2,048 synthetic survivors in filter-only medians. The real maximum was 115. Sorting and writes grow with density. Use [the paired sweep](ROWS.md) on your own host before setting a routing policy.

```sh
make export
make verify
make rows
```

## 3. Decide where latency matters

The [fixed COCO80 run](FIXED.md) measures synchronized device input through ordered CPU candidates. The last column comes from a separate cached JPEG pipeline through CPU NMS.

| Backend | P50 / P95 ms | Detections matching FP32 at IoU ≥ 0.50 | Four workers, images/s |
|---|---:|---:|---:|
| ORT FP32 | 37.77 / 40.88 | 835/835 | 20.94 |
| ORT mixed FP16 | 20.79 / 23.70 | 826/831 | 37.84 |
| TensorRT with FP16 enabled | 10.35 / 12.37 | 821/828 | 64.63 |

For one frame, compare P95 including your upload, queue and NMS. With fixed addresses and shapes, try HEURISTIC first, then graph replay. In the 72-class four-way run replay saved another 0.454 ms with HEURISTIC. Capture costs extra on first use. The dynamic ORT benchmark leaves replay off. See the [native commands](model/native/README.md#choose-a-detector-configuration).

For batches of JPEGs, overlap preprocessing and CPU NMS with one GPU inference at a time. Try two workers before four. Mixed ONNX reached 38.06 and 37.84 images/s respectively. Cached JPEG throughput excludes serialization and says little about live video or queueing delay.

```sh
make demo BACKEND=ort16
make demo BACKEND=trt16
make benchmark
make pipeline
make open-pair
make open-profiles
make open-rebuilds
```

## 4. Check what changed before shipping

Track previously matched annotations and newly matched ones separately. On [val2017](PAIRED.md), admitting zero rows lost 51 person matches despite a net decrease of only six. A stable final ID set can still hide a change in GT overlap.

1. Fix preprocessing, class mapping and order. Test ties, empty and full outputs, the score boundary, and original image coordinates. Compare candidate IDs and scores before NMS.
2. Apply the same class-aware NMS at IoU 0.45. Match boxes one-to-one by class at IoU ≥ 0.50. Inspect unmatched boxes, neighboring winners and near-threshold decisions. [Images 42 and 165](SPATIAL.md) show why counts and IDs answer different questions.
3. Evaluate labeled data with the intended vocabulary and cutoff. Check important classes separately. COCO128 has only 126 matching label files. Agreement with FP32 is not ground truth.
4. Record the graph, text and plan hashes alongside the profile and environment. Keep the validated plan locally for rollback. Repeat the checks after any rebuild. On the [T4 rebuild study](REBUILDS.md), World opt5 rebuilds changed final IDs on 27–34 images at K=80. Test opt80 for workloads dominated by 80 prompts. It reduced latency in all nine cross-profile pairs for each model at K=80. At K=5 it lost all nine YOLOE pairs.

## 5. Measure concurrency and stream capacity

For offline work, check the [val2017 batch budgets](PAIRED.md#t4-batching) first. Both TensorRT plans preserved detections across sizes. B=2 provides a measured middle choice when B=4 exceeds a whole-call latency or memory budget.

Before comparing worker pools, replay the same predictions through [single-image and batched selection](BATCH.md). Then check the complete detector on the same inputs. A change in batch composition can affect inference even if the filter agrees exactly.

On the [single-caller T4 test](BATCH_INFERENCE.md), TensorRT B=4 improved throughput over B=1 by about 15% on both models. Whole-call P95 through CPU NMS rose from 11–12 ms to 37–40 ms. Start with B=1 for a tight latency budget. Test B=4 when images are already available together. For a queue, add the actual time spent waiting to form each batch.

| Question | Evidence to collect |
|---|---|
| Can requests reach both workers? | Record the effective upstream concurrency limit separately from the number of initialized model instances. A caller that waits for each response before sending the next can leave a second worker idle. |
| Did the workers overlap? | Trace start, end, instance ID and actual batch size around every inference call. Report time with two or more distinct instances in flight. A few logged overlaps establish occurrence. GPU kernel overlap requires a device timeline from the same run. |
| Did batching help? | Hold the caller limit, model, engine, source load and maximum batch size fixed. Change the pool first, then vary queue delay separately. Compare the batch histogram, queue wait, end-to-end P95, throughput and peak memory. |
| Did every stream keep up? | Track input, decoded and analyzed frames separately. Check per-stream drops, output progress, queue growth, allocation failures and restarts throughout the window. Verify the active filter path and count any fallbacks to full readback. |

For example, compare two pools with two callers, two instances and a maximum batch of four. Repeat with one caller as a separate control. Alternate run order and keep the warm-up, measurement window, sampling interval and failure rules identical. Four consecutive samples above a limit cover a different time span at 15-second and 30-second intervals.

Keep the run ID, hardware, versions, configuration and input resolution with each result. Report the highest tested pass and the next tested failure for each source workload. Flag missing telemetry or an interrupted window and repeat it. A startup check or a sampled memory peak can miss a later allocation failure. The [published image timings](FIXED.md) provide no stream limits.
