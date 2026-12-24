# OVD-Bench roadmap

Which inference optimizations preserve detections when the image and the active prompts stay the same? The research track measures what changes and why. The engineering track uses those measurements to choose a deployment configuration.

**Next milestone · v1.16, design stage.** The version numbers below identify planned studies. See the [experiment index](EXPERIMENTS.md) for completed comparisons and the [deployment guide](DECISIONS.md) for advice supported by current measurements.

## Two questions for v1.16

| Track | Question | Decision or evidence |
|---|---|---|
| Research | When AP changes little, how often do padding, mixed precision or batching still add, remove or relabel a detection? | Estimate the fraction of images with unmatched final boxes. Separate these cases from a change of winning location on the same object. |
| Engineering | With 80 active prompts on a T4, when is a TensorRT batch of four preferable to single-image calls? | For each detector, report the throughput gain, whole-call P95 and prediction changes together. Identify the latency and quality budgets under which each choice is viable. |

The questions share one set of images and predictions. A change in candidate ID is a useful warning. A different location can still describe the same object, as [image 42](SPATIAL.md) illustrates. Ground truth is needed to decide whether a change improves accuracy.

### Why start here?

- On COCO128, [YOLOE with mixed ONNX](BATCH_INFERENCE.md) moved from 23.392 to 23.412 AP at B=8 versus B=1 on 126 labeled images. Final IDs changed on 14 of 128 images. The two denominators matter.
- [Repeating an embedding](PADDING.md) preserved all candidates in the tested TensorRT plans. Mixed ONNX could break a tie. [Independent World rebuilds](REBUILDS.md) also changed final IDs on 27–34 images at K=80 with the same opt5 profile.
- The [existing 5,000-image evaluation](EVALUATION.md) measures both models at one operating point. It leaves the paired effects of each optimization open. The [T4 batch study](BATCH_INFERENCE.md) found about 15% more throughput at B=4, with a longer wait for the entire call.

### Proposed comparisons

Use all 5,000 COCO val2017 images for the agreed core comparisons. Start with YOLOE-v8s (detection branch) and YOLOv8s-worldv2, the [existing input hashes](results/study.sha256) and the [study environment](REPRODUCE.md#padding-and-batch-study-environment). Keep the ordered active embeddings, 1280 × 1280 preprocessing and class mapping fixed within each pair. K counts active prompts, W counts input text rows and B counts images per call.

| Factor | Reference and change | What the comparison can tell us |
|---|---|---|
| Padding | B=1, K=1 and 5. Compare W=K with W=80 using zeros or copies of the first embedding. Score only the first K rows. | Exact versus padded includes a shape change. Zero versus repeat fixes W. At K=W=80 all fills in the same graph should agree. |
| Precision | At fixed K, W and B, pair ORT FP32 with ORT mixed. Include TensorRT with FP16 enabled as a deployment comparison. | Record the conversion, provider and TF32 settings. A change of backend or plan can also change which computations run. |
| Batching | K=W=80, B=1 versus 4 on the same batch graph or serialized plan for each model and backend. | Compare each image with its own B=1 result. Time the same images in alternating blocks. The dynamic vocabulary graph has its own B=1 reference. |

Use the [World mask control](PADDING.md#controlled-comparisons) to test attention at fixed width in a single graph. Keep B=2/8, batch position and neighbors, intermediate K values and an L4 replay as optional checks. Pick the cases and sampling rule before inspecting validation outcomes. A claim about batch size needs a position and composition control if these could explain the result.

### Evidence required

1. **Fix the protocol first.** Compare the proposed contribution with primary literature. Document hypotheses, core pairs, controls, sample selection, meaningful differences, uncertainty estimates and compute costs. Use COCO128 for development. Record subsequent changes to the protocol and label exploratory analyses.
2. **Measure agreement.** Estimate the fraction of all 5,000 images with at least one unmatched final box on either side using [class-aware one-to-one matching at IoU ≥ 0.50](PADDING.md#how-to-read-the-data). Include empty predictions. Report unmatched boxes relative to the box total on each side. Diagnose possible relabeling separately with class-agnostic matching. Trace pre/post-NMS IDs, scores, coordinates, threshold crossings and tie breaks for representative cases.
3. **Measure quality.** Keep the deployment cutoff of 0.15 and class-aware NMS at IoU 0.45 for continuity. Specify a separate low-cutoff COCOeval pass, check whether the cutoff limits recall and report AP, AP50 and AP75 on the same active categories within each pair. Retain predictions down to the lowest required cutoff. A 0.15 archive cannot recover discarded scores.
4. **Quantify uncertainty.** Pair on image ID. Recompute AP differences with paired image resampling and preserve repeated draws. Give 95% intervals, including an upper bound for zero observed disagreements. Treat image sampling, repeated timing blocks and independent engine builds separately. Claim equivalence only against a prespecified margin.
5. **Time the deployment path.** Use the [existing timer boundaries](BATCH_INFERENCE.md#what-the-clock-includes). Report images/s, whole-call P50 and P95 through CPU NMS, and peak memory. Keep diagnostic copies and low-cutoff scoring outside this timer. A measured batch latency excludes queueing and cannot establish video capacity.

Each core comparison needs one quality record per image per configuration, separate timing records for repeated calls, a reproducible summary and a record of failures and counterexamples. Publish a per-model decision table with uncertainty. If no service budget is specified, report the measured trade-offs and leave the operating point open. A null result or a regression can complete the study.

## Later milestones

YOLOE is the primary model family. YOLO-World provides a contrasting text path. Differences between two checkpoints alone cannot identify an architectural cause.

| Priority | Study | Controlled test and completion criterion |
|---|---|---|
| P0 | v1.17 · YOLOE-26 | Check the native and exported detection outputs, prompt replacement, class mapping and end-to-end output contract. Establish a paired quality and latency baseline against YOLOE-v8s, documenting any unsupported runtime vocabulary changes. |
| P0 | v1.18 · Vocabulary sensitivity | Separate an encoded empty string, a zero vector, a repeated embedding and a mask. Vary order, size and distractors with seeded vocabularies. Report where a proposed fix preserves predictions, where it fails and its cost on held-out prompts. |
| P1 | v1.19 · Postprocessing | Compare end-to-end and conventional NMS paths where supported. Replay identical raw outputs to isolate GPU selection, contiguous or scattered copies and CPU work. Report bytes, time and the first stage of disagreement for each path. |
| P1 | v1.20 · Hardware transfer | Repeat selected T4 pairs on L4 with device-specific builds. Measure whether batch rankings and agreement persist. Report within-device build variation, host differences and any reversal of the deployment decision. |
| P1 | v1.21 · Model and profile choice | Extend the [18 builds](REBUILDS.md) to intermediate K, model sizes and prompt traces. Include memory, rebuild variation and switching cost. Identify where switching pays off or a single profile wins. |
| P2 | v1.22 · External validation | Test a preregistered prediction on a different architecture such as Grounding DINO and a vocabulary beyond COCO80. Define prompts, label mapping and dataset coverage, for example on LVIS or ODinW. Compare boxes across architectures where location IDs have no shared meaning. |
| P2 | v2.0 · Video capacity | Vary queue delay, batch formation and backpressure under controlled streams. Follow the [capacity checks](DECISIONS.md#5-measure-concurrency-and-stream-capacity) and report the highest sustained pass and next failure, including drops, queue growth, latency and prediction drift. |

## When to work in parallel

Keep v1.16 together through protocol design, collection and interpretation. Both questions depend on the same reference predictions, evaluator and timing boundaries. If an unexpected discrepancy appears, first reproduce it on the saved inputs. Use that evidence to choose the next mechanism to test.

After v1.16, the YOLOE-26 integration in v1.17 can proceed alongside v1.18 controls on the existing models. Split work when each side has its own outputs, code ownership and independent compute window. Rejoin to validate the new model against the shared protocol before extending any claim across generations. Use a single comparison whenever both sides would change the same reference, evaluator or measurement window.

- Share the source revision, image manifest, prompt order, category map, graph hashes and metric definitions. Give each run its own ID, writable output directory and plan hashes. Reuse archived predictions only when the input, decoding and cutoff contracts match.
- Keep T4 as the continuity baseline. Use an RTX 4090 for larger sweeps when available, an RTX 3080 for an optional architecture check, and L4 for deployment transfer. Small local checks can use a GTX 1060 where supported. Keep comparisons paired within each device before comparing effects across devices.
- Schedule builds and timed runs separately on each GPU. Check scheduler assignments as well as active processes. Record the runtime, effective precision settings, negotiated PCIe link and host load. Flag contention and rerun affected blocks.
- Publish scripts, input sources and checksums, compact measurements, attribution and figure recipes. Keep host identifiers, private paths, datasets, weights, embeddings and serialized engines local. See [reproduction](REPRODUCE.md) and [usage notes](NOTICE.md).
