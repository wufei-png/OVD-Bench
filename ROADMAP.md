# OVD-Bench roadmap

**[v1.16 is complete](PAIRED.md).** Its [independent review](V1_16_REVIEW.md) motivates the [next two studies](#next-two-studies). The [experiment index](EXPERIMENTS.md) records completed work. The [deployment guide](DECISIONS.md) covers decisions supported by measurements. Later milestones remain proposals.

## Long-term questions

**Research · Inference invariance and error propagation.** With the image, weights and ordered active embeddings fixed, which changes to vocabulary representation, graph execution, precision or batching preserve detections? Trace a failure from vision–language interaction or numerical execution through selection to a particular annotated object. Test whether a remedy restores agreement and what it does to accuracy. Changing the meaning of an active prompt is a separate sensitivity study.

**Engineering · Real-time inference under constraints.** For a given device, request stream and vocabulary mix, how many distinct requests can finish on time per second while meeting limits on accuracy loss, prediction changes, tail latency and memory? Count late and dropped requests against the offered load. A faster configuration that loses previously detected objects needs an explicit quality budget.

The tracks meet in a deployment decision. Research supplies failure cases and tests for a proposed optimization. Engineering measures its cost and checks whether it still works with real prompt changes and load. Agreement with a reference and agreement with ground truth can move in opposite directions.

### What would advance the research?

[Positive-Congruent Training](https://arxiv.org/abs/2011.09161) studies individual regressions after classifier updates. [TIDE](https://arxiv.org/abs/2008.08115) analyzes detection errors behind AP. [LexiDet-OVD](https://arxiv.org/abs/2611.29851) already measures box agreement as prompt wording varies. A small AP change alongside different detections is a motivation for this work.

The [YOLO-World authors](https://github.com/AILab-CVC/YOLO-World/blob/master/docs/update_20250123.md) discuss space padding during training, text-to-image fusion and masking the classification loss. Our [fixed-width intervention](PADDING.md#controlled-comparisons) instead changes which rows enter four attention maxima during inference. An encoded space, an all-zero vector and a masked attention logit have distinct effects. The [earlier ablation](ATTENTION.md) already tests the maximum operation.

Keep **predicting harmful changes** optional. In v1.16 the fixed-graph repeat control preserved all observed matches, leaving no demonstrated advantage for a selective policy in that setting. An attention winning margin would need to improve on distance to the score cutoff, the top-two class gap where defined and proximity to an NMS decision. Require features available without a reference pass at deployment, a net benefit after extraction and intervention costs, and validation on held-out prompt sets and another implementation. Keep the publication claim open.

## v1.16 on COCO val2017

The [paired experiment protocol](V1_16_PROTOCOL.md) specifies the approved full matrix, replay checks, timing schedule, uncertainty and resource estimates.

**Research question.** At fixed text width, how often and by how much does admitting unused rows into attention change which objects are detected? Under which vocabulary and threshold settings, and through which steps? In the [COCO128 replay](GT_MATCHES.md#two-thresholds-one-person), the same person gained a match under one pair of score and IoU thresholds and lost it under another. Estimate losses and gains separately on val2017. Use mixed precision and batching to measure instability with unchanged text.

**Engineering question.** With 80 shared prompts on a T4, which of B=1, 2 and 4 gives the highest measured throughput within each latency, memory and quality budget? The [historical YOLOE timings](results/batch/latency.csv) put B=2 at 107.85 images/s and 20.01 ms P95, between B=1 at 98.88 and 11.13 ms and B=4 at 113.71 and 37.45 ms. This middle choice matters when B=4 exceeds the budget.

### Completed scope

Pair all 5,000 images by ID within each comparison. Start with YOLOE-v8s (detection branch) and YOLOv8s-worldv2, the [input hashes](results/study.sha256) and [study environment](REPRODUCE.md#padding-and-batch-study-environment). Keep 1280 × 1280 preprocessing, category mapping and active embeddings fixed. K counts active prompts, W counts text rows and B counts images per call. Only the first K rows compete for a label.

| Comparison | Configurations for one quality pass | Count |
|---|---|---:|
| Primary intervention | World, ORT FP32, B=1, K=1 (`person`), W=80. Compare `mask` → `zero_control` with identical zero-filled input in the same graph. Include `repeat_control` as a check. | 3 |
| Secondary intervention | Repeat the same three fixed-width cases at K=5 (`person`, `bicycle`, `car`, `motorcycle`, `airplane`). Report the five classes and the shared `person` subset separately. Check for changes in the winning class at shared locations. | 3 |
| Padding at K=1 | Both models, B=1, ORT FP32, ORT mixed and FP16-enabled TensorRT. Compare W=K with zeros and repeats at W=80. Zero versus repeat holds W fixed. | 18 |
| Padding at K=5 | Repeat the three fills for both models in ORT FP32 and mixed. Check [same-class ties with five active prompts](PADDING.md#ties-with-five-active-prompts) separately from label changes. | 12 |
| Deployment | K=W=80, both models, B=1/2/4 within one TensorRT batch plan per model. | 6 |
| Numerical controls | K=W=80, both models, B=1/4 within each ORT FP32 and mixed batch graph. | 8 |

The full pass covered **50 configurations and 250,000 image evaluations** (222,500 detector calls) before timing repeats and checks. All 15 K=5 configurations used all images. Changing K also changes the active words and number of unused rows, so compare treatments within each K.

The run excluded B=8, a second GPU and broader vocabulary sweeps. D64 covered same-plan repeatability, K=W=80 no-op fills, batch position and neighbors. The [exporter](model/native/vocab_export.py) varies either K or B. The dynamic vocabulary graph and batch graph need separate B=1 references. These runs cannot identify a padding-by-batch interaction or the cost of serving different vocabularies in one batch.

### What would count as evidence?

1. **Object-level outcome.** The primary endpoint is lost matches divided by all eligible GT at score ≥ 0.15 and GT IoU 0.50 in the K=1 intervention. Join COCOeval matches by image, category and annotation ID in original coordinates, all areas, `maxDets=100`, respecting crowd and ignore rules. Report matched in both, lost, gained, missed in both, losses per reference TP, net recall change `(gained − lost) / eligible GT` and FP counts and change. Recompute reference TP at each threshold. Pool counts before division and mark zero denominators undefined. Test [empty prediction shards](GT_MATCHES.md#replay-from-local-candidates) without dropping GT or treating missing runs as empty.
2. **Threshold sensitivity.** For the two fixed-width interventions, cross scores 0.15, 0.16, 0.20, 0.25 and 0.30 with GT IoUs 0.50 and 0.75. Keep class-aware NMS IoU at 0.45. Report the full grid descriptively, with one primary endpoint and no cutoff selection on val2017. The 0.151 probe stays on COCO128.
3. **Agreement and accuracy.** Report the fraction of all images with any unmatched box using [class-aware one-to-one matching](PADDING.md#how-to-read-the-data), including empty images. Track IDs, counts, coordinates, score shifts and possible relabeling via class-agnostic matching. Compute AP, AP50 and AP75 across the complete image set on identical eligible classes within each pair. Separate deployment-cutoff AP from low-cutoff AP and check for truncated recall.
4. **Collection and replay.** Aim for one low-cutoff quality pass. Save every retained location's winning active class, score and box in location order before NMS, without a top-k cap. Reapply each inclusive score cutoff before stable NMS. Require identical ordered candidates and final detections at 0.15 against the deployment path on a prespecified check sample. The [single-image selector](model/native/filter.cu) hard-codes 0.15. If parity fails, retain the direct deployment measurements and budget separate scoring. Time the actual deployment path at 0.15.
5. **Attribution.** On a bounded diagnostic sample, trace the attention intervention through observable feature, coordinate and score changes, class competition, filtering, sorting and NMS to the GT match. Replay identical raw outputs to isolate postprocessing. Distinguish observed changes from inferred mechanisms and GT IoU crossings. Record graph, precision, TF32, profile and plan hashes. Cross-backend differences mix several effects. [Rebuilding alone](REBUILDS.md) can change detections.
6. **Uncertainty.** Before inspecting paired outcomes, specify contrasts, decision margins, sampling rules and whether the sample can resolve losses at the proposed margins. Report event counts and affected images. Estimate paired 95% intervals by resampling images together, preserving repeated draws for AP and shared batch groups where relevant. With zero affected images among `n` independent, identically distributed images, the one-sided 95% upper bound for any loss per image is `1 − 0.05^(1/n)` (0.060% at 5,000). This bound does not apply to individual GT within images. A nonsignificant difference cannot establish equivalence. Keep timing repeats and independent builds separate.
7. **Performance.** Rotate sizes over matched blocks. Report throughput, whole-call P50/P95 through CPU NMS and memory. Measure peak memory in isolation per size because the [current collector](model/native/precision_study.py) allocates all sizes together. The [1/4/8 profile](model/native/vocab_trt.py) uses B=4 for [kernel selection](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-861/api/python_api/infer/Core/OptimizationProfile.html). Results apply to that plan. Test profile changes with independent builds in v1.21. Keep diagnostics and low-cutoff scoring outside the [timer](BATCH_INFERENCE.md#what-the-clock-includes). It excludes queueing, so v1.16 measures offline throughput. Reserve deadline and capacity claims for v2.0.

**Completion.** Account for every image once per quality configuration and keep separate timing records. Reproduce the tables, list failures and inspect both improvements and regressions. Show the feasible choices per detector, including no feasible choice. With no stated budgets, publish the non-dominated options and uncertainty. A null result or a failed mitigation can complete this stage.

**Scope boundary.** Treat precision, batch and rebuild effects as general deployment risks. A conventional closed-set YOLO cannot exercise the text intervention. Add a matched closed-set baseline only if a later claim depends on excess numerical sensitivity in open-vocabulary models. Match model scale, decoding, preprocessing, runtime and hardware, then compare within-model changes. Two checkpoints alone cannot isolate architecture.

## Later milestones

YOLOE remains the primary model family. YOLO-World provides a text path where the attention mechanism can be directly manipulated.

| Priority | Study | Controlled test and completion criterion |
|---|---|---|
| P0 | v1.17 · YOLOE-26 | Check the native and exported detection outputs, prompt replacement, class mapping and end-to-end output contract. Establish a paired quality and latency baseline against YOLOE-v8s, documenting any unsupported runtime vocabulary changes. |
| P0 | v1.18 · Vocabulary sensitivity | Check whether the encoder maps an empty string and a space to the same embedding. Separate those from zero, repeat and mask. Test a mitigation against exact K on held-out prompts. Study changes to active order, size and distractors separately, with seeds and label remapping. Report failures and cost. |
| P1 | v1.19 · Postprocessing | Compare end-to-end and conventional NMS paths where supported. Replay identical raw outputs to isolate GPU selection, contiguous or scattered copies and CPU work. Report bytes, time and the first stage of disagreement for each path. |
| P1 | v1.20 · Hardware transfer | Repeat selected T4 pairs on L4 with device-specific builds. Measure whether batch rankings and agreement persist. Report within-device build variation, host differences and any reversal of the deployment decision. |
| P1 | v1.21 · Model and profile choice | Vary the batch optimum at fixed min/max with repeated builds. Extend the [18 vocabulary builds](REBUILDS.md) to intermediate K, model sizes and prompt traces. Include memory and switching cost. Identify where rankings change or a single profile wins. |
| P2 | v1.22 · External validation | Test a preregistered prediction on a different architecture such as Grounding DINO and a vocabulary beyond COCO80. Define prompts, label mapping and dataset coverage, for example on LVIS or ODinW. Compare boxes across architectures where location IDs have no shared meaning. |
| P2 | v2.0 · Video capacity | Vary queue delay, batch formation and backpressure under controlled streams. Follow the [capacity checks](DECISIONS.md#5-measure-concurrency-and-stream-capacity) and report the highest sustained pass and next failure, including drops, queue growth, latency and prediction drift. |

## Next two studies

**One priority per track.** Establish the YOLOE-26 output contract for engineering. Test a falsifiable invariance prediction for research. Design and CPU fixture work can proceed in parallel. Freeze the shared manifest, sparse category mapping, matching code and timing boundaries once. Use separate adapters, run IDs, output trees and device windows. Both proposals require a separate decision before collection. Neither requires a TensorRT build.

### v1.17 · YOLOE-26 contract first

The [frozen protocol](V1_17_PROTOCOL.md) moves this study to one dedicated L4. The [D64 run](V1_17_D64.md) passed for 26s but rejected v8s on dense box error. The native-equivalent paired comparison remains blocked.

The [v8s diagnostic](V1_17_DRIFT_RESULTS.md) reproduced the rejection and found stable detection sets and GT assignments on selected cases, not dense equivalence. The [separate deployment protocol](V1_17_DEPLOYMENT.md) also [rejected collection](V1_17_HOLDOUT.md): 26s exceeded the score limit on two retained detections in the independent holdout. Do not retry or tune on this sample.

The [three-image score trace](V1_17_SCORE_TRACE.md) closes the numerical investigation without changing either verdict. The [ORT endpoint study](V1_17_ENDPOINTS.md) is independently approved, not a continuation of either rejected collector.

1. Start with the [text-prompted `yoloe-26s-seg.pt`](https://docs.ultralytics.com/models/yoloe/) and record the checkpoint, encoder, code and export digests. The [current exporter](model/native/vocab_export.py) accepts the v8 segmentation head by exact type. The [pinned upstream head](https://github.com/ultralytics/ultralytics/blob/v8.4.23/ultralytics/nn/modules/head.py) also has `YOLOESegment26`, one-to-one branches, top-k selection and text fusion. Give 26 its own adapter. Verify the loaded branch, prompt embedding stage, box convention, mask removal, score layout, cap and class assignment. A ranked end-to-end output must bypass the dense selector and second NMS.
2. On D64, compare native FP32 with exported FP32 before and after selection. Try K=1/5/80, reverse the five prompts with inverse mapping, replace a word at fixed shape and restore the original in the same session. Require an effective replacement, repeatability on restoration, exact IDs after remapping away from ties, and numeric tolerances frozen before testing. Exclude spare channels before any top-k. Record ties and cap crossings separately. If the text input is fused or stale, stop the runtime-prompt claim. A verified fixed vocabulary can still qualify for a labeled static comparison.
3. After parity, pair v8s and 26s on 5,000 images at B=1, 1280, K=80, L4 ORT FP32. Keep each validated decoder. Report per-GT loss/gain, FP and AP at 0.15 and the lowest comparable supported floor, documenting top-k truncation. Compare final detections by geometry across models. Alternate AB/BA over the same 125 blocks of 40, two rounds, with three warm-ups per model per block and round. Time synchronized inference through host-ready final detections, with upload excluded. Report bytes, P50/P95 and paired block intervals. Attribute differences to the whole configuration. Keep the matched decoder study in v1.19.

### v1.18 · Separate block effects from fill effects

1. **Diagnostic on known cases.** Use a single World FP32 graph with independent `keep` inputs at 12/15/18/21. Require all-off and all-on spare rows to reproduce the archived A1 endpoints before linking an event. Check uninstrumented parity first. Run the 16 subsets on the union of D64 and the 133 images with any A1 change at score 0.15 and GT IoU 0.50 or 0.75. One image overlaps, giving **196 images and 3,136 calls**. For each object identify sufficient block sets, reversals and interactions. Compare a block toggle with upstream masks held fixed. A shift at a block with no local win can be inherited. This selected sample cannot estimate prevalence.
2. **Prospective vocabulary check.** Freeze `person, chair, book, bottle, cup` (IDs 1, 62, 84, 44, 47). These add the four most frequent eligible categories outside the original five. The combination is new to this intervention. The images are reused. The [v1.16 scorer](model/native/val_score.py) assumes the first K COCO IDs. For this study, map channels through the ordered ID list before sorting categories for evaluation. Check 15,585 eligible GT and a label permutation fixture. Verify token IDs and embeddings for `""` and `" "` using an isolated encoder path because [prompt validation](model/native/prompts.py) strips whitespace. Keep the deployed input policy unchanged. Merge byte-identical controls.
3. On the full manifest use the original fixed W=80 mask graph with masked zeros, admitted zeros, repeat, unnormalized mean of active rows and one encoded blank. Include exact W=5 as a separate width reference. Test the [convex-hull prediction](V1_16_REVIEW.md#research-assessment) against masked winners, scores and boxes before inspecting GT. Freeze the first mismatch rule and numerical tolerances. Report both directions at 0.15 / 0.50, check 0.75, AP, FP and fill cost against repeat and exact K. Any active change challenges implementation-level invariance. Reproduce it at the first changed block before widening the matrix. Keep prompt order and distractor sweeps separate.

### Planning costs

These are staged estimates. Measure D64 before committing to a larger run. The original sealed triplets took 903 s for V1 YOLOE FP32 and 960 / 978 s for World A1 / A5. The [older YOLOE B=1 ORT FP32 mean](results/batch/latency.csv) was 40.26 ms per image through NMS. The new head and instrumentation can change these rates.

| Proposal | Basis | T4 host | Separate CPU analysis | Scratch |
|---|---|---:|---:|---:|
| v1.17 | 10,000 quality + 20,000 timed + 1,500 warm-up calls. About 10 min quality and 14 min timed plus warm-up at v8s rates. | 0.5–1.25 h | 0.25–1 h | 10–16 GiB |
| v1.18 diagnostic | 3,136 calls, about 3.4 min at A1 rates before instrumentation and parity checks | 0.15–0.4 h | 0.1–0.5 h | 3–6 GiB |
| v1.18 vocabulary | Six settings × 5,000, about 33 min at A5 rates. A second distinct blank adds 5,000 calls, about 5.4 min and 3.3 GiB. | 0.7–1.3 h | 0.3–1 h | 25–35 GiB |

Estimates assume one compact winner record per location or a smaller ranked output, streamed diagnostic summaries and staged inputs. They exclude implementation, native export, queueing and retries. Run the small diagnostic before the full vocabulary test. If the endpoint bridge fails, resolve the graph change first. A detector contract failure in v1.17 need not delay that diagnostic.

## When to work in parallel

Keep one owner for v1.16 protocol design, the evaluator and the joint interpretation. CPU scoring of completed batches can overlap collection on separate resources once the input and output formats are fixed. Exclude interference from timed windows. Reproduce unexpected discrepancies on saved inputs before expanding the matrix.

After v1.16, the YOLOE-26 integration in v1.17 can proceed alongside v1.18 controls on the existing models. Split work when each side has its own outputs, code ownership and independent compute window. Rejoin to validate the new model against the shared protocol before extending any claim across generations. Use a single comparison whenever both sides would change the same reference, evaluator or measurement window.

- Share the source revision, image manifest, prompt order, category map, graph hashes and metric definitions. Give each run its own ID, writable output directory and plan hashes. Reuse archived predictions only when the input, decoding and cutoff contracts match.
- Keep T4 as the continuity baseline. Use an RTX 4090 for larger sweeps when available, an RTX 3080 for an optional architecture check, and L4 for deployment transfer. Small local checks can use a GTX 1060 where supported. Keep comparisons paired within each device before comparing effects across devices.
- Schedule builds and timed runs separately on each GPU. Check scheduler assignments as well as active processes. Record the runtime, effective precision settings, negotiated PCIe link and host load. Flag contention and rerun affected blocks.
- Publish scripts, input sources and checksums, compact measurements, attribution and figure recipes. Keep host identifiers, private paths, datasets, weights, embeddings and serialized engines local. See [reproduction](REPRODUCE.md) and [usage notes](NOTICE.md).
