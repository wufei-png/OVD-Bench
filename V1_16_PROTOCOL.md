# OVD-Bench v1.16 · Paired detection changes and T4 batching

**Approved core · 2026-12-25 · design baseline `e216bc1`.** Run all 50 configurations on 5,000 images, including K=5, and three timing rounds at B=1/2/4. Exclude the reduced and optional scenarios below. Freeze this document and the implementation together before formal collection. The run identity records the commit, protocol digest, inputs and executable hashes. Keep the pilot separate. Log deviations with their timing and reason.

### Execution record and replay

Use the [ordered IDs](results/paired/images.csv) and regenerate the manifest from the pinned archives. SHA-256 for the annotations is `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f` and for `manifest.json` is `fe2a971b1a138bea4995f1c610486da18c05ce87056b23576201c54659062316`. In order K=1/5/80 there are 10,777/13,519/36,335 eligible annotations on 2,693/2,969/4,952 images and 227/247/446 crowd annotations. One primary loss is 0.09279 per thousand. The landmark corresponds to 10.777 losses.

The ordered CSV SHA-256 is `8903e4a9eca1b5021ad380450d97fb9447596906a8f415f779754fcc3cf6b0cc`. For the manifest category object with string keys sorted lexicographically and compact JSON without a trailing newline it is `821f6527c7449bde1e4b8e05cd07ee67e050e705c188661e21f707ead45f397a`.

The pilot used the extracted historical runtime (OCI config `603ca84240581432fb1b62905b405cb90bc73aae6cf535aacc6ff417f53e5385`) on an isolated T4, driver 570.133.07, eight CPU equivalents, 64 GiB limit. The first attempt stopped at a TensorRT Myelin environment mismatch. The replacement pilot and formal runs leave `NVIDIA_TF32_OVERRIDE` unset to match serialized plans and verify `use_tf32=0` explicitly for ORT. No plan was rebuilt. Collect provider traces separately from timing. Extra B-graph placement checks use one untimed B=1 image per ORT graph. Compare the pilot and formal D64 raw hashes before associating pilot probes with formal outcomes.

Use the study dependencies, a directory containing `val2017/`, the annotation JSON, graphs, text, plans and `filter-80.so`, and a clean checkout. Run the following from the checkout, setting `INPUTS` to the absolute input directory. Use distinct, previously absent sibling paths for `PILOT` and `RUN`. Execute the pilot commands on the candidate implementation, commit after passing the gates, then set `REV` to the frozen commit for the formal run. A different runtime or binary requires its own identity.

```bash
export PROMPTS=80 OPENBLAS_NUM_THREADS=1
unset NVIDIA_TF32_OVERRIDE
export PYTHONPATH="$PWD:$PWD/model:$PWD/model/native"
NATIVE="$PWD/model/native"
REV=$(git rev-parse HEAD)
cd "$INPUTS"
g++ -shared -fPIC -O3 -ffp-contract=off -std=c++17 "$NATIVE/val_nms.cpp" -o val_nms.so
python -m unittest test_paired
python "$NATIVE/paired.py" inputs
python "$NATIVE/paired.py" init "$PILOT" "$REV"
python "$NATIVE/paired_collect.py" pilot "$PILOT"
python "$NATIVE/paired_collect.py" controls "$PILOT"
python "$NATIVE/val_probe.py" "$PILOT"
for step in score stats agreement trace; do python "$NATIVE/val_$step.py" "$PILOT" --pilot; done
```

```bash
python "$NATIVE/paired.py" init "$RUN" "$REV"
python "$NATIVE/paired_collect.py" quality "$RUN"
for model in world yoloe; do python "$NATIVE/paired_collect.py" timing "$RUN" --model "$model"; done
python "$NATIVE/val_memory.py" "$RUN"
for step in score stats agreement trace timing; do python "$NATIVE/val_$step.py" "$RUN"; done
```

Monitor the device and scheduler externally. Pass `--python` to `val_memory.py` for an explicit launcher. Score sealed groups independently with `--group` and rerun the unfiltered scoring command to verify seals and assemble the global table. Keep one writer per setting. Recover quality by repeating the same command under the original identity. Preserve partial directories for failure review. Use `category=0` for pooled counts. Signed shifts use variant minus reference. For box shifts pool the four padded coordinates per location. For hybrids the four binary indicators in order mean reference, variant scores only, variant boxes only, variant. The two endpoints must reproduce the original D64 annotation ledger.

The [roadmap](ROADMAP.md) sets the research and engineering questions. Both studies use the same images, annotations, decoder and evaluator. A single owner reviews the paired evidence together. CPU workers may score sealed shards on separate resources. Keep them off the timing host during measurement.

## What can be tested?

**Primary question.** Can an unused row cause a previously matched person to lose its match when the image, active text, weights, shape, execution graph and decoder stay fixed? Estimate the frequency on COCO val2017. The sole primary endpoint is the number of lost matches divided by all eligible person annotations for World `mask` → `zero_control`, ORT FP32, B=1, K=1, W=80, score ≥ 0.15, GT IoU ≥ 0.50.

| Prediction to challenge | Decision on this benchmark |
|---|---|
| Every reference match survives the intervention. | One verified loss falsifies preservation. Zero losses leave the risk on other images open. Gains cannot cancel a loss for this question. |
| The losses are confined to predictions falling below the score cutoff. | Trace the reference winner. A loss with the same location and class still above threshold on the other side requires an additional explanation. Check ranking, suppression, geometry and reassignment. |
| Repeating the first active row preserves the masked result. | Compare all active winners and boxes, ordered candidates, final detections and GT separately. Report the earliest disagreement even if AP is unchanged. Check whether repeat reduces losses relative to admitting zeros using the same masked reference. |
| When five labels compete, only scores and geometry change. | Test winning class at identical locations before thresholding and on jointly retained candidates. Count how often a switch reaches final detections and changed GT. Same-class rank exchanges remain a separate outcome. |
| B=4 gives more offline throughput than B=1 at acceptable quality. | Within each plan estimate the throughput ratio and quality deltas for 2 vs 1, 4 vs 1 and the incremental 4 vs 2. A slower size or a violated constraint can overturn the choice. Allow B=2, B=1, ties, unresolved comparisons and no feasible size. |

Only the first row has a primary estimand. The other rows are descriptive checks. Assess practical size against **one lost match per 1,000 eligible GT** as a proposed reporting landmark, chosen for interpretability before measurement. Report the estimate per 1,000 and whether its interval lies above, below or spans 1. Sparse or degenerate intervals cannot clear this landmark. It confers no deployment approval. Use explicit user budgets for deployment.

### Closest evidence and competing explanations

| Evidence | Implication for the experiment |
|---|---|
| [YOLO-World](https://arxiv.org/abs/2401.17270), the [Ultralytics attention implementation](https://github.com/ultralytics/ultralytics/blob/v8.4.23/ultralytics/nn/modules/block.py#L570-L617) and [YOLOE](https://arxiv.org/abs/2503.07465) | The tested World graph takes maxima over projected text before detection. The tested YOLOE detection branch uses text at its head. Compare within each implementation. Two checkpoints cannot establish an architecture effect. |
| [YOLO-World V2.1 training note](https://github.com/AILab-CVC/YOLO-World/blob/master/docs/update_20250123.md) | The authors report benefits from unmasked space padding and discuss background cues and masking the classification loss. An encoded space, a zero embedding, a zero logit and exclusion before a maximum are different operations. Either gains or losses are plausible here. |
| [LexiDet-OVD](https://arxiv.org/abs/2611.29851) | This preprint already measures lexical sensitivity with multi-instance box matching and confidence variation. Here inactive rows can never win a label. Holding the ordered active vectors fixed separates representation from lexical variation. |
| [Calibrate Once, Grow the Vocabulary](https://arxiv.org/abs/2611.20715) | This segmentation preprint studies score dependence when active names are added and uses a fixed reference bank to stabilize scores. It motivates checking both directions of score movement. Its calibration guarantee does not transfer to detection, inactive rows, NMS or GT assignment. |
| [Positive-Congruent Training](https://arxiv.org/abs/2011.09161) and [TIDE](https://arxiv.org/abs/2008.08115) | Adapt the direction of classifier regressions to persistent annotation IDs. Retain both sides of a detection reassignment. A stage trace describes a transition. It does not estimate a TIDE oracle contribution to AP. |
| [TensorRT determinism](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html#determinism), [profile choice](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-861/api/python_api/infer/Core/OptimizationProfile.html) and [local rebuilds](REBUILDS.md) | Check identical inputs, batch positions and neighbors separately. On COCO128, World opt5 rebuilds alone changed final IDs on 27–34 images. Keep one plan per comparison and identify it by hash. |

For the same incoming visual vector `v`, a zero row scores `v·b` and active row `j` scores `v·b + v·Wt_j`. The zero wins strictly when `max_j(v·Wt_j) < 0`. Repetition cannot raise that maximum in exact arithmetic. This gives a local check, with no monotonic prediction for later features or accuracy. Earlier blocks can change `v` in later ones.

The [attention ablation](ATTENTION.md) already identified the maximum mechanism on CPU. [Padding](PADDING.md) already showed that a repeat can preserve geometry while changing a mixed-precision winner. The possible contribution is a measured link from a fixed-graph intervention to annotation-specific losses, gains and conditions for persistence, including failures of simple remedies. Do not claim a new masking algorithm, a general OVD vulnerability or a universal safe fill. An interesting negative result would bound how often observable perturbations reach GT under this decoder.

The [COCO128 replay](GT_MATCHES.md) has 128 images for agreement, 126 with labels and 929 boxes. At the primary settings it found one loss among 254 people and 159 reference TP despite higher AP. Use these as regression fixtures only. The [earlier val2017 AP](EVALUATION.md#larger-evaluations) of 26.6386 and 21.4220 points came from separate dynamic-K TensorRT runs at 80 labels and score 0.15. Those aggregate values provide neither the new paired records nor a batch-graph baseline. This split has been used before. It is no independent external validation.

## Freeze the design

### Inputs and assignment

1. Use only the COCO val2017 JPEG and train/val annotation archives pinned by [open_setup.py](model/native/open_setup.py). Verify both archive digests. Extract val JPEGs and `instances_val2017.json` only. Publish hashes of the JSON, ordered file manifest and category map. Require exactly 5,000 unique annotation image IDs, equal to the JPEG ID set. Verify filename, dimensions, decode, JPEG hash, unique annotation keys and category membership. Report image, non-crowd GT, crowd and positive-image counts per scope before scoring. Include negative and unannotated images in the manifest.
2. Sort categories by original numeric ID and verify the names against [COCO order](model/vocabulary.py). Keep the original sparse IDs. K=1 uses `person`. K=5 adds `bicycle`, `car`, `motorcycle`, `airplane`. K=80 uses all names. Reuse the model-specific normalized FP32 `[1,80,512]` arrays and [graph hashes](results/study.sha256). Slice the prefix without re-encoding. Check finite values, dtype, norm within `1e-5`, row order and hashes. Only the first K channels compete, including when W=80.
3. Use [verify.preprocess](model/verify.py) with Pillow 11.3.0. Convert to RGB, resize bilinearly with the longer side at 1280, round each dimension as in Python, center with floor left/top offsets on RGB 114, divide by 255 in FP32 and materialize contiguous NCHW. Record dimensions, padding and tensor hashes. No augmentation. Use identical tensors within pairs.
4. Order images by ascending SHA-256 of the ASCII string `ovd-v1.16|` followed by the 12-digit zero-padded decimal image ID, breaking ties by numeric ID. Use this order for collection, grouping and sample selection. Preserve numeric ID order for COCOeval. Freeze and publish the lists before scoring. Contiguous groups of four nest two pairs and four singletons. Never reshuffle within a quality comparison.
5. **D256** is the first 256 images, **D64** the first 64, **D16** the first 16. D64 is the pilot, parity and raw-output sample. D16 is for feature probes. D256 is for the AP floor check and, if selected in advance, all reduced K=5 runs. These images remain in the main evaluation once. Pilot copies, warm-ups, repeats and probes never add observations. Inspect integrity and cost during the pilot without selecting thresholds, models or cases by effect size.

### One quality pass

World means YOLOv8s-worldv2. YOLOE means the detection branch of YOLOE-v8s-seg with its loaded detection layers retained. Use `ort32` for the FP32 graph, `ort16` for the mixed ONNX conversion and `trt16` for FP16 enabled on an FP32 graph. All have FP32 input and output buffers. Use one T4 for the paired runs.

| Set | Graph, conditions and direction | Configurations | Images evaluated | Calls |
|---|---|---:|---:|---:|
| A1 | World fixed mask graph, `ort32`, K=1, B=1. `mask` → `zero_control`, `mask` → `repeat_control` | 3 | 15,000 | 15,000 |
| A5 | Same three conditions at K=5 | 3 | 15,000 | 15,000 |
| V1 | Dynamic K, both models × three backends × `exact`, `zero`, `repeat`, K=1, B=1 | 18 | 90,000 | 90,000 |
| V5 | Same at K=5, `ort32` and `ort16` only | 12 | 60,000 | 60,000 |
| T | Dynamic B, both models × `trt16` × 1, 2, 4, K=W=80 | 6 | 30,000 | 17,500 |
| N | Dynamic B, both models × `ort32`, `ort16` × 1, 4, K=W=80 | 8 | 40,000 | 25,000 |
| **Full** | 36 single-image settings plus 14 batch-graph settings | **50** | **250,000** | **222,500** |
| **Reduced** | A1, V1, T, N full plus A5 and V5 on D256 | **35 full + 15 sampled** | **178,840** | **151,340** |

In the reduced design the full component alone costs 175,000 evaluations and 147,500 calls. Sampling removes 71,160 B=1 calls. It forfeits full-set evidence on multi-label competition, shared-person behavior at K=5 and rare changes in four additional classes. Choose scope before opening outcomes. Preserve T including B=2 and both numerical controls. Drop optional work first.

- **A.** Use the same [mask graph](model/native/mask_export.py) and session throughout each triplet. Zero-fill rows K through 79 for the first two cases. `keep` passes only active rows for `mask` and all rows for `zero_control`. The four `Where` nodes at blocks 12, 15, 18 and 21 replace excluded logits with negative infinity before `ReduceMax`. Check the other input bytes are identical. `repeat_control` enables all rows and duplicates row 0 in spare slots. Its comparison with `mask` changes both fill and mask. Compare it with `zero_control` for fill alone. Rotate triplet order by image index.
- **V.** Within each model, backend, K and graph, use `exact` at W=K as reference for both padded W=80 cases. This changes width and possibly kernel selection. Pair `zero` → `repeat` to hold width fixed. World `ort32` A versus V at matching fill is a graph check only. Keep K=5 pooled counts, class-specific counts and `person` alone with all five channels still competing. K changes both active content and spare rows. Avoid a causal K trend.
- **T and N.** Share a single `[1,80,512]` input across each batch. Use each model's own B=1 on that batch graph and backend. Keep one serialized plan per model for all T sizes. Report `ort32` → `ort16` and `ort32` → `trt16` at matched B=1 and 4 separately as execution changes. Graph conversion, runtime and plan selection can contribute. Dynamic-K B=1 cannot substitute. There is no joint dynamic B and K export, heterogeneous vocabulary batch or padding-by-batch estimate.

## Collect once and replay

**Quality path.** Keep the existing direct 0.15 GPU selection, single-image for A/V and batched for T/N including B=1. Copy borrowed rows before reusing the workspace. On that same synchronized output read `net.output.numpy()` outside timing. Validate `[B,4+W,33600]`, finite values, valid scores and geometry. Compute the maximum and first winning class over only K active rows at every location, including zero scores. Retain **all 33,600 locations**, with no pre-NMS cap. Store dense FP32 `cx,cy,w,h,score` and `uint8` class planes in location order. The index is implicit. Keep direct candidates and their final results separately for verification. Stream by shard.

This is a zero-floor archive for replay. It needs no change to the deployed CUDA cutoff. `select_batch(..., threshold=0)` is a possible optimization after proving identical records and retaining raw finite-value checks. Saving only winners prevents later reclassification from runner-up scores. On D64 also preserve the unmodified active score planes and boxes for every condition. Record top-two labels and gaps where K > 1. K=1 has no runner-up.

**Offline decoder.** Reconstruct seven FP32 fields in ascending location order. Apply `score >= np.float32(cutoff)` before [class-aware NMS](model/native/postprocess.py). Use stable descending score order, then earlier location on ties. Suppress only when same-class intersection exceeds `0.45 × union` in padded coordinates. Keep equality. No preselection by top-k. Restore boxes with [boxes_for_image](model/native/quality.py), subtract actual offsets, apply distinct inverse x/y scales in FP64, clip and drop nonpositive clipped boxes. Log drops. Map the active index through the original COCO ID list exactly once. Retain location and rank through conversion.

**Parity gate.** Require exact ordered field equality, including scores and boxes, between direct selection, NumPy and replay at 0.15 on D64 for every configuration, then compare the saved direct and replay paths on every image, before and after NMS. Verify identical restored rows and matches. A mismatch blocks pooling. Reproduce on the identical output, isolate selection, serialization and NMS, preserve the direct observations and fix or separately budget a new pass for affected configurations. Never infer direct results from a failed replay. An authentic difference between two treatments is an outcome.

**Two AP regimes.** Compute AP, AP50 and AP75 on the 0–100 scale at 0.15 and 0.001 for every setting. Use COCO's ten IoUs from 0.50 to 0.95, all areas, maxDets 100. Label both cutoffs and the one-label decoder. On D256 replay 0.0001 against 0.001 and report paired AP and AR100 differences, newly matched GT and detection density for every setting. Flag any additional TP, or an absolute AP or AR change ≥ 0.05 points. Keep the planned floor and disclose truncation even if differences are small. A subset check cannot certify full recall. A wider replay needs a separate CPU estimate. Avoid applying Python greedy NMS to all 33,600 locations at zero.

### Outcomes

Run [COCOeval bbox](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) with pycocotools 2.0.7, explicit image and category IDs and `useCats=1`. Score each complete scope after combining shards. Use all-area `evalImgs` at maxDets 100 **per image and category**. Keep its score ordering, crowd matching, `gtIgnore` and `dtIgnore` semantics. Exclude ignored GT and ignored detections. Count unmatched nonignored detections as FP even in negative images. Join by `(image_id, category_id, annotation_id)`, never by per-run detection ID. Independently check eligible keys and both marginal TP totals.

| Reference / variant | Matched | Missed |
|---|---:|---:|
| Matched | C, retained | L, lost |
| Missed | G, gained | M, missed both |

Pool first. `N = C + L + G + M`, reference TP `C + L`, variant TP `C + G`. Report raw counts, `L/N`, `G/N`, `L/(C+L)`, recall change `(G−L)/N`, FP on each side and signed ΔFP, plus numbers of distinct images with losses, gains and both. Use undefined for zero denominators. Count a retained annotation once even if the winning detection changed. Show those replacements and identify losses and gains on the same image separately.

- All pairs use score 0.15 at GT IoU 0.50 and 0.75. **Only A1 and A5** cross `{0.15, 0.16, 0.20, 0.25, 0.30}` with `{0.50, 0.75}` for all three conditions. Recompute filtering, matching and reference TP at each cell. Show all ten cells per contrast with fixed NMS IoU 0.45. Track individual annotations changing direction between cells. Keep 0.151 on COCO128. No selection by best cell or repeated primary tests.
- At 0.15 report the fraction of **all** images with any unmatched final box. Follow [the existing direction](PADDING.md#how-to-read-the-data) in padded coordinates. In stable variant score order take the highest-IoU unused same-class reference at IoU ≥ 0.50, breaking equal IoU by reference order. Show matched count and both unmatched counts. Both empty means agreement, one empty means disagreement. Repeat without the class constraint and report different-label matches as possible relabeling. A class change at one fixed location is a separate direct observation.
- Report pre/post `(location, class)` set differences, ordered-record changes, count differences, overlap of surviving boxes and signed/absolute score and coordinate shifts on shared IDs. Give denominators, median, P95 and maximum absolute shift, including all-location comparisons separately from threshold survivors. A missing shared set gives undefined shifts. Cross-tabulate changed final IDs and unmatched geometry against any GT loss/gain, including GT changes with stable IDs.

### Sampling uncertainty

The counts are exact for this manifest. Intervals describe sampling similar images conditional on these artifacts. For A/V resample whole images with replacement and retain all their annotations, classes and paired conditions together. For T/N use 1,250 intact contiguous four-image groups, including the corresponding B=1 and 2 calls. Use groups of eight for comparisons involving B=8. For a joint comparison use the largest shared grouping. Preserve the original nested groups. Resample neither individual boxes nor repeated calls as independent images.

Use NumPy PCG64 seed 11601 for 10,000 paired draws of pooled count ratios, net changes, FP per image, agreement and differences between treatments. Report 2.5th and 97.5th percentiles, valid draw counts and affected clusters. Mark intervals with fewer than ten affected clusters as fragile and with fewer than 95% defined draws as unresolved. Never use a collapsed zero bootstrap interval as a safety bound. Other endpoints are descriptive, with no family-wide significance claim.

For deployment AP deltas at 0.15 use 2,000 paired draws (seed 11602) for A1/A5 `mask` vs each control and for the three T contrasts per model. Keep other AP results as point estimates. Reuse per-image evaluation records with repeated occurrences and stable original numeric ID tie order. Equivalently clone each draw with unique synthetic image, annotation and detection IDs and consistent references. Validate the optimized accumulation against cloned COCOeval draws including a repeated image, equal scores and missing classes. A duplicate `imgIds` list is deduplicated. Average over represented classes common to the pair in that draw, report changes in support and undefined draws. Never average shard AP.

One lost GT changes the primary estimate by `1/N`. At the proposed landmark expect `N/1000` losses in a hypothetical population with that rate. Compute both using actual eligibility before examining predictions. If `N < 10,000` even ten losses would exceed that landmark, with potentially fewer distinct affected images. For independent images with any-loss probability `p`, the chance of seeing at least one is `1−(1−p)^5000`, about 39.3% at 0.01% and 91.8% at 0.05%. A net effect requires separate consideration of both directions and clustering. With zero affected independent units the one-sided 95% upper bound `1−0.05^(1/n)` is 0.060% for 5,000 images, 1.16% for D256 or 0.239% for 1,250 groups **on the corresponding unit**. They cannot bound loss per GT. Report concentration by image, the largest image contribution and leave-one-affected-image-out range for the primary estimate. Avoid equivalence claims from scarce events.

## Trace a change

Preserve the full population of transitions, including no change. For every loss start from the reference detection that matched the annotation. For every gain trace the variant detection in reverse. Join that location through both outputs and record its alternatives in the image. Tabulate the first failed step in the following order, with co-occurring changes in separate flags. Repeat for both GT IoUs and the A grid.

1. **Selection.** Check whether the winning class changed, then whether the winner passed the inclusive score cutoff. Report both scores, signed cutoff distances and both boxes. Where full scores exist, record the old class score on the other side, runner-up, gap and ties. A missing class score stays unknown.
2. **Ordering and NMS.** Record rank and tie changes, first suppressor ID, relative score, mutual IoU and distance from 0.45. Follow the suppressor if it changed too. An earlier missing candidate can free a later one.
3. **Evaluation.** Check clipping, positive area, per-category rank at 100, ignore status, IoU to the same annotation and competing matches in COCOeval order. Report signed IoU margins and mutual prediction IoU. Separate a GT boundary crossing from reassignment, including unchanged detections assigned to another GT. Keep an unresolved category if the recorded stages cannot explain the transition.

For D64 replay identical raw arrays through both selection implementations. Separately recombine the observed score planes and box planes in both directions and replay from class choice onward. Report which changes persist with one component fixed and which require their combination. These hybrids diagnose decoder sensitivity and are not detector outputs. On D16 for A1 and A5 expose pre-mask logits, active maximum, best inactive margin, strict wins/ties, sigmoid gate and gated features at the four blocks. Stream summaries and preserve selected spatial examples. Adapt [the probe](model/native/attention.py) to the existing `keep` graph. Verify full uninstrumented outputs against the probed graph for each condition before linking a trace. If probing perturbs results, report it separately and stop the causal account at observable outputs.

The same-graph switch identifies the joint effect of four exclusions on these executions. A high win rate does not identify the responsible block. Do not assign kernel causes from mixed precision, plan hashes or unchanged tactic names. Compare with same-plan repeats and the K=80 no-op controls. For illustrations take up to the first three distinct images in manifest order for loss only, gain only, both and stable GT with changed predictions per A contrast at the primary thresholds. Also show the first threshold reversal if present. Label this outcome-selected review. Use saved data only and show empty strata. A random probe sample may contain no losses.

Only revisit a predictor if harmful events are sufficiently dispersed to permit held-out validation and a selective policy could improve on exact K, always repeating or always masking. Require a gain over score distance, class gap and NMS boundary proximity without a reference pass, including extraction and intervention costs on held-out prompts and another implementation. No predictor training or new block ablations in this study.

## T4 measurement

Use [the batch contract](BATCH_INFERENCE.md#what-the-clock-includes) with one caller, one execution context, one CUDA stream for TensorRT execution and serialized per-image CPU NMS. Use the same `trt16` batch plan as the quality pass at min/opt/max 1/4/8 for each model. Optimum 4 is the build tuning point. Hold GPU, host CPU affinity and quota, software, thread counts, clocks policy, power limit, input order, filter binary and plan fixed. Record actual clocks, temperature, power, throttling, PCIe generation and width under load, memory, process list, CPU load, scheduler allocation, restarts and timestamps. Time models separately. No builds, probes, low-floor scoring, competing GPU work or concurrent CPU scoring in the timing window.

1. Use 125 contiguous blocks of 40 images, each reused for three rounds. For zero-based block `i` and round `r`, rotate `[1,2,4]` left by `(i+r) mod 3`. Reverse the starting list on odd blocks before rotation to balance direction approximately. Keep the same members, grouping and order for every size. Bind once per block/round/size, upload the first B images, run three untimed warm-up calls, then time `40/B` synchronized calls. Use a bounded host buffer. Record every member and slot.
2. Start `perf_counter_ns` after input upload and device synchronization. Record `ordered` after inference, synchronization, mapped GPU selection at 0.15, readback and CPU restoration of location order. Stop `nms_end` after the last CPU NMS. These are nested. Exclude decoding, resize, upload, text preparation, binding, warm-up, queueing, logging, validation and scoring. Check all timed candidates and final outputs exactly against the corresponding direct quality records outside the timer.
3. Across two models this adds **90,000 timed image evaluations, 52,500 timed calls and 6,750 warm-up calls** (15,750 warm-up images). Each model contributes 15,000 / 7,500 / 3,750 timed calls at B=1/2/4. Report `images / sum(seconds)` and whole-call P50/P95 by size and stage using linear quantiles. Use `nms_end` for decisions. Include block totals, paired wins, ratios, P95 differences, order and round trends. Never divide a latency percentile by B.
4. Resample 125 paired blocks, keeping all rounds, calls, positions and sizes in each sampled block. Recompute throughput ratios and pooled call percentiles for 10,000 draws with PCG64 seed 11603. Give percentile 95% intervals and round ranges. Check sensitivity to temporal drift by also grouping five consecutive blocks. Repeats measure timing variability on reused images. A single plan and device provide no build or device variance estimate.
5. Flag a foreign GPU process, scheduler reassignment, device error, thermal slowdown, restart or changed CPU quota. Keep logs and exclude a contaminated **whole matched block**, never an individual slow call. Repeat the complete block once under restored conditions. Persistent contention or reproducibility failure blocks a clean comparison. Report attempted and retained blocks and unfiltered results. Do not trim tails.
6. Measure VRAM separately for each model and size in three fresh processes, one at a time. Load only that plan and allocate only that size. Use one D64 sweep after three warm-ups per process. Record device idle baseline, process usage after load and bind, warm steady usage and peak from process start through inference and NMS. Poll NVML at 10 ms, log actual cadence and synchronized allocation checkpoints, include context and filter allocations, distinguish host pinned memory. Report absolute and baseline-adjusted sampled maxima and ranges. Sampling can miss brief peaks. Treat a close hard memory limit as unresolved without a stronger high-water measurement. The 1 GiB workspace limit is not total memory.

**Decision rule.** Compare each size against its own plan's B=1 for deployment AP loss in points, `L/N` at 0.15 and 0.50, and fraction of images with unmatched boxes. Show gain and FP changes alongside. For each size publish the minimum budgets needed on those axes, P95 ms and VRAM MiB, plus throughput. Without budgets show point-estimate non-dominated choices per model, with uncertainty. Dominance requires no worse on every constrained axis and throughput, with at least one strict improvement. Mark overlapping or fragile comparisons. With budgets, show empirical feasibility and separately whether all upper interval limits and credible memory bounds fit. An unresolved limit cannot certify feasibility. Rank feasible choices by throughput and distinguish uncertain gains when the paired ratio interval includes 1. Intervals are marginal. Make no joint guarantee. This is offline work on a shared vocabulary, with no deadline, queue, drop or stream-capacity claim.

## Implementation and acceptance after approval

| Existing source | Reuse | Required change or check |
|---|---|---|
| [precision_study.py](model/native/precision_study.py), [study_report.py](model/native/study_report.py) | Binding, direct collection, paired comparisons, call validation | Replace 128-image checks, fixed 4 × 32 schedule, implicit pair list, all-size memory allocation and single output names with manifest-driven shards and independent quality, timing and memory modes. Store every image, slot and attempt. |
| [quality.py](model/native/quality.py), [vocab_eval.py](model/native/vocab_eval.py) | Inverse letterbox, COCO order validation, official annotation reader | Avoid generated COCO128 IDs, skipping unlabeled files, accepting an intersection or overwriting by model. Require exact coverage, active `catIds`, explicit empty results, per-GT joins, per-class FP and repeated-draw accumulation. |
| [vocab_export.py](model/native/vocab_export.py), [mask_export.py](model/native/mask_export.py), [vocab_trt.py](model/native/vocab_trt.py) | Separate K and B graphs, four verified mask targets, opt5 and opt4 plans | Check the exact detection branch, shapes, graph names, input types, profiles, flags, versions and hashes. No re-export by default. Exclude the historical mask TensorRT plan from A. |
| [open_runtime.py](model/native/open_runtime.py), [backends.py](model/native/backends.py) | Explicit GPU buffers, synchronized uploads, `keep` binding, raw output | Check rebind after changes in K, B, fill, input address or mask. Separate dense winner extraction from `candidates()` fixed at 0.15. Capture provider placement and options. |
| [filter.cu](model/native/filter.cu), [path_b.py](model/native/path_b.py), [postprocess.py](model/native/postprocess.py) | First-class ties, restored location order, stable class-aware NMS | `run_open` fixes 0.15. `select_batch` takes a threshold and returns borrowed arrays, including at B=1. Copy before reuse. Keep deployed code unchanged unless an actual parity defect is found. Validate any faster offline decoder against the reference. |

**Environment gate.** Target the [study stack](REPRODUCE.md#padding-and-batch-study-environment) and [pinned container](Dockerfile). Record actual image digest, driver, GPU model, CUDA, cuDNN, TensorRT, ORT, ONNX, Python, NumPy, Pillow, pycocotools, compiler and filter hash. Use `PROMPTS=80`, ORT CUDA with HEURISTIC and four intra-op threads. Set and verify ORT `use_tf32=0`, record `NVIDIA_TF32_OVERRIDE` and builder flags. T4 has no TF32 execution path. Do not infer FP16 execution of every op or recover unknown build options from a plan hash. For new builds record TF32 disabled, FP16 enabled, optimization level 1, 1 GiB workspace, profile and warnings. Check actual node placement on an untimed trace, including CPU fallback.

Reuse trusted matching plans only on the original compatible T4 host and SDK after deserialization, shape checks and same-input tests. Otherwise plan one replacement per affected graph, give it a new ID and recollect all paired conditions that depend on it. A rebuild changes the experimental artifact. Do not silently combine old and new results. Independent builds and profile optimization stay in v1.21.

### Release gates for the experiment

1. **CPU fixtures.** Exercise empty and fully dense locations, first-label and equal-score ties, scores immediately below, at and above each FP32 cutoff, inactive winners, class changes, NMS IoU equality and both sides, same vs different classes, odd padding, rectangular images, clipping, sparse IDs and two competing GT. Test crowd, ignore, exact GT IoU boundaries, the 100th and 101st detections and identical totals with reassignment. Check `C+L+G+M=N` and compare TP/FP and AP to standard COCOeval.
2. **Empty and missing.** For complete all-empty predictions construct an indexed empty COCO result retaining all original images and categories. `loadRes([])` fails on 2.0.7. Expect zero TP/FP/AP with eligible GT. Preserve misses on partially empty images and FP on GT-negative images. No eligible GT means undefined AP and rates with that denominator. Test missing, duplicated, corrupt, truncated and wrongly keyed shards as errors. Verify mixed empty shards equal a single full evaluation and duplicate bootstrap draws survive.
3. **Historical regression.** Reproduce [archived matches](GT_MATCHES.md#replay-from-local-candidates) and [ties](PADDING.md#ties-with-five-active-prompts) when their digests match. Check 149/203 gains at 0.15 and 0.75 and loses at 0.25 and 0.50, 389 loses distinct people at K=1 and 5, and 110 trades GT at K=5. Preserve unknown below-threshold scores on 389 and 623. Check same-class ties on 294 at K=1 and 315/589 at K=5, and the opposite GT 0.75 changes on 257/532 with stable final IDs. Historical fixture IDs do not transfer to val2017.
4. **D64 pilot.** Run all settings once outside the formal pass. Check parity and repeat the same input, plan, shape, slot and neighbors once after rebinding. For every V graph and the A graph run all three fills at K=W=80 as no-ops within that graph. Require exact candidate equality for no-ops and repeatability, and investigate any raw difference. Do not require equality across graphs. For T at B=2 and 4 use one all-identical batch per focal image to check slots, then keep each focal image in its original slot while cyclically replacing neighbors from the next group. Inspect all affected positions against the original. A neighbor effect is an outcome. Same-input instability blocks deterministic attribution. Record actual times, RAM, candidate density, disk rate and projected totals before scaling up.
5. **Coverage and recovery.** Shard on complete groups, target 200 images per shard. Carry a partial group across boundaries. A synthetic nondivisible final group must fail explicitly for a fixed-B run, never silently change B, repeat an image or drop a tail. The proposed totals are divisible by all selected sizes. Write temporary files, verify checksum and member list, then atomically seal a shard. Resume only matching complete shards. Retain failed attempts and retry a transient error once on the same inputs and artifact. Stop on recurring failure, unexplained drift, a changed endpoint or a projected overrun. No imputation or selection of the better attempt.
6. **Reconstruction.** Use separate run IDs and immutable manifests for config, graph/plan, input, device, environment, sample, seed, schedule and code. Link each quality record to image, call, slot, condition, raw digest and status. Keep direct rows, dense winners, diagnostic planes, matching ledger, timing calls and failures separately. Verify one successful record per expected image and configuration, equal keys in every pair, exact scheduled call totals and no unexpected records. Rebuild tables from sealed artifacts, check integer counts exactly and AP within `1e-6` points before rounding. Publish commands, manifest hashes, compact counts, uncertainty, counterexamples and limitations. Keep data, binaries, embeddings, large traces and host identifiers private. Empty or contrary results qualify when the checks pass.

## Compute and storage envelope

These are planning scenarios. No new inference, engine build or end-to-end measurement underlies them. Use one T4, local persistent scratch and an eight-core scoring worker with 64 GiB available, limiting concurrent COCOeval jobs by measured RAM. Budget serial wall time until the pilot shows where overlap is safe. Exclude implementation time, scheduler waits, failed attempts and external transfer stalls.

### Baseline arithmetic

For each quality configuration multiply image count by [historical `nms_end` mean ms per image](results/batch/latency.csv) at the same model, backend and B. Divide by 1,000 for seconds. The CSV already divides by B. For A and V use B=1 at K=80 as a proxy. Those graphs, widths, image densities and the forthcoming acquisition path differ. [Dynamic-K medians](results/open/precision-summary.csv) use a different timer and serve only as a scale check.

| Historical-rate proxy | A1 | A5 | V1 | V5 | T | N | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full, seconds | 674.7 | 674.7 | 2,228.9 | 1,911.7 | 295.5 | 1,263.4 | 7,048.9 |
| Reduced, seconds | 674.7 | 34.5 | 2,228.9 | 97.9 | 295.5 | 1,263.4 | 4,594.9 |

T alone adds `3 × 295.47 = 886.4` seconds of timed work beyond quality plus about 150.5 seconds of warm-up at the same rates. B=2 quality across both models accounts for 97.9 seconds of T. The [older fixed-vocabulary JPEG pipeline](results/80/throughput.csv) took about 41, 49 and 68 ms/image serially for TensorRT, mixed and FP32 respectively. Those timings include inference. Do not add them to the detector rows.

The diagnostic allowance includes two D64 passes (5,696 calls), seven no-op triplets (1,344), two T slot/neighbor checks per focal image and size (512), six D16 probe conditions (96) and 18 memory sweeps (672 calls plus 54 warm-ups). That is 8,374 calls beyond the quality and timing schedules, before runtime initialization or retries. Compare D16 probes to the D64 uninstrumented captures. Count 0.15 parity checks as postprocessing on the same forward output.

### Projected elapsed time with compatible plans and staged inputs

| Stage | Full hours | Reduced hours | Assumption to replace in the pilot |
|---|---:|---:|---|
| Verify inputs, environment, binary and staging | 0.25–1 | 0.25–1 | Existing data and image, local checksums and copies |
| Pilot, repeats, diagnostics, memory and session setup | 0.25–0.75 | 0.25–0.75 | D64 single sweep proxy 90 s, plus repeat, controls, D16 probes, cold starts and isolated processes |
| Quality inference through direct NMS | 1.57–2.55 | 1.02–1.66 | 0.8–1.3 times the proxy to allow for shape and runtime differences |
| Quality JPEG preparation and upload | 0.28–0.90 | 0.21–0.68 | 9–30 ms per decode/resize and 1.5–4 ms per image upload. Reuse one upload per A/V triplet, one decode per T/N model/backend across sizes |
| Raw readback, validation, packing and write | 0.42–1.74 | 0.30–1.25 | 6–25 ms per evaluation including NumPy and direct comparisons, sustained sequential writes |
| Separate T timing, warm-up and host work | 0.40–0.90 | 0.40–0.90 | 0.288 h proxy plus block preparation, synchronized upload, binding and verification |
| Offline replay and COCOeval | 0.8–4 | 0.6–3 | Four effective CPU workers. Allow roughly 40–220 ms of CPU per evaluation across cutoffs and scoring, including the D256 check. Density can dominate |
| Resampling and matched traces | 0.5–3 | 0.5–3 | Cached image records, vectorized pooled draws and AP accumulation. Full COCOeval per draw would invalidate this allowance |
| Integrity audit and report regeneration | 0.25–0.75 | 0.25–0.75 | Read sealed shards and regenerate counts and tables |
| **Serial sum** | **4.72–15.59** | **3.78–12.99** | Roughly **5–16 h** or **4–13 h** staged, including about **3–7** or **2.2–5.3** T4 host hours from pilot through timing |

The preparation model gives 90,000 decodes and 130,000 image uploads for full quality, 66,280 and 106,280 for reduced. If each condition decodes independently, add up to 160,000 or 112,560 decodes respectively. The streamed full output readback is `4 × 33,600 × sum_images(4+W)` bytes, about 2.30 TB or 1.69 TB of device-to-host traffic. Discard inactive scores after validation. Profile each stage independently on D64 and the first sealed shard. Project low-floor replay using observed candidate and survivor counts per scope. Test a small fixed number of AP draws and multiply by the planned count. Reforecast before proceeding if the ceiling is at risk.

**Cold setup.** Allow an additional 0.5–2 h for a missing runtime image, dependencies and COCO archives under reasonable network conditions. Compute transfer time from bytes divided by observed throughput and add unpack time. A blocked registry or unavailable GPU has no bounded wait. The [18 historical vocabulary builds](results/rebuilds/builds.csv) took 3,791 s total, median 207.5 s, range 199.3–235.7 s. Four eligible plans are two dynamic-K opt5 and two dynamic-B opt4. If none can be reused, allow another 0.3–0.5 h for four serialized builds and validation. Batch build times are extrapolations. No mask plan is needed. Suggested cold execution windows are **6–19 h full** and **5–16 h reduced**, excluding engineering and queue time.

### Storage and optional work

The dense record uses 21 bytes/location, or 705,600 bytes/image. It takes **164.3 GiB full** or **117.5 GiB reduced** before compression. A seven-FP32-field layout would take 219.0 or 156.7 GiB. D64 active outputs across all settings add at most 11.4 GiB with duplicate boxes. Budget a further 30–60 GiB for direct candidates, matched records, temporary shards, CPU intermediates, probe summaries and logs. Stream low-floor detections into scoring and retain the dense archive for regeneration. Reserve **at least 260 GiB full or 200 GiB reduced** on persistent scratch for one copy with headroom. A second full archive needs separate space. Keep image layers, dependencies and unpacking space separate, provisionally 25–45 GiB, plus about 3 GiB for COCO archives and extracted inputs. Verify actual free space, quota, image size and disk pressure before staging. Avoid the system volume and memory-backed scratch for archives.

| Extra work, excluded from core | Increment and decision |
|---|---|
| Direct recollection after failed parity | At most another 250,000 evaluations / 222,500 calls or 178,840 / 151,340. Allow about 2–4 h full or 1.3–2.8 h reduced through direct collection and validation, before rescoring. Retain sparse direct outputs. A second dense archive costs the full space again. Reprice only affected pairs first. |
| B=8 on T4 | Adds 10,000 quality images, 1,250 calls, 6.6 GiB dense and a 92.8 s direct proxy. Decide before timing. Rotate `[1,2,4,8]` over four rounds using the same rule modulo four. Timed images rise from 90,000 to 160,000, timed calls from 52,500 to 75,000 and warm-ups to 12,000 calls. Allow 0.5–1.5 h extra including memory, scoring and the added timing. A late decision requires a new matched timing sweep. |
| L4 compatibility check | Optional A1 on D256 with the same ORT graph, 768 B=1 calls and 0.51 GiB dense, about 35 s at the T4 proxy. Allow 0.25–1 h on a staged idle L4 including checks and replay. Verify TF32 disabled. No plan transfer or hardware ranking. |

Default to the full design without optional runs. If the budget is lower, remove optional work and use the reduced design before weakening parity, the primary endpoint or T4 controls. With no suitable storage or uncontended device, postpone collection. Keep prompt changes, new model families, independent profile builds, broader hardware comparisons and serving load in their [planned milestones](ROADMAP.md#later-milestones).
