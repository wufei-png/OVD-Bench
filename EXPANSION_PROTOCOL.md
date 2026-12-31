# Can competition alone predict which old hits disappear?

**December 29, 2026 · prospective protocol, T4 approval pending.** The commit introducing this document freezes the study on top of `60eb3c7`. Only input preparation has touched the 512 held-out images. [CPU development and novelty review](EXPANSION_CPU.md) · [Roadmap](ROADMAP.md) · [Sample](results/expansion/sample.csv) · [Input hashes](results/expansion/inputs.json)

## Estimand

On this single expansion, test exact agreement of two sets of lost objects. One valid forecast FP or FN at .50 refutes exact replay on the formal sample. Quantify the errors even after a counterexample. If both sets are empty, report zero observed disagreement when the reference has hits and close positive identification as uninformative. A tie in aggregate loss can hide disjoint sets.

| Fusion F | C=0 first argmax over 1–6 | C=1 first argmax over 1–7 |
|---|---|---|
| 0 · six admitted at blocks 12, 15, 18, 21 | 00 reference | 01 sealed competition-only forecast |
| 1 · seven admitted at all four blocks | 10 fusion alone | 11 full expansion and target |

For each IoU independently, fix S to the eligible old GT matched in 00, keyed by image and annotation ID. Let N=|S|. Let Dfc(g)=1 for a miss of g in cell fc. A changed matched location is a switch. Gains outside S stay in separate transition counts. Before any F=1 call, seal the explicit bit D01 for **every** g in S including zeros. Score against D11 with loss as positive. This is an annotated audit requiring GT and the excluded seventh score plane. A production box list alone lacks those inputs.

* Primary at .50. TP=(1,1), FP=(1,0), FN=(0,1), TN=(0,0) in (D01,D11) order. Report counts, images with predictions, actual losses and disagreements, precision TP/(TP+FP), recall TP/(TP+FN), FPR FP/(FP+TN), FNR FN/(FN+TP), FP/N, FN/N, and total disagreement (FP+FN)/N. Show improvement in error over predicting zero losses, (TP−FP)/N, as a descriptive sparsity check.
* Lfc=Σ Dfc/N with L00=0. Net additional losses FN−FP give the conditional fusion effect at C=1, L11−L01=(FN−FP)/N. The C=0 effect is L10−L00. The additive interaction is (L11−L01)−(L10−L00). Publish all eight (D01,D10,D11) patterns, including 000. Also report each cell's old TP deficit relative to 00, losses minus gains, on all eligible old GT. The two net counts answer different questions.
* Secondary at .75, and for interaction, strata, localization and new-label utility. Compare 01 and 11 on person TP, recall over eligible person GT, precision, gains/losses/switches, FP counts and FP/image. Give old and combined FP/image, 11−01 differences and combined increments over 00. Detector FP and loss-forecast FP have different units. Keep all images for cost, including negatives. This study measures mechanisms and tradeoffs. Policy selection would require prespecified tolerances.
* Use 10,000 paired image resamples from NumPy 1.26.4 PCG64 seed 20261229, drawing 512 manifest indices with replacement each time. Each index carries all GT, cells, strata and IoUs. Recompute pooled ratios, paired contrasts and counts per draw. Give marginal 2.5/97.5 percentiles and valid draws per metric. Denominator zero means undefined (empty CSV or JSON null), including in a resample. Drop just that metric in that draw. With zero valid draws the interval is undefined. A nonempty denominator with zero numerator gives zero. Report sparse or collapsed intervals with the underlying event and image counts. Resampling cannot discover unobserved events.
* A directional claim about net .50 losses requires at least 20 distinct images with any FP or FN and a paired interval for L11−L01 strictly on one side of zero. Otherwise mark direction inconclusive. This rule concerns direction, independently of the exact-agreement refutation. No population equivalence claim from a perfect sample. [Counts and resampling](tools/expansion_stats.py)

## Input audit and precision

Order the 4,952 VOC2007 test IDs by SHA-256 of ASCII `ovd-boundary-v1/<six-digit-id>`, tie by ID. Verify the pinned zip, all 5,000 COCO JPEGs against their manifest (including D64 development), and reject identical JPEG or decoded RGB hashes across sources and within the prefix. Reproduce the prior 256 IDs, JPEG, RGB and XML hashes. Use the next 512 from 002574 through 006227 in hash order, zero exclusions in this prefix. CPU fixtures use only the first 64 of the previous 256. Exact deduplication leaves possible related scenes and pretraining overlap. [Preparation](tools/expansion_inputs.py) · [Previous population](BOUNDARY_PROTOCOL.md#frozen-transfer-population)

Assign IDs 1–7 in the following order. Compare each category's XML status with its VOC Main test flag (+1 eligible, 0 difficult only, −1 absent). Verify filename, dimensions, coordinates and difficult ∈ {0,1}. The six old mappings also match the previous parser. Include truncated objects. Map inclusive XML to [xmin−1,ymin−1,xmax,ymax) and assign positive annotation IDs in sorted image ID and XML order within each sample.

| Word | Eligible GT | Difficult GT | Eligible images | Eligible with eligible person |
|---|---:|---:|---:|---:|
| dog | 57 | 2 | 48 | 12 |
| bicycle | 29 | 4 | 19 | 11 |
| horse | 45 | 8 | 33 | 29 |
| car | 129 | 45 | 79 | 20 |
| cat | 34 | 0 | 32 | 3 |
| bus | 22 | 8 | 17 | 3 |
| person | 426 | 66 | 199 | 199 |

Each side is eligible if it has any eligible GT, difficult-only if all its annotations are difficult, absent if it has zero annotations. Report the nine joint cells and three person margins. Of 168 images without eligible GT on either side, 162 have neither side annotated. The 11 person difficult-only images have ignore opportunities. Only the 302 absent images define the person-negative stratum.

| Old ∖ person | Absent | Difficult only | Eligible | Total |
|---|---:|---:|---:|---:|
| Absent | 162 | 3 | 120 | 285 |
| Difficult only | 2 | 1 | 5 | 8 |
| Eligible | 138 | 7 | 74 | 219 |
| Total | 302 | 11 | 199 | 512 |

At most 316 old GT on 219 images can contribute to S. The old support histogram for 0…7 GT per image is (293,164,36,7,4,6,1,1). Transferring the [historical](BOUNDARY_RESULTS.md#h4--propagation-and-matching) .50 hit fraction h=146/175 gives about 264 hits as a planning scenario. Even independent Bernoulli trials with N=264 have a worst-case Wilson 95% half-width of 5.99 percentage points. Precision and recall depend on the much smaller predicted and actual loss counts. At denominators 5, 10, 20 and 50 the corresponding half-widths are 33.0, 26.3, 20.1 and 13.4 points. Clustering can further reduce precision.

For sensitivity only, suppose each eligible old GT independently becomes a reference hit with probability h and each hit disagrees with probability d. For image i with kᵢ targets use qᵢ=1−(1−hd)^kᵢ. Sum coefficients of degree ≥20 in ∏ᵢ(1−qᵢ+qᵢz) for the chance of reaching the image gate. At d=3%, 5%, 7.5%, 10% the expected counts of discordant images are 7.80, 12.88, 19.11, 25.21 and the chances are 0.011%, 3.31%, 44.99%, 89.49%. The interval gate further restricts directional claims. These scenarios assess resolution only. Keep 512 even with sparse losses.

## Execution and seal

1. Pin one YOLOv8s-worldv2 checkpoint and its [audited graph](BOUNDARY_PROTOCOL.md#estimand-and-graph-audit), matching s and s-tap digests. Use B=1, 1280² letterbox, W=80, ORT 1.20.2 CUDA FP32 HEURISTIC, TF32 off, four intra-op threads, one dedicated T4. Preserve Python 3.10, NumPy 1.26.4, Pillow 11.3.0, ONNX 1.16.0, pycocotools 2.0.7 and [decoder hash](results/paired/identity.json). Record checkout, input and launcher digests, device, driver, placement, restarts and run identity before interpretation.
2. Use the pinned world.npy normalized rows in order. The historical CLIP bank supplies the six token sequences, person is [49406,2533,49407] padded to 77. Rows 8–80 are literal zero, always masked. The same 80 row bytes including person enter both states. Only the seventh keep bit changes across F. Compute all score planes. C selects the prefix **before** first argmax. For every image first run the historical six-label Mask control (excluded empty embedding in slot 7), ordinary F=0 and probe F=0. Check all four boxes and six old score planes bytewise against control. At both F states require finite outputs and ordinary/probe byte equality on all 84 planes. Archive boxes and seven scores at all 33,600 locations plus hashes, timing and compact probe summaries. [Collector](tools/expansion_collect.py)
3. Decode independently at C=0 and 1 with first tie winner, inclusive FP32 .15, stable descending rank in location order, class-aware greedy suppression for IoU >.45 in padded coordinates, original restoration and clipping, positive-area survivors, 100 detections per class. Match afresh at inclusive .50 and .75, eligible before difficult, later XML entry on equal IoU, single-use difficult ignore with ordinary IoU. Retain ordered bytes, ranks, first suppressors, restored rows, assignments and old/new FP. [Decoder](tools/expansion.py) · [Matcher](tools/boundary_voc.py)
4. Close the entire 512-row forecast.jsonl read-only with SHA-256 binding 00, 01, dense array hashes, endpoint forecasts and per-GT bits. Before admission, a separate host must check complete IDs, digest, absence of observations, log digest and UTC independently and return that digest atomically as `receipt`. Require receipt within 300 s and rehash before opening observed.jsonl. Only then run ordinary and probe F=1 for all images in the same order and decode 10/11. Recheck the seal at completion. Keep collection logs and the independent receipt. CPU development uses a local ordering check.
5. Rebuild the four decisions from dense archives, check sealed predictions and compare matching with COCOeval independently for old and person after competition. For each forecast error trace winners, scores, threshold, ranks, suppressors, geometry and assignments. Re-match scores-only and boxes-only hybrids of 01 and 11. At the retained side's location swap just the GT class score in each direction. Treat hybrids as decoder diagnostics. [Replay](tools/expansion_report.py)

## Three distinct predictions

* **Endpoint.** At t=1 use actual excluded FP32 person logits > best old logit on F=0 inputs. Seal the earliest block with any strict win and the entire (head,y,x) set there. Compare with the observed first direct wins at F=1, checking effective maxima and byte-stable incoming vectors and active logits through that block. Earlier maxima, gates and gated outputs must agree. With no win require final raw parity. Record ties, empty sets (block 0), exact-set agreement and every differing coordinate tagged by block. All finite cases predict, with zero abstentions. Compare accuracy to constant 12 using paired resampling. Balanced accuracy is undefined for one observed class or a draw missing an observed class. Require a positive lower 95% bound on improvement to claim additional block information. Close a saturated comparison as uninformative.
* **Path.** From excluded logits compute the [affine surrogate](BOUNDARY_PROTOCOL.md#estimand-and-graph-audit) in FP64, starting at the unnormalized mean of the six old rows. Retain the smallest positive-slope ratio and every minimizer, including a zero ratio. Null represents infinity. At equality the strict excess has yet to begin. This minimal design observes only the endpoint. The ray infimum is a reference calculation, with continuous FP32 onset untested.
* **GT.** Score D01 only after full decoding and assignment. A winning site can leave the gate or decision intact. A downstream location can lose a hit while keeping the same label. This endpoint check largely tests deterministic graph linkage. GT errors remain valid even under perfect site agreement.

## Stopping and cost

Stop on graph, input, software or placement drift, nonfinite data, failed control or probe linkage, failed upstream checks, seal failure or replay inconsistency. Preserve failure evidence. Scientific forecast errors remain in the sample. End at the prescribed images, label, operating point and checkpoint. Revisions after a validity stop need their own run identity.

Budget 512 × (1 control + 2 ordinary + 2 probe) = **2,560 calls**. At the previous mixed s/m collector's 0.134 s/call this scales to 343 s. Reserve **0.2–0.5 T4 hours**, **0.5–2 CPU wall hours**, 3–8 GiB scratch and 32 GiB available host RAM. Exclude queue, staging and retries. Reproject every eight images per phase including the first eight once. Pause above 1,800 s projected collection or 8 GiB projected ledger space. Record peak RSS and sampled VRAM. Ordinary and probe timings include synchronous copies. Separate control, ordinary, probe and residual wall time. Logical outputs comprise 26.92 GiB of ordinary-size results across all calls plus 78.22 GiB of probe taps streamed through the host. Dense storage totals 1.41 GiB plus headers. Transfer bytes are shape estimates. The CPU pilot and historical run supply planning inputs only.
