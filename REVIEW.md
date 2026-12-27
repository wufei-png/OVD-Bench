# Which detections can a threshold save?

**Independent review of v1.16–v1.18 · December 27, 2026.** On COCO val2017, an oracle choosing a separate cutoff for each category could keep at most **15,625 of 17,831** v8s hits after the 26s upgrade at the v8s false-positive budget. For World with encoded blanks it could keep **7,988 of 9,443** masked hits. Excluding blanks from block 12 alone kept **9,441** at slightly lower FP. These are three different interventions at GT IoU .50. The two oracle bounds below are new post hoc CPU results.

The scientific opportunity is to predict where an unused text row first alters a visual feature and when that perturbation can change a detection. The immediate deployment question is whether a policy using information beyond class and score can protect previously matched objects at acceptable cost. [Next experiments](ROADMAP.md#next-two-studies) · [Archive replay](REPRODUCE.md#frozen-archive-replay)

## A limit on threshold adjustment

Keep the reference at .15. For each IoU, form the set of nonignored annotations matched by that reference. A retained hit has the same image, category and annotation ID. Its box, score and winning location can change. Maximize the size of the intersection with the variant's hit set subject to **variant FP ≤ reference FP** over all 5,000 images. Use the original preprocessing, model, selected labels, order, suppression, global cap if present, clipping, COCOeval ignore rules and per-image/category maxDets 100.

Allow one inclusive cutoff in [.001, 1] or rejection of the whole category, applied **after** the model's candidate competition. The global rule uses one common cutoff. The class rule can spend FP unevenly and even abandon categories. Each row optimizes independently with full knowledge of all labels. Requiring the same policy at both IoUs, a minimum total TP, priority-class protection or a latency bound can only tighten these ceilings. The 90% target illustrates feasibility on this manifest.

| Reference → variant | IoU | Old hits | FP limit | Max retained, global | Max retained, by class | Minimum FP for ≥90% retained, by class |
|---|---:|---:|---:|---:|---:|---:|
| v1.16 Mask → Zero, K=1 | .50 | 7,272 | 2,660 | 7,203 | 7,203 (99.05%) | 1,610 |
| | .75 | 5,733 | 4,107 | 5,676 | 5,676 (99.01%) | 2,588 |
| v1.17 v8s → 26s, K=80 | .50 | 17,831 | 19,034 | 14,686 | 15,625 (87.63%) | 25,109 |
| | .75 | 13,377 | 23,292 | 10,404 | 10,957 (81.91%) | 346,507 |
| v1.18 Mask → Empty, K=5 | .50 | 9,443 | 6,405 | 5,689 | 7,988 (84.59%) | 9,974 |
| | .75 | 7,594 | 8,123 | 4,538 | 6,033 (79.44%) | Unreachable |

**How to interpret the bound.** On 26s at .50, reaching 90% at the old FP limit requires at least **423** more common hits than the best fixed class cutoffs. The corresponding gap for Empty is **511**. A monotone score transform per category followed by a cutoff only selects a prefix if it preserves the original tie order and leaves decoding fixed. A more expressive decision rule, an upstream intervention or a different budget is required for those targets. These exact in-sample optima provide rejection tests for a policy family. They supply no estimate of performance on new traffic.

**Why prefixes suffice.** A lower cutoff appends a suffix within each category. Greedy class-aware NMS processes the higher scores first, so new rows cannot suppress earlier survivors. The 26s ranks have already been chosen. Clipping drops empty boxes independently. Prefix truncation at 100 and greedy COCO matching preserve earlier assignments. Include a complete equal-score group at each threshold. Reordering ties, changing labels, suppressing across classes or scaling scores before Top-K would change the problem.

**Computation.** For each category sort the scores of detections matching old hits. At each distinct such score count all FP at or above it, including tied FP. New TP and ignored rows have zero cost and zero retention benefit. Collapse points with equal FP to their largest retention. Include the empty prefix. If category c offers pairs (h,f), the minimum FP to retain at least r old hits through c is

`D_c(r) = min over (h,f) of [f + D_{c−1}(max(0,r−h))]`.

Initialize with zero cost for zero required hits and infinity otherwise. The recurrence enumerates every nondominated combination because the category ledgers are independent after selection. The global calculation pools scores **before** counting prefixes. Category 0 in the curves denotes that pooled calculation. Categories with no reachable old hits contribute only the empty prefix to the class optimization. All their FP still count in the global curve.

[Summary](results/retention/summary.csv) · [Zero](results/retention/zero.csv) · [Upgrade](results/retention/upgrade.csv) · [Empty](results/retention/empty.csv) · [Extraction](tools/retention_inputs.py) · [Optimization](tools/retention.py)

## What survives even at the floor?

Start from old hits lost at .15. Lower **only the variant** to .001. Recovered and persistent partition that original cohort. Floor FP counts all variant FP at .001. The minimum cost for recovering any particular subset depends on its score ranks. The two IoUs define different matched sets.

| Variant | IoU | Lost at .15 | Recovered | Persistent | Floor FP |
|---|---:|---:|---:|---:|---:|
| Zero | .50 | 51 | 46 | 5 | 74,981 |
| | .75 | 49 | 25 | 24 | 77,886 |
| 26s | .50 | 2,247 | 1,767 | 480 | 1,017,796 |
| | .75 | 2,444 | 1,136 | 1,308 | 1,026,478 |
| Empty | .50 | 5,273 | 5,033 | 240 | 129,158 |
| | .75 | 4,302 | 3,409 | 893 | 132,824 |

The persistent count lower-bounds losses for every prefix policy in range. At .75 only 6,701 of 7,594 Mask hits are reachable with Empty. At .50 the 5,033 Empty recoveries include 4,124 changes of location. A score crossing is a useful trace, yet many other locations compete for the same object. [A1 events](results/review/decoder_events.csv) · [v8s and 26s ranks](results/endpoints/gt-0.001.csv) · [Empty flows](results/empty/flows.csv)

### Can selection alone restore the 26s misses?

For each persistent loss search **all 300** returned ranks including scores below .001, with the same class and restored nonempty coordinates. Count the first box meeting the GT IoU. Compute overlap against that one nonignored target before assignment. The [per-GT audit](results/retention/support.csv) records zero-based global and valid within-class ranks, with −1 for absence.

| GT IoU | Persistent | No qualifying box anywhere in 300 | First qualifies below .001 | Above floor, outside maxDets | Above floor, assigned to another GT |
|---|---:|---:|---:|---:|---:|
| .50 | 480 | **452** | 19 | 5 | 4 |
| .75 | 1,308 | **1,271** | 32 | 5 | 0 |

For the absent group, any filter or reranker restricted to those boxes and labels must miss the object. The remaining rows are opportunities. A box may be needed by several objects. Returning an additional row can displace another match or add FP. This audit describes geometric support, with no assumption that an uncapped detector would recover these hits.

At .001, 256/480 and 602/1,308 persistent misses were on images with fewer than 300 passing rows. Increasing the cap alone cannot bring in a new above-floor pair there under the same ordering. On filled images the tail is unobserved. At .15 **zero** images filled the cap. The [bus example](V1_17_RESULTS.md) at .001 / .60 identifies one actual exclusion at global rank 393 (one-based) and class rank 19. Removing the cap there gained one TP and 94 FP. Its local trade-off supplies a regression fixture.

## Reassessing the evidence

**v1.16.** With just one active label, Zero changed 96 GT decisions at .15 / .50, losing 51 and gaining 45, with −0.021 AP points. Only 60 changes recurred across the three fixed-width executions. Swapping a score field can change membership **and** priority everywhere. Reproducing 93 changes with a score swap therefore tells us little about a scalar cutoff. At equal FP, the oracle actually loses 69 old hits. The 50 configurations and within-plan batch stability make a strong replay baseline. The T4 YOLOE plan delivered 104.15 → 120.69 images/s from B=1 to 4 while whole-call P95 rose 10.32 → 35.22 ms. Queueing, encoding, different plans and concurrency require new measurements. [Paired experiment](PAIRED.md) · [Factorial decoder replay](V1_16_REVIEW.md)

**v1.17.** Keep the two rejections. The dense v8s box gate failed on 21/64 images. The separate holdout had two retained 26s score discrepancies above 0.0001. The diagnostic trace localized a numerical path on selected examples. The independently frozen FP32 ORT comparison changes model, text features and decoder together. At .15 the L4 gained 2.489 AP points [1.940, 3.103] and added 3.053 ms P95 [3.009, 3.088], moving 18.681 → 21.734 ms. A 20 ms endpoint constraint would exclude this 26s run. The five-fold FP fit gained 1,125 net TP with eight fewer FP, lost 3,146 old hits, exceeded FP in four folds and had negative net TP in 21 classes. Each fold uses a different threshold. Such a pooled result can exceed the single-global-cutoff maximum, as it does for Empty (5,692 vs 5,689 common hits). [D64](V1_17_D64.md) · [Holdout](V1_17_HOLDOUT.md) · [Trace](V1_17_SCORE_TRACE.md) · [Endpoints](V1_17_RESULTS.md) · [Budgets](V1_17_BUDGET.md)

**v1.18.** The 16 interventions isolate block effects on 196 selected images. Block 12 alone reproduced 79/96 primary Zero changes. On D64, Empty had fewer strict wins than Zero (741,936 vs 947,155) and far more primary losses (40 vs 0). Win frequency ignores margin and downstream sensitivity. Under Empty, 12 alone reproduced every primary loss on 5,000 images. Masking only 12 recovered 5,271 of 5,273, including 5,238 at the same location and only 483 byte-identical winning predictions. The remaining three blocks acted as a group in that comparison. A strict-IoU case required joint admission. The five-fold Empty cutoff recovered only 1,522 original losses. Fixed-width repeat and unnormalized mean matched every active FP32 byte at K=5. Full probes covered D64. Changing width and graph gave 128 images with changed decisions. Cyclic predecessor imbalance confounds the mask timing. [Block evidence](INVARIANCE.md) · [Decoder](EMPTY.md) · [D64](BLANK.md) · [Replication](BLANK_FULL.md) · [Closing review](V1_18_REVIEW.md)

## A falsifiable boundary for spare rows

Let a head see an incoming visual vector v, projected active text vectors aⱼ and a spare projection p. Its active maximum is M(v) = maxⱼ v·aⱼ. Exclusion preserves that maximum on a set V of reachable features exactly when p lies in every half-space v·p ≤ M(v) for v in V. For all possible v this is precisely the convex hull of the aⱼ. Convex averages satisfy the inequalities. Outside the hull, the displacement from the nearest hull point gives a strictly separating v. A finite data set generally permits more fills. Different heads can use different convex weights.

A shared affine text projection preserves an input convex combination. With identical active inputs, fixed shape and execution, value-only maxima as the sole coupling, and spare labels excluded before competition, unchanged maxima preserve the active path by induction in real arithmetic. A tied maximum can still change a returned index in an index-dependent operator. Repeating a row works on this path. Normalizing an average again, cross-row normalization, softmax attention, a width change or a downstream joint vocabulary operation each requires a fresh argument. With softmax even duplicating an active row can redistribute mass. Accuracy relative to GT is a separate objective.

**A prospective test beyond the hull.** Start at the unnormalized mean x₀ and move along x(t) = x₀ + t d toward a fixed alternative. In each head the spare projection is p₀ + t A d. On the Mask reference path compute

`t* = min (M(v) − v·p₀) / (v·A d)`

over all blocks, heads and spatial slots with positive denominator. An empty minimum is infinity. Through `t*` the original maxima remain valid. Above it, the earliest block in graph order violating an inequality sees the original incoming features, so a strict excess must occur there. After that block, downstream reference inequalities lose their predictive guarantee. This gives a crossing location and a testable bracket for a specific image and direction. Computing it from a reference pass is a diagnostic cost. A production fill with no need for context can simply repeat or explicitly mask every spare.

**Propagation.** For a fixed input let η be the positive part of the spare logit excess over M before scaling. A gate s·sigmoid(M/√dₕ + b) moves by at most |s|η/(4√dₕ). Multiply by the projected visual magnitude for the direct feature effect. For a state containing all live skip paths, a bound of the form `e_next ≤ L e + C max(η) + ρ` follows by inserting an admitted block at the reference input. L bounds the admitted block on the intervening states, C accounts for gate scaling and downstream mixing in the block, and ρ bounds implementation error. A future certificate needs justified bounds on all three. Observed discrepancies and fitted local derivatives support empirical predictions only. Cancellation, saturation and inherited changes explain why a strict win alone gives no lower bound on final error.

A score envelope ε protects membership when distance to the inclusive cutoff exceeds ε. Winner, relevant ordering and Top-K boundary gaps exceeding 2ε protect comparisons. Otherwise handle exact ties with the actual tie rule or abstain. Propagate box intervals through restoration and clipping. Check nonempty status, suppression overlaps around .45, GT admissibility and relative IoUs of competing matches, ignore priorities and truncation in greedy order. These sufficient tests protect discrete decisions. Bit identity is a stronger test. A numerical tolerance alone missed six images with changed decisions in the width comparison. [Attention implementation](https://github.com/ultralytics/ultralytics/blob/v8.4.23/ultralytics/nn/modules/block.py) · [Observed failures](INVARIANCE.md)

## Selection, reliability and cost

- **Top-K.** In the pinned multi-label path, first taking L positions by best class and then L pairs is equivalent to taking the global top L pairs when the boundary is strict. Every excluded position is dominated by at least L other position maxima. Test tie identities explicitly. Independent per-level quotas, one winner per location and changing scores before the cap can change the set. Of 7,026 extra classes on exactly shared boxes at .15, 758 matched at .50. Estimating their incremental value requires a fresh assignment after removal. [Upstream head](https://github.com/ultralytics/ultralytics/blob/v8.4.23/ultralytics/nn/modules/head.py) · [Label ledger](results/endpoints/labels.csv)
- **NMS.** A one-to-one head learns a different duplicate policy. Applying class-aware NMS to its own uncapped scores isolates a decoder effect. Comparing an actual one-to-many branch with NMS measures a joint head and decoder change. Deleting suppression in Empty restored 115/240 persistent primary misses in a targeted replay. A rollout needs reverse losses, duplicates and total FP as well. [Empty swaps](EMPTY.md)
- **Calibration.** Estimate the probability of a valid nonignored match under a specified decoder and IoU, conditional on a declared returned population. Evaluate a fixed population and the policy's accepted subset separately. Report Brier score, reliability by score, size and class, support, coverage, localization-aware error and paired legacy losses. Recompute assignments after any reordering. A model can estimate correctness well while losing many old hits. A new score that uses geometry or neighbors can change the attainable set.
- **Transport.** For v8s, 11,289,600 logical output bytes became an estimated 4 + 28C useful mapped bytes before CPU NMS. For 26s, 300 × 6 FP32 values return 7,200 bytes regardless of host cutoff. Break-even is C=257. The 26s return estimate was larger on 99.48% of images. The final host array, bus transactions and time are separate quantities. Reducing host rows alone leaves the graph Top-K and fixed transfer in place. Test actual placement, synchronization and both tails before optimizing a kernel. [L4 accounting](V1_17_RESULTS.md) · [T4 density study](ROWS.md)

## Novelty against related work

Literature checked through December 27, 2026. The recent arXiv studies below are cited for their reported experiments. The defensible contribution here is the controlled link between an output-ineligible row, a first maximum change, decoder counterfactuals and the attainable retention of specific GT. A stronger method claim requires a prospective boundary test, transfer and a measured advantage over repeat or a full mask.

| Evidence already in the literature | Consequence for this project |
|---|---|
| [YOLO-World](https://arxiv.org/abs/2401.17270) and its [training note](https://github.com/AILab-CVC/YOLO-World/blob/master/docs/update_20250123.md) discuss space conditioning. [PointNet, section 4.3](https://arxiv.org/pdf/1612.00593) studies additions preserving max pooling. | Convexity and padding sensitivity have precedent. Treat the blockwise boundary and its numerical failure modes as the prediction to test. |
| [LexiDet-OVD](https://arxiv.org/abs/2611.29851) measures lexical and instance sensitivity. [The Cost of Omission, Appendix L](https://arxiv.org/html/2611.38083v1) already tests output-ineligible names, a fixed-box World neck intervention and feature direction. | Even non-reportable text affecting detection has direct precedent. Hold active meaning fixed and test the first failure under controlled nonsemantic fill changes. Include the competing possibility that real context improves accuracy. |
| [Calibrate Once, Grow the Vocabulary, Table S38](https://arxiv.org/html/2611.20715v1) uses a fixed conditioning bank and a detection label-loss surrogate. [Certifying the Full YOLO Pipeline, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/20189b1aaa8edbb6d8bd6c1067ab5f3f-Abstract-Conference.html) verifies NMS under probabilistic output ranges. | A set covering the label can still miss localization. State whether a guarantee covers a maximum, an ordered prediction or a greedy GT assignment. Test abstention and bound tightness. |
| [Positive-Congruent Training](https://arxiv.org/abs/2011.09161) studies negative flips. [Large-vocabulary evaluation](https://arxiv.org/abs/2102.01066) treats cross-category caps. The December 24 [streaming aerial study](https://arxiv.org/abs/2612.40868) measures slot competition, reverse losses and FP after template changes. | Signed changes and cap removal alone have limited novelty. Decompose the actual two-stage head and establish when a threshold family is provably insufficient on a fixed ledger. |
| [Kuzucu et al.](https://arxiv.org/abs/2405.20459) examine detection calibration and post hoc baselines. [Scale and semantics](https://arxiv.org/abs/2607.10993) reports scale-dependent score bias. [Gilg et al.](https://arxiv.org/abs/2309.03110) use overlap-aware confidence. [RCPT](https://arxiv.org/abs/2612.05020) uses path-specific supervision. | Use class/size controls, estimate detection reliability separately and compare a cheap contextual policy against the exact cutoff ceiling. Reserve training for a demonstrated gap. |
| [YOLOv10](https://arxiv.org/abs/2405.14458) studies dual assignment. [RT-DETR](https://arxiv.org/abs/2304.08069) measures threshold-sensitive suppression time. [NMS-Bench](https://arxiv.org/abs/2409.20520) examines efficiency and accuracy. | Require a same-tensor comparison plus a real endpoint timer. Agreement by AP alone admits changed objects. |

## Reproduction

From a full checkout run `python tools/retention.py` and `git diff --exit-code -- results/retention` with NumPy 1.26.4. The [tests](test_retention.py) cover tied scores, discrete class allocation by exhaustive enumeration on a fixture and agreement with the public .15 ranked ledger throughout its identifiable FP range. A second calculation indexed by FP budget reproduced all six maxima. Both solvers use the same extracted curves.

The raw-to-curve step needs the corresponding [sealed inputs and pinned trees](REPRODUCE.md#frozen-archive-replay). The public .15 ranked file ends after evaluator truncation. It cannot reconstruct low-floor FP, the full Top-300 or any unreturned rows. The replay checks verify the pinned sources. The extractor checks input seals, rematches Zero and 26s and reconciles matched locations at both cutoffs. Empty uses the sealed four-mask scores and matched breakpoints. The three comparisons share images and differ in detector, prompts and intervention. Keep their optima separate.
