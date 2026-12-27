# v1.18 review · Can a confidence threshold undo Empty padding?

**No, not at a comparable false-positive budget.** A fitted Empty cutoff recovered 1,522 of 5,273 missing Mask hits. Excluding the same blank from just block 12 recovered 5,271 without changing the cutoff. That intervention nearly restored the hit set, not the original predictions. For fixed-width output agreement, repeating an active row was the simplest successful control.

**Closed December 27, 2026.** Both analyses below are **post hoc**, using only archived scores. They do not change the [main protocol](V1_18_PROTOCOL.md) (`e810ea9`), [D64 design](EMPTY.md#proposed-four-mask-test) (`efa6488`) or [extension](BLANK_PROTOCOL.md) (`c888e4f`). No new inference, vocabulary or mask settings. Counts describe this manifest, not population rates.

## How many exceptions coexist?

At a common inclusive cutoff `t`, an endpoint loss means the same annotation is hit by `0000` (Mask) but not `1111` (Empty). Bits admit blanks to the maxima at blocks 12/15/18/21. Among losses, the expected pair of hits `(Y1000,Y0111) = 01` means 12 alone suffices to lose the hit **and** excluding 12 rescues it. Count 00, 10 and 11 as exceptions, once per GT at that cutoff. These are not all downstream errors: [other changes](BLANK_FULL.md#what-the-downstream-group-changed) occur even when endpoints agree.

R4936 excludes the first 64 images. It contains 15,472 eligible GT. Each IoU defines its own matching problem.

| GT IoU | Ever exception / ever loss | Summed exception / loss width | Peak simultaneous exceptions / losses at those cutoffs |
|---|---:|---:|---:|
| .50 | 5,719 / 13,268 (43.10%) | 2.505296 / 3,898.523359 (0.0643%) | 11 / 5,245–5,262 (0.2090–0.2097%) |
| .75 | 4,327 / 9,671 (44.74%) | 3.878047 / 3,314.750630 (0.1170%) | 11 / 4,413–4,458 (0.2467–0.2493%) |

- **Existence** allows a different cutoff for each GT. The denominator excludes GT never lost at any cutoff. A GT appearing in several exception cells counts once.
- **Width** integrates simultaneous counts over linear cutoff distance, then divides the two integrals. Overlapping GT contribute separately. This is neither the average of per-cutoff proportions nor a model of users' threshold choices.
- **Simultaneity** fixes one cutoff for everyone. The denominator is the loss count there, not the ever-lost count or the count at .15. Each IoU has five maximizing [elementary intervals](results/closure/peaks.csv), some adjacent. Their combined cutoff lengths are .00003839 and .00010812 respectively. The largest **fraction** is a different statistic: at .976387 both IoUs have one exception in just one loss. At the frozen .15, the corresponding counts are 2/5,233 and 4/4,268.

**Exact partition.** Read [matched scores](results/blank-full/breakpoints.csv) as FP32, with −1 for a miss. In this decoder a higher threshold retains a score prefix: fixed class winners, whole score ties, greedy NMS, per-category cap and greedy COCO matching preserve earlier matches. For each cell the valid interval is `(max score among required misses, min score among required hits]` intersected with `[FP32(.001),1]`. Count starts strictly below each cutoff minus ends strictly below it. This handles tied changes together; a singleton at the floor contributes existence but no width.

The [sweep](results/closure/sweep.csv) covers 47,531 and 34,488 distinct R4936 boundaries including both domain ends. Counts at each right endpoint cover the interval back to the preceding boundary, exclusive; the floor is evaluated separately. D64 peaks at two for each IoU, but pooling the 5,000 images still peaks at 11. Maxima from different thresholds cannot be added. A narrow exception still refutes a universal claim.

## Can threshold calibration recover the lost hits?

**All 5,000 images; GT IoU .50.** Use the [manifest](results/paired/images.csv) zero-based index modulo five, including images without eligible GT. Hold out 1,000 images at a time. On the other 4,000, pool the five categories and count Mask FP at .15. Choose the **lowest observed nonignored Empty training score** whose inclusive prefix stays within that budget. Admit whole ties; ignore crowd/ignored detections in scoring. Apply this one scalar to the held-out fold without adjustment. Every image is evaluated once. This is a cross-fitted operating point, not a fit of probability calibration or a new test dataset.

| Held out | Training FP budget = spent | Empty cutoff (rounded) | Held Mask TP / FP | Held adjusted TP / FP |
|---:|---:|---:|---:|---:|
| 0 | 5,117 | .06518906 | 1,844 / 1,288 | 1,114 / 1,267 |
| 1 | 4,962 | .06585521 | 1,949 / 1,443 | 1,210 / 1,366 |
| 2 | 5,127 | .06469381 | 1,923 / 1,278 | 1,236 / 1,300 |
| 3 | 5,138 | .06485820 | 1,848 / 1,267 | 1,187 / 1,276 |
| 4 | 5,276 | .06434721 | 1,879 / 1,129 | 1,146 / 1,181 |

Training budgets matched exactly; held-out FP need not. Use the [full cutoffs](results/closure/budgets.csv), not the rounded display. A budget alone does not specify a threshold between training scores. For example, using the last included training **FP** score instead gives 5,893 / 6,389; the next FP32 value above the first excluded FP gives 5,894 / 6,390. The conclusion does not depend on a single detection.

### Paired changes against Mask at .15

| Method | TP / FP | Common GT | Lost / gained | Switched index among common GT | Original losses recovered (same index) |
|---|---:|---:|---:|---:|---:|
| Mask `0000` | 9,443 / 6,405 | 9,443 | 0 / 0 | 0 | — |
| Empty `1111` at .15 | 4,235 / 2,607 | 4,170 | 5,273 / 65 | 3,140 | 0 |
| Empty adjusted | 5,893 / 6,390 | 5,692 | 3,751 / 201 | 4,317 | 1,522 (345) |
| Mask only 12 `0111` at .15 | 9,442 / 6,402 | 9,441 | 2 / 1 | 66 | 5,271 (5,238) |

- **Threshold change.** The extra 1,658 TP over unadjusted Empty comprise 1,522 recoveries (28.86% of original losses) and 136 additional gains outside Mask. Of the recoveries, 1,177 use a different location. Even at just 15 fewer FP than Mask there are **3,550 fewer TP**. Every fold shows a deficit.
- **Attention change.** Of the original losses, both methods recover 1,522, only `0111` recovers 3,749, only adjustment recovers none, and both miss two. The one gain by `0111` is not among the 201 adjusted gains. Of the 5,271 hits rescued by `0111`, only [483 original winning predictions](BLANK_FULL.md#rescue-is-not-equality) return byte for byte.
- **Why the difference matters.** Lowering a common threshold extends the same ranking. It cannot repair a class flip, box error or suppression by a higher-scoring competitor. In the [low-floor replay](EMPTY.md#follow-the-same-object), Empty at .001 recovered 5,033 original losses but incurred 129,158 FP. That replay also lowered Mask to .001 when counting *new* losses. Here Mask stays at .15. Neither comparison tests class-specific scoring, reranking or retraining.

[Paired counts](results/closure/paired.csv) use GT identity, not TP subtraction. `recovered` counts hits in the original loss cohort (so the Mask row gives its size). [Joint hits](results/closure/flows.csv) partition all 15,585 GT; columns are methods, not block bits.

## Research assessment

1. **A condition for invariance.** Within each attention head, a spare projection inside the convex hull of the active projections cannot beat their maximum dot product for any visual vector. A shared affine projection preserves input convex combinations. If active inputs are fixed, only these maxima couple spare rows to active features, and spare labels cannot compete, unchanged gates propagate by induction. An outside projection admits a separating direction, not necessarily a realized one. The condition is sufficient for this path in exact arithmetic, not necessary for agreement on a finite sample. A renormalized mean, zero and an encoded blank have no such general guarantee.
2. **Local wins are not object attribution.** The [A1 zero intervention](INVARIANCE.md#a--from-a-local-maximum-to-a-person-match) traced all 16 subsets on selected cases. Block 12 alone reproduced 79/96 known primary changes; some required combinations and some reversed. Block 15 frequently changed features without changing hits. Upstream switches changed later active logits even with downstream spares excluded. These observations separate direct gate changes, propagation and interaction. They do not estimate prevalence from the selected sample.
3. **Empty changes features, not just a score scale.** The space and empty string encoded to the same nonzero row. The row can win the maximum and change a sigmoid gate without winning a class; 75 copies do not multiply a maximum. On D64, both block-12 win count and margin separated Empty from Zero, so their independent roles are unresolved. The [decoder audit](EMPTY.md) found 5,214/5,273 original locations first failed at the cutoff, yet ordering, suppression and geometry changed too. The fixed-embedding intervention identifies 12 versus the **group** 15/18/21, not individual downstream causes. All primary losses occurred with 12 alone, but two also occurred without it, and a strict-IoU loss at .001 required joint admission. This is inference-time evidence, not a test of background training or masking a classification loss.
4. **Choose the remedy by the target.** For fixed-width agreement, exclude spares from attention and class selection, or use the tested repeat fill with spare labels excluded. Repeat and the unnormalized mean had no strict wins on D64 and matched all active FP32 bytes over 5,000 images. Masking just 12 is a strong hit-level intervention, not an equality guarantee. Threshold adjustment is a poor substitute under the tested FP budget. Agreement with Mask does not prove optimal accuracy or lower latency; the [timing order](INVARIANCE.md#cost-and-replay) was confounded.
5. **Scope.** The prospective part was a new ordered five-prompt combination on reused COCO val2017 images, YOLOv8s-worldv2, width 80, 1280², batch one, one T4 and ORT FP32. Full-image-set evidence concerns outputs, not probes on every image. [Dynamic width](EMPTY.md#two-corrections-to-the-original-reading) changed decisions, including a low-cutoff label on image 456559. Neither byte agreement nor block dominance is established for other active sizes, orders, distractors, domains, checkpoints, precision, backends or devices. Cross-fitting the threshold does not remove prior use of these images.

## CPU verification

The [public tests](test_blank_close.py) independently accumulate events from the original intervals, check peak cells and width totals, exercise ties and reconstruct held-out GT transitions. FP calibration additionally requires the sealed score directory from the [extension replay](BLANK_FULL.md#evidence-and-replay), not the dense GPU outputs. The [script](tools/blank_close.py) checks its seal and payload hashes, checks the .15 detection prefix against .001 and reconciles held-out TP with the GT breakpoints. Use a fresh output directory.

```bash
export PYTHONPATH="$PWD/model:$PWD/model/native:$PWD/tools"
export PROMPTS=80 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
python -m unittest test_blank_full test_blank_close
python tools/blank_close.py "$SCORE" "$OUT"
diff -qr results/closure "$OUT"
```
