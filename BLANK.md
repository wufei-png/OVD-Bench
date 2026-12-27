# Which block makes encoded blanks lose matches?

**Update:** the [separately frozen extension](BLANK_FULL.md) has since covered the remaining 4,936 images. It found two primary rescue failures and a strict-IoU sufficiency failure. The D64 findings and cost proposal below refer to the earlier stage.

**On D64, admitting the blank at block 12 alone reproduced all 40 primary losses. Masking only block 12 rescued all 40 at the original locations, but just four original predictions were byte-identical.** The other three blocks can change the ranking, the NMS parent and even the matching location without changing whether the object is hit.

This is a follow-up to the [5,000-image endpoint replay](EMPTY.md), not another 5,000-image run. The [four-mask protocol](EMPTY.md#proposed-four-mask-test), [collector](tools/blank_run.py) and [scorer](tools/blank_report.py) were frozen at `efa6488` before collection on December 27, 2026. The earlier document records the pre-run state. The outcome was known for the two endpoints, not the two interventions. D64 is the first 64 manifest images, including 22 with no eligible GT. The 40 primary losses are clustered on 15 images (39 people, one bottle); three images account for 19. They are not 40 independent trials.

## Two different claims

The same FP32 text tensor contains person, chair, book, bottle, cup and 75 copies of the encoded blank. Only the attention masks vary. A 1 admits the spare rows at blocks 12, 15, 18, 21 in that order. Spare classes never compete in the decoder. For each [GT](results/blank/objects.csv), let Y be its hit indicator. Restrict this table to endpoint losses: Y0000 = 1 and Y1111 = 0.

* **Sufficiency for loss:** Y1000 = 0, columns 00 + 01.
* **Rescue by masking 12:** Y0111 = 1, columns 01 + 11.

| GT IoU | Cutoff | 00 | 01 | 10 | 11 | Sufficient | Rescued | Rescued at original location | Exact prediction / all nine values |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.15 | 0 | 40 | 0 | 0 | 40/40 | 40/40 | 40 | 4 / 4 |
| 0.50 | 0.001 | 0 | 14 | 0 | 0 | 14/14 | 14/14 | 14 | 4 / 4 |
| 0.75 | 0.15 | 0 | 34 | 0 | 0 | 34/34 | 34/34 | 34 | 4 / 4 |
| 0.75 | 0.001 | 0 | 10 | 0 | 0 | 10/10 | 10/10 | 10 | 4 / 4 |

The last two columns compare `0111` with `0000` at the **same cutoff**. Exact prediction requires the same matched index, winning class, winning score and four raw box coordinates, byte for byte. The stricter check includes the other four scores. Neither is implied by a GT hit. The low-cutoff losses comprise **one persistent and 13 new** at 0.50, **six persistent and four new** at 0.75. All are in cell 01. Rows overlap; do not add them.

Across all 113 GT at each operating point, including endpoint ties and gains, Y1000 always equaled Y1111 and Y0111 always equaled Y0000. No intermediate-only hit change, positive interaction or negative interaction occurred: Y1111 − Y1000 − Y0111 + Y0000 was zero in all 452 comparisons. There were no gains at 0.15; at 0.001 admitting block 12 gained one GT at 0.50 and two at 0.75. **No binary counterexample on D64** does not imply downstream invariance.

| Arm | Hits / FP at 0.15 | AP | Hits / FP at 0.001 | AP |
|---|---:|---:|---:|---:|
| `0000` | 85 / 51 | 56.3532 | 105 / 1,774 | 57.5639 |
| `1000` | 45 / 28 | 50.8424 | 92 / 1,118 | 56.5784 |
| `0111` | 85 / 51 | 56.3527 | 105 / 1,774 | 57.5632 |
| `1111` | 45 / 28 | 50.8424 | 92 / 1,120 | 56.5819 |

[Hits and FP](results/blank/metrics.csv) here use IoU 0.50; AP uses 0.50:0.95, in points. Of 45 common endpoint hits at 0.15, 40 changed location; at 0.001, 81 of 91 did. At IoU 0.75 those counts were 29/34 and 56/65. Masking 12 restored every reference hit location at both cutoffs and IoUs. Admitting only 12 reproduced every Empty match location except for one annotation at 0.001, at both IoUs.

## What changed at the two locations?

Follow the **40 primary losses**, this time lowering the cutoff from 0.15 to 0.001 rather than changing the mask. In `1111`, 39 returned: four at the original index, 35 elsewhere, **none** with the original winning prediction. In `1000`, 39 also returned but the split was five and 34. At IoU 0.75 the corresponding splits were 3 + 25 and 4 + 24, with six misses in each arm.

Fix the 35 pairs using the high-cutoff `0000` match O and the low-cutoff `1111` replacement R. In [pairs.csv](results/blank/pairs.csv), select IoU 0.50 and cutoff 0.001 and join to **high-cutoff losses** by image, category, annotation and IoU. The file also includes substitutions on objects never lost. Counts below require the suppressor to match this GT. R−O is the per-pair winning score gap. Medians of gaps need not equal differences of medians.

| Arm | O / R matched | O suppressed R | R suppressed O | R higher | Median O / R scores | Median R−O | Median O / R GT IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0000` | 35 / 0 | 32 | 0 | 0 | .50510 / .34955 | −.056057 | .9074 / .8867 |
| `1000` | 1 / 34 | 1 | 33 | 34 | .01759 / .03941 | +.007306 | .8701 / .8759 |
| `0111` | 35 / 0 | 32 | 0 | 0 | .49828 / .34942 | −.056926 | .9082 / .8867 |
| `1111` | 0 / 35 | 0 | 34 | 35 | .01761 / .03942 | +.007303 | .8700 / .8758 |

Both indices kept the target as winner for all 35 pairs in all arms (34 people, one bottle). Mutual box IoU stayed above the class-aware NMS threshold of 0.45 throughout. With 12 masked, three R scores were below 0.001. With 12 admitted, one O score was below 0.001 and two O boxes fell below GT IoU 0.50. In `1111`, **33 of the 34 suppressed originals still had sufficient GT overlap**. A takeover is not necessarily a localization repair. At 0.75 the replacement was the original's suppressor in 24 of 25 cases.

The [candidate table](results/blank/candidates.csv) preserves FP32 raw boxes and all five scores (COCO IDs 1, 62, 84, 44, 47) at both anchors and every current matched location across arms. Scores below cutoff are retained. Ranks start at 1: global and within-class before NMS, global after NMS, then within-category after restoration. Ties use stable location order. Blank ranks mean that stage was not reached. NMS uses padded boxes; GT IoU uses restored, clipped boxes. Parent, parent score and overlap, assignment and exact comparisons to `0000` at the same index are separate fields.

### Three ways a recovery can differ

* **Typical reversal — image 508917, GT 209133.** In `0000`, person 29124 beat 29205 (.76505 vs .74671, ranks 9 and 11) and suppressed it. In `1000` their scores fell to .10132 and .14002; in `1111` to .10150 and .14014. Both miss the high cutoff. At the lower cutoff the ranks are 11 and 7 in both arms, and 29205 suppresses 29124. In `0111` the original wins again at .76482, not .76505.
* **Not an NMS takeover — 100624, GT 500399.** In `1111` original 32699 scored .00008762 at GT IoU .49274. It never entered low-cutoff NMS. Replacement 28197 scored .014295 at .92577. Block 12 alone produced the same route. With 12 masked, 28197 scored only .00000286.
* **A downstream counterexample — 384666, GT 487901.** Both `1000` and `1111` lose this GT at 0.15, but the low-cutoff winner depends on the other three blocks. In `1000`, 28139 beat 28379 (.11553758 vs .11499888, ranks 12 and 14). In `1111` the gap reversed (.11539954 vs .11541522, ranks 13 and 12). Mutual IoU was .98658 and .98706. The higher candidate suppressed the lower one in each arm. Both boxes exceed .87 GT IoU. Swapping the ranking scores alone reverses this outcome in either direction; swapping NMS boxes alone does not. Block 12 explains the high-cutoff loss, **not the identity of the low-cutoff replacement**.

## Threshold, order and geometry

In all 40 primary losses the original winner stayed correct but fell below 0.15 under both `1000` and `1111`. Median target scores at those locations were .50537, .01877, .50201 and .01879 in table order. In both 12-admitting arms 38/40 boxes still cleared IoU 0.50. In the [frozen decoder swaps](results/blank/swaps.csv), transferring cutoff membership alone reproduced 40/40 losses and reversing that swap restored 39/40 on each block-12 edge. Ranking alone reproduced none at this cutoff.

At 0.001 the 14 original matches first failed under `1111` on class (1), cutoff (10), NMS (2) or localization (1). Of the 13 new losses, ten failed the cutoff, one each the other three stages. Transferring cutoff membership alone reproduced 9/14 losses; final geometry alone reproduced 10/14. These overlap. At IoU 0.75 and 0.001, the respective counts were 2/10 and 7/10. Both block-12 edges gave these counts. The swaps select, in order, cutoff membership, class, ranking score, NMS box and final box for **all locations**. A five-bit 1 selects the right arm, not an attention block. These are synthetic decoder inputs, not detector outputs.

* The persistent primary loss on 508917 is GT 255285. Under `1111`, 29138 scores .01165 at IoU .53165 but is suppressed by 29218. That location matches **another** person, GT 256596, the sole low-cutoff gain. The reverse suppression occurs with 12 masked. Net hit counts hide this exchange.
* On 489924, GT 464484, location 32342 still scores .001858 for person at IoU .52775 in `1111`. Book wins at .012658, then book 32303 suppresses it. In `1000` the same class flip occurs; in `0111` person wins at .004475. The lost match is not explained by threshold alone.

**Post hoc CPU check of the 35 pairs.** These recoveries are not hit changes at 0.001, so the frozen hit-change swaps do not cover them. The [audit](tools/blank_audit.py) reuses the same decoder on the archived planes. Starting from `0000`, importing only `1111` ranking scores produced 30 direct takeovers, four third locations and one original. Importing only the suppression boxes produced no takeovers (34 originals, one third location). Membership plus ranking gave 32 direct takeovers, one replacement without suppression and two third locations. Conversely, returning only the original ranking to `1111` recovered 33 original indices, one third location and one miss. Ranking often suffices, but candidate availability and geometry still matter.

## Local effect, propagation and interaction

On [both block-12 toggles](results/blank/effects.csv) the active logits at 12 agreed. Median strict blank wins were 8,337.5 per image; median maximum changes in the effective maximum and sigmoid were 13.158 and .3743. On `0000 → 1000`, block 18 remained masked but its median maximum active-logit change was 70.87. Even where the spare maximum did not beat the active one on either pass, 1,487,478 of 1,487,499 gates changed by a nonzero FP32 amount. These are inherited changes, not evidence that block 18 admitted the blank. Conversely, `0000 → 0111` left block 12 unchanged. At 15 the median maximum gate change was .00183; at 18 the active logits already differed (median maximum .3572). This design does not separate 15, 18 and 21 or establish a causal role for win magnitude independent of frequency.

The [continuous interaction](results/blank/contrasts.csv) uses the same signed contrast as the hits, computed on FP32 inputs promoted to FP64. At the 40 original primary loss positions it was positive for 27 target scores, negative for ten and zero for three (median absolute .000210). At 37 positions at least one box coordinate had nonzero interaction. These are descriptive differences, not a numerical-equivalence test or evidence of a particular head causing a particular loss.

On **each** downstream toggle, [active bytes, the numerical envelope and the full pre-GT decision check](results/blank/comparisons.csv) failed separately on all 64 images. The envelope is absolute 1e−6 for scores and 1e−3 for box coordinates. The decision check includes all 33,600 argmax labels, even below cutoff. At 0.15, ordered survivor identities agreed on 63/64 images for `0000 → 0111` and 64/64 for `1000 → 1111`. At 0.001, `1111` added two FP relative to `1000`: one bottle on 34760 and one book on 356428. Book 27198 crossed the cutoff (.00099760 → .00100225). These are differences between **different interventions**, not failed same-feed checks.

## Value of expanding

**Stop at D64 for the mechanism claim.** A full pass would test the exception rate and class dependence over the other 5,233 primary losses, including rare persistent errors, and measure intermediate-only harm, FP and AP even on unchanged or negative images. It cannot identify individual downstream blocks, separate win count from margin, or validate another vocabulary or dataset. Endpoint counts and the gross degradation are already known.

If the next question is whether sufficiency or rescue ever fails, first consider the **192 additional images** with persistent primary losses, not a full run. From the [existing tracks](results/empty/tracks.csv), filter to IoU 0.50, high Mask hit and Empty miss at both cutoffs, deduplicate images and exclude D64. Those images cover all 239 remaining persistent losses, 955 primary losses in total and 218 new low-cutoff losses. With the same four arms that is 768 ordinary calls, about 28–32 s of bound detector time and .87 GiB of dense planes before overhead. This is an enriched falsification set, **not** a prevalence or AP estimate. To cover every remaining primary loss would require 1,551 additional images. No expansion was run.

A complete extension adds 4,936 images or 19,744 ordinary calls without new probes. At historical 36–42 ms/call, allow 12–14 min bound detector time, roughly 30–50 min on host and 5–15 min CPU for standard scoring. Full dense planes alone add **22.24 GiB** (4 × 9 × 33,600 FP32 per image), exceeding the old compact budget; allow 25–30 GiB scratch before copies. Full decoder swaps and investigation are extra. These are estimates, not timings for a new run.

## Verification and replay

One T4, driver 570.133.07, ORT 1.20.2 FP32, TF32 off, HEURISTIC, B=1 at 1280². All 256 ordinary calls, 128 shared-endpoint checks and 256 probes passed without retries. [Bridge hashes](results/blank/bridge.csv) matched all 84 planes for same-feed probes and shared endpoints, 84 for archived Empty and nine active planes for archived masked zeros. The latter comparison intentionally excludes spare scores. Both endpoint decoders matched the archived candidates, parents, survivors, restored detections, GT locations and per-image FP. No validity stop was triggered.

[Sealed collection](results/blank/evidence.json): 119.3 s in collector, about 121 s wall, approximately 297 MiB. The private archive stores a `[4,9,33600]` FP32 array per image in table order, including all scores even at unselected locations. The original [v1.18 archive](INVARIANCE.md#cost-and-replay) alone retained only dense winners. The CPU report took about 18 s; the audit about 3 s. It rechecks all 256 active hashes and 2,460 public candidate vectors byte for byte, recomputes winners and NumPy NMS, then runs unsharded COCOeval, checking every GT location and FP totals exactly and AP, AP50, AP75 and AR100 within 1e−6 points. It shares restoration and COCOeval, not an independent implementation of COCO metrics.

Use the [v1.18 inputs and environment](V1_18_PROTOCOL.md#collection-and-sealed-replay). Set absolute paths for `INPUTS`, `ARCHIVE` (v1.16), `RUN` (v1.18), `COLLECTION` (D64) and a fresh `OUT`. The public tests need no private archive or GPU.

```bash
CODE="$PWD"
export PYTHONPATH="$CODE/model:$CODE/model/native:$CODE/tools"
export PROMPTS=80 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
python -m unittest test_blank
(cd "$INPUTS" && python "$CODE/tools/blank_report.py" "$RUN" "$ARCHIVE" "$COLLECTION" "$OUT")
diff -qr results/blank "$OUT"
(cd "$INPUTS" && python "$CODE/tools/blank_audit.py" "$ARCHIVE" "$COLLECTION" "$OUT")
```
