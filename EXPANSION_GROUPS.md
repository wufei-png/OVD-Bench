# Exact old outputs and the price of admitting a seventh label

**Post hoc, January 1, 2027.** Keep the [person verdict](EXPANSION_RESULTS.md) and [screen stop](EXPANSION_SCREEN_RESULTS.md). The first uses 512 test images. The other three words share a separate 512 development images. Each word is added alone. No extra screening, fitting, inference or holdout access. These are paired counts on reused data.

## Two ways to preserve the old output

Hold F=0 throughout. Reference 01 chooses the first maximum among seven. Both alternatives keep the 00 first maximum among six at every location.

* **Join** combines 00 with just the new output of 01. Equivalently, admit label seven only when it strictly beats the best old score. This isolates the cost of restoring the old stream.
* **Free** lets label seven through independently. Free minus Join measures the additional cost of removing the old-score gate, including changes of new suppressors.

Apply inclusive FP32 .15 and stable class-aware NMS above .45 in padded space. An added row cannot suppress an old class or reorder its subsequence. Induction in score order therefore preserves every old keep decision. Restoration and per-class caps and matching also separate. This guarantees the ordered **projection** onto the six labels, including FP. Interleaved absolute positions may move. A shared top-K, class-agnostic NMS, altered fusion or an API keyed by location alone breaks the argument. Use (image, class, location).

The [replay](tools/expansion_groups.py) rebuilds sealed cells, compares native and NumPy NMS, checks ordered FP32 survivors bytewise, restored records and both assignments against 00 and, for Join's new stream, 01. All 2,048 comparisons per arm passed. It cross-checks the independent seventh plane with COCOeval. No class exceeded 100 restored rows. Re-match separately at each IoU, including negatives and single-use difficult ignores.

## Counts

Entries in the first two numeric columns are TP / FP. Changes are signed counts. Join keeps 01 new TP and FP exactly. Free keeps Join old TP and FP exactly.

| Word | IoU | 01 old | 01 new | Join−01 old ΔTP / ΔFP | Free−Join new ΔTP / ΔFP | Free−01 total ΔFP |
|---|---:|---:|---:|---:|---:|---:|
| person | .50 | 266 / 307 | 381 / 209 | 0 / +5 | 0 / +4 | +9 |
| motorcycle | .50 | 244 / 265 | 27 / 21 | 0 / +15 | 0 / +9 | +24 |
| train | .50 | 243 / 270 | 26 / 38 | +1 / +10 | 0 / +8 | +18 |
| sheep | .50 | 244 / 272 | 20 / 32 | 0 / +8 | +1 / +17 | +25 |
| person | .75 | 170 / 420 | 274 / 334 | 0 / +6 | 0 / +4 | +10 |
| motorcycle | .75 | 151 / 366 | 13 / 36 | 0 / +15 | 0 / +9 | +24 |
| train | .75 | 151 / 370 | 10 / 54 | 0 / +11 | 0 / +8 | +19 |
| sheep | .75 | 151 / 373 | 17 / 36 | 0 / +8 | 0 / +18 | +26 |

* Train .50 restores bus hits in 007156 and 001953 but loses a gain outside the 00 hit set. In **005737**, 00 bus 32551 (.299409, GT 1 IoU .45983) suppresses bus 32550 (.283104). In 01 train .312560 wins 32551, itself suppressed by train 32512. Bus still beats train .242650 at 32550 and now matches at .50592. Both strict arms reinstate the suppressor. Neither location clears .75. This gain leaves the frozen predicted-loss count unchanged.
* In **008343** dog .718283 wins 32703 over sheep .258137. Free emits both on the identical box. Dog is FP, sheep matches GT 1 at .62747 and fails .75. There are no other new GT gains or losses versus 01. Free changes the matching location for one motorcycle and two sheep at .50 and one sheep at .75. Both strict arms undo the [dog switch](EXPANSION_SCREEN_RESULTS.md) at both IoUs.

## What overlaps actually mean

Count all old × new restored pairs per image. Pair IoU uses clipped boxes and is distinct from the GT match threshold. In word order above, Free has **2 / 8 / 5 / 5** same-location pairs. Using .50 GT, these 20 comprise 11 FP/FP, 4 FP/TP, 4 TP/FP and 1 ignore/FP. At .75 GT, 18 are FP/FP, one FP/TP and one TP/FP. No same-location pair matches two eligible GT. Join already has 0 / 2 / 5 / 0 such pairs.

Free has 47 / 35 / 31 / 54 pairs at box IoU ≥.50, including same locations, and 24 / 29 / 27 / 48 at ≥.75. Two pairs match **both** GT at .50, already in 01. They are horse/person on 002398 (.5901) and cat/person on 008996 (.5618). Neither remains a double hit under .75 matching. A box can participate in several pairs. Even two FP do not establish duplicate identity. A blanket overlap veto can delete valid detections.

## Decision and prior work

[The Cost of Omission](https://arxiv.org/html/2611.38083v1) intervenes on conditioning separately from reportable names. [Calibrate Once, Grow the Vocabulary](https://arxiv.org/html/2611.20715v1) stabilizes scores against a fixed bank and includes Grounding DINO. [Cross-Class Interference](https://arxiv.org/abs/2612.40868) traces template updates through competitive limits and quantifies the FP price of reserved slots. These recent preprints address different endpoints. Fixed context, independent thresholding and capacity reservation alone offer little novelty here.

Reject Free as a default. Its one extra hit costs 17 extra FP over Join and vanishes at .75. Use Join as a strict baseline only when old records must be immutable and multiple labels are legal. If a single old row already fills a hard one-row limit, exact retention and returning another label there are incompatible. For a global cap K and m protected rows, only K−m free slots remain. With many new labels the interesting question is which additional detections justify a bounded number of edits under a shared alert budget.

A credible study would compare a deployable rule against Join, 01 and full fusion at the same review capacity on independent streams. Freeze protected classes (zero lost hits), an explicit limit on other lost old GT and record churn, FP per stream-hour and latency. Require a positive paired lower bound on useful new hits at fixed cost or a material FP reduction at noninferior recall. Price lost old hits, changed alerts and extra FP using owner costs fixed before collection, and require positive lower net utility with upper risk bounds inside every limit. Resample independent streams, track both directions and .75 localization. Gains elsewhere cannot cancel protected losses. For person, [11 versus 01](EXPANSION_RESULTS.md#utility-of-reporting-person) gives +3 new TP [−1,9], +14 total FP and three old losses at .50. This fails to justify relaxing continuity. Without external utility, support and independent data, stop here.

## Reproduction

Use the [private replay environment](EXPANSION_RESULTS.md#public-verification-and-private-replay) and compiled decoder. ROOT below contains stage, screen-inputs, person01 and screen01. The [compact result](results/expansion/groups.json) uses T/F/I for hit, FP and ignore in old/new order. Absent pair keys mean zero. Transitions versus 01 list image, GT and location. Case scores are old/new and rows are location, class and GT IoU.

```sh
export PYTHONPATH=.:tools:model:model/native OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python tools/expansion_groups.py "$ROOT" > .work/groups.json
cmp .work/groups.json results/expansion/groups.json
```
