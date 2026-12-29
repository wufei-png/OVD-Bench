# YOLOE-26s candidate attribution

**Close this candidate search.** The prespecified position filter and NMS
saved 58 old hits over global on 512 images, lost 32 versus locked class
and failed the stricter IoU and fold protections. Raising the cap added
zero candidates at .10 and .15. At .001 we can identify exactly 25 of
the 480 persistent .50 losses recoverable by prefix-preserving extension
with standard evaluation. The [P0 joint failure](UPGRADE.md) stands.

**Next engineering priority** is prediction-preserving execution. Use
each model's own frozen ORT decisions as its reference. Keep v8s winning
locations and suppression, and keep 26s multi-label ranks and tie order.
Check ordered FP32 rows, cutoff equality, boxes, original rank or location,
ignores, GT identities and overflow fallback. For 26s, a lossless compact
transfer of the accepted production prefix is a concrete hypothesis.
The [historical payload](V1_17_RESULTS.md) motivates checking transfer and
synchronization costs. It does not establish a bottleneck. Require a new
paired endpoint study before claiming speed. Overlapping host work in
earlier CPU samples limits them to implementation cost context.

## Design and parity

[Frozen at 894c779](CANDIDATE_PROTOCOL.md) before acquisition. One L4,
ORT 1.20.2 CUDA, driver 570.133.07, FP32, TF32 off, HEURISTIC, B=1,
1280², 80 ordered prompts. Collection 10cb654, replay 2b18e31, same
one-to-one head. Use the [fixed manifest](results/candidates/sample.csv)
and v8s .15 hits at each IoU. The 213-image census and the 512-image
probability sample overlap by 32 images. Five census images also appear
in the separate 64-image parity draw. No substitutions. No new fit on
census-only images.

The probe adds three graph outputs. Removing them restores the original
graph and all initializers. Contiguous dense FP32 [1,84,33600] has element
strides [2822400,33600,1]. Both sorted largest TopK operations use axis
−1, first over position maxima, then over 300 × 80 position-major pairs.
Each index output is contiguous int64 [1,300]. For second index j, index
the first list at floor(j/80) and use label j mod 80. Record a pair as
80 × true position + zero-based label, unique within image. Feature
strides 8, 16 and 32 start at positions 0, 25,600 and 32,000.
[Receipt, graphs, taps and placement](results/attribution/receipt.json)

- 64 production/probe pairs repeated twice, then 688 pairs once. All
  1,632 calls passed. Both graphs placed 102 Conv and two TopK on CUDA.
  All 752 ranked tensors agreed byte-for-byte with the archive and the
  probe. Gathers, floor selections, restored rows and assignment checks
  passed. Independent partition over all 2,688,000 scores per image
  confirmed the ranked values. Of 752, 145 had ties at position 300 and
  41 at pair 300. Canonical position/label tie order changed ranks on
  349 images and membership on 11, all 11 below .001. The proxy kept
  exactly the same indices as true position deletion on all 752 returns.
  [Selection audit](results/attribution/selection.csv)
- Historical [bus fixture](results/endpoints/case.csv) matched all 20
  exported rows. On image 211674, 427 pairs pass .001. Position 32662
  ranks 270, bus ranks 393 globally and 19 in class. At .60, GT 166500
  returns with +1 TP and +94 FP. It already matched at .50. The image
  occurs once in the probability sample.
- Dedicated allocation, zero restarts, 166 monitor samples, one observed
  device, no overlap flag. Peak sampled memory was 2,348 MiB including
  the parity period. The first 64 files occupied 723,366,400 bytes with
  up to 2,323 eligible pairs. All 752 occupied 8,499,555,200 bytes,
  with 19–2,381 pairs at .001. The monitor window was about 194 s.
  The collector checked disk headroom throughout. A separate pilot CPU
  time was not recorded before automatic continuation. These are resource
  observations from an instrumented acquisition. Endpoint timing remains open.

## Engineering result on the random 512

Primary intervention **delete_nms** keeps the first returned class per
true position without refill, then applies stable class-aware .45 NMS
before clipping. Compare to production with a global threshold. For each
arm fit the lowest inclusive whole-score cutoff on the other four
manifest-position folds using their v8s FP50 count. The five held-out
sizes are 93, 101, 112, 109 and 97. At .50 the sample has 1,805 old
hits and a 2,036 FP budget. At .75 it has 1,330 old hits, a 2,481 FP
budget and 1,079 baseline common hits at fixed 26s .15.

| Rule | FP50 | TP50 | Common50 | Micro % | Macro % | FP75 | Common75 | AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed .15 | 3,173 | 2,083 | 1,542 | 85.43 | 84.21 | 3,667 | 1,079 | 24.998 |
| Global | 2,033 | 1,843 | 1,431 | 79.28 | 77.31 | 2,448 | 1,015 | 23.751 |
| Locked P0 class | 2,129 | 2,020 | 1,521 | 84.27 | 77.31 | 2,603 | 1,060 | 23.951 |
| Delete only | 2,035 | 1,890 | 1,454 | 80.55 | 77.13 | 2,473 | 1,019 | 23.903 |
| NMS only | 2,034 | 1,910 | 1,461 | 80.94 | 79.03 | 2,489 | 1,027 | 24.112 |
| **Delete + NMS** | **2,035** | **1,979** | **1,489** | **82.49** | **78.33** | **2,524** | **1,032** | **24.426** |

- **Versus global**, +0.1133 old hits/image [0.0625, 0.1583] at +2 FP
  [−20, +25]. 94 old hits recovered and 36 lost. Image counts were 70
  positive, 24 negative and 418 unchanged in total. Across all GT, 200
  gained and 64 lost. 609 new false pairs replaced 607. At exactly 2,036
  pooled FP in hindsight, common went from 1,431 to 1,488 (+0.1113/image
  [0.0625, 0.1602], 93 recovered, 36 lost).
- **Versus locked class**, −0.0625/image [−0.1191, −0.0195], 36 recovered
  and 68 lost, at 94 fewer FP. The locked comparator overspent the sample
  budget by 93. Its fits come from the earlier 5,000-image folds. The
  [full category budget audit](CANDIDATES.md#where-the-fp-budget-went)
  separates candidate selection from class spend. The proxy and true
  rules agreed exactly here. Equal coordinates alone cannot generally
  establish position identity.
- **At fixed .15** deletion cost 39 old hits and NMS another 17, with
  zero old gains and 1,170 fewer FP. Among the latter 17, suppression
  removed all feasible rows for 15 and changed assignment for two.
  The budgeted improvement over global uses a lower cutoff, .1425–.1493
  versus .2227–.2251. Pure capacity changes produced identical budgeted
  results. The 90% stress target is 1,625, a gap of 136.
- **Constraints.** FP50 margin relative to cap −1 [−15, +27], TP50
  +174 [93, 263], FP75 +43 [−4, +97], common75 −47 [−63, −32].
  At the policy's own 203 person FP, common was 562/670 versus 527
  for a pooled original prefix, +35 [17, 53]. At 100 dining table FP
  it was 5/18 versus 6, −1 [−3, 0]. Both prefixes spent the full cap.
  Macro uses 78 supported classes at .50. Sparse estimates and Macro
  remain descriptive.

| Fold | FP50 − cap | TP50 − v8s | FP75 − cap | Common75 − fixed |
|---|---:|---:|---:|---:|
| 0 | +10 | +55 | +19 | −8 |
| 1 | −14 | +35 | +2 | −9 |
| 2 | −23 | +36 | −6 | −12 |
| 3 | +32 | +39 | +38 | −8 |
| 4 | −6 | +9 | −10 | −10 |

[Paired image counts](results/attribution/paired.csv) ·
[Old GT winners](results/attribution/old.csv) ·
[Intervals](results/attribution/intervals.csv) ·
[Priority budgets](results/attribution/priority.csv).
All intervals are marginal 95% percentiles of 2,000 PCG64 11903 paired
image draws with replacement within folds. Keep copies together, refit
v8s budgets and global cutoffs, and condition on the locked class rule.
The accelerated refit asserts every global boundary exceeds .08. The
point scan uses all evaluated rows through .001. Reused images limit
inference to this benchmark. Other decoder cells only explain mechanisms.

### Post hoc breakdown of the 58 hits

At .50 the 512-image comparison uses separate global cutoff refits for the original and filtered decoders. Count each old annotation once, including rank zero. Person accounts for 50 of the net 58 additional hits and consumes 27 additional FP. Other categories together save eight hits with 25 fewer FP.

| Out-of-fold change vs global | Old hits recovered | Old hits lost | Net | FP before → after |
|---|---:|---:|---:|---:|
| Person | 53 | 3 | +50 | 176 → 203 |
| Other categories | 41 | 33 | +8 | 1,857 → 1,832 |
| Total | 94 | 36 | +58 | 2,033 → 2,035 |

At the same **203 person FP**, the pooled original prefix keeps 527 versus 562 for the intervention. That hindsight contrast (+35) changes both the budget and the pooling rule relative to the original out-of-fold 512 person hits. Attributing the remaining 15 to budget alone would conflate these changes. At a fixed .15, the intervention loses 56 and recovers zero. The global-cutoff gain depends on reusing the FP savings.

The paired refit interval describes this 512-image **procedure**, conditional on the partition. Its point estimate is 58/512 hits per image. Micro divides by 1,805 old hits and Macro weights the 78 supported categories equally. The finite-population SE applies to fixed per-image interventions such as .001 append. The 224-GT census answers a separate enumeration question. The [5,000-image decomposition](CANDIDATES.md#where-the-fp-budget-went) holds out-of-fold decisions fixed during resampling and uses the equal-box proxy. Its shared-budget +486 and realized −123 compare different policies and allocations. Neither estimates the effect of deploying the 512-image rule on new traffic.

[Public calculation](tools/study_review.py) · [Annotation pairs](results/attribution/old.csv) · [FP by image](results/attribution/paired.csv)

## Capacity census and attribution

The [CPU audit](CANDIDATES.md) found 480 old .50 hits still missed at
.001. On 256 the production list had space, so appending cannot help.
For the other **224 on 213 images**, keep the production 300 in order
and append all remaining .001 pairs, sorted by score then position and
label. With maxDets 100 this recovers **25/224 on 24/213 images**,
25/213 GT with room, 0/11 saturated controls and thus **25/480** across
the full persistent set. No original hit or false pair was displaced
relative to production. This census identifies that recovery count only.
Use the random sample to estimate ordinary image costs.

| .001 on the 213 images vs production | Old + / − | All GT + / − | FP + / − | Net FP |
|---|---:|---:|---:|---:|
| Uncap pairs within first 300 positions | 20 / 0 | 96 / 0 | 51,719 / 0 | +51,719 |
| Append from all positions | 25 / 0 | 110 / 0 | 56,924 / 0 | +56,924 |
| Append then NMS | 11 / 14 | 89 / 69 | 35,577 / 18,921 | +16,656 |
| All positions, one winner with refill | 18 / 29 | 67 / 159 | 16,979 / 36,765 | −19,786 |

On the 512 draw, append recovered five old hits (0.00977/image, finite
population SE 0.00412), added 91 TP and 57,360 FP (112.03/image,
SE 7.73). AP moved from 27.177 to 27.210. Fixed .10 and .15 append
changed zero candidates across all 752. Raising only the position cap
with 300 pairs retained produced no strict-score change. The 300
dominant maxima already exclude any strictly lower-scored position.
Ties have a separate canonical control.

### Where the last feasible pair disappeared

On the 224 census GT, best restored IoU over 33,600 decoded positions
fell in [0.10,.50) for 108, [.50,.75) for 87 and [.75,1] for 29.
None fell below .10. For the 108 localization misses, median absolute
center errors were 50.9 and 25.5 original pixels on x and y, and
median absolute width and height errors 189.0 and 97.5. Across the
752 taps all padded corners were ordered. Clipping left 6,488,124
empty positions and four empty .001 pairs. No old GT crossed its
best-overlap eligibility boundary due to clipping. These observations
start at the decoded head. They cannot distinguish upstream feature,
training or regression causes.

| .50 cohort / cutoff | Old | Geometry | Correct score | At selected position | Returned | After deletion | After NMS on deletion | Production match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Census persistent .001 | 224 | 116 | 37 | 28 | 6 | 6 | 5 | 0 |
| Census persistent .10 or .15 | 224 | 116 | 2 | 2 | 2 | 2 | 2 | 0 |
| Random .001 | 1,805 | 1,778 | 1,749 | 1,746 | 1,741 | 1,684 | 1,654 | 1,739 |
| Random .10 | 1,805 | 1,778 | 1,600 | 1,600 | 1,600 | 1,549 | 1,529 | 1,599 |
| Random .15 | 1,805 | 1,778 | 1,543 | 1,543 | 1,543 | 1,504 | 1,489 | 1,542 |

Columns through NMS count at least one qualifying pair before evaluator
truncation. Production match uses the returned column directly.
For the census at .001, 72 of 116 localized GT had every score below
floor at every feasible box. Seven more had a rival alone above floor.
Of 37 with correct-label support, nine lost all eligible positions,
22 lost the last pair to the global cap, five reached only evaluator
ranks beyond 100 and one conflicted with another GT. The latter is
GT 1649577 whose best pair went to 2142483. Append recovered 5/9 and
20/22 respectively. The other six also hit maxDets. Removing maxDets
after append would restore 11 more old hits at 4,921 extra FP. Relative
to uncapped production, uncapped append alone gains 31.

The 25 recovered GT had best correct scores .001032–.015404. Eight
lost the best pair to a rival under a one-winner rule, while seven
lost all winning-label support. Of the 37 supported GT, 30 had a
qualifying winning position. A rival can coexist with a correct pair
under production ranking. On the random sample's 263 .15 losses,
27 lacked geometry, 217 had every label below .15, 18 had only a
rival above floor and one lost assignment. At .001 production regained
197. Of the 66 remaining, 27 lacked geometry and 29 lacked sufficient
correct score. Only five benefited from append at standard maxDets.
This limits the case for further cap, winner or NMS work. A different
head or training intervention would require a new quality study.

## Replay and ledger keys

Use the [CPU reconstruction](CANDIDATES.md#reproduction) through the
transfer step, including the historical binary and cache. The private
acquisition directory contains the frozen hashes, paired log, allocation
and monitor evidence, graphs and 752 dense files. For a fresh authorized
collection build the probe with [candidate_probe.py](tools/candidate_probe.py)
from the sealed production ONNX and scratch cache. Stage the original
inputs and runtime per [protocol](CANDIDATE_PROTOCOL.md), sample, probe,
reference and source in an empty run directory. Seal before invoking
[candidate_capture.py](tools/candidate_capture.py) with STUDY_SEAL and
STUDY_UUID set by the isolated runner and the external monitor active.
The published receipt identifies this run. Hardware-specific seals and
allocation records are private. For offline replay place that directory
at `$REPORT/.work/acquisition` and use the same replay shell as the CPU study.

```bash
replay "$C17" "$REPORT/.work" "$REPORT/tools/verify_candidates.py" "$INPUT17"
replay "$C17" "$REPORT/.work" "$REPORT/tools/candidate_dense.py" "$INPUT17"
replay "$C17" "$REPORT/.work" "$REPORT/tools/candidate_effects.py"
replay "$C17" "$REPORT/.work" "$REPORT/tools/candidate_uncertainty.py"
replay "$C17" "$REPORT/.work" "$REPORT/tools/candidate_check.py" "$INPUT17"
PYTHONPATH=model:model/native:tools python -m unittest test_attribution test_candidates
```

Independent [historical evaluation](results/attribution/checks.csv)
rebuilt the primary and global OOF and pooled decisions and both append
cohorts. It reproduced every retained assignment at ten IoUs and AP,
AP50 and AP75 within 0.000001 point. All base and proxy NMS .001 rows,
including category tails, matched the prior CPU replay. The separate
class-budget check used the first overspending negative and excluded
its entire tied group.

- [Counts](results/attribution/counts.csv) defines the first 12 arm bits
  after the three metadata columns. In order, base, stage2, direct and
  append cross capped/all positions with capped/all pairs. Canonical
  and canonical_all use coordinate-index tie order throughout. Delete
  and proxy remove later pairs by position or exact padded box. Win,
  win_stage2, win_direct and win_all repeat the four cells with argmax
  before ranking and lowest-label ties. Bits 12–23 add NMS in that
  same order. [False IDs](results/attribution/false.csv) records pair:pattern
  per image. Use the [pattern masks](results/attribution/patterns.csv)
  for each rule and IoU, intersect with the image frame and difference
  the sets. Tail means relaxed maxDets.
- [Old hit paths](results/attribution/paths.csv) covers 2,956 .50 and
  2,094 .75 old hits on the union. Status characters follow .001, .10,
  .15. L = localization, S = all scores low, R = only rival passes,
  P = position, K = pair capacity, W = winner, N = NMS, T = trimmed,
  A = assignment, H = hit. Each status follows the last feasible pair.
  Best correct pair uses lowest position on ties. Ranks count strictly
  better scores plus one. Gap is correct score minus strongest rival.
  Each trace gives its NMS parent key, zero-based within-class rank,
  assigned GT and the target's actual winning key at .001 before
  maxDets. Missing is −1. In the assignment field −2 means absent,
  −1 ignored and 0 false. Coordinates are original-image xywh.
- [Effects](results/attribution/effects.csv) · [Contrasts](results/attribution/changes.csv)
  · [Folds and categories](results/attribution/groups.csv) ·
  [Cuts](results/attribution/cuts.csv) · [Hindsight frontiers](results/attribution/curves.csv).
  Cap 0 includes all valid rows. AP uses only cap 100. Duplicate is an
  FP overlapping a nonignored same-class GT at the stated IoU. Switches
  change the winning pair for a retained GT. Greedy assignment and
  stable NMS preserve a score prefix, allowing higher floors to reuse
  that decoder's .001 matches. Every changed order or membership is
  evaluated again.
