# Can 26s keep more v8s hits at the old FP budget?

**Yes at .50 versus a global cutoff. No policy clears the joint gate.**
Regularized class thresholds kept 707 more old hits than the archived five-fold
global rule at 41 fewer FP. The paired 95% gain interval was [620, 793].
Person alone gained 720 at 2,000 additional FP. The rest of the vocabulary lost
13 net. At .75 the class arm overspent by 694 and missed the retention target by
120. Keep the current deployment decision. Close this CPU study and advance
only the upstream attribution experiment.

[Protocol frozen at d8c753a](UPGRADE_PROTOCOL.md) · [v1.17 reference](V1_17_RESULTS.md) · [Original budget](V1_17_BUDGET.md)

## Held-out operating points

COCO val2017, 5,000 images. Common counts use the v8s .15 matched annotation
IDs at the indicated IoU. One selected set per arm serves both IoUs. AP uses
original scores on accepted rows over .50 through .95. Alerts count valid
rows before evaluator exclusions.

| 26s filter | FP50 | TP50 | Common / 17,831 | Lost / gained | FP75 | Common75 | AP | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Required | ≤19,034 | ≥17,831 | ≥16,048 | | ≤23,292 | ≥10,933 | | |
| Fixed .15 | 28,047 | 20,858 | 15,584 | 2,247 / 5,274 | 33,187 | 10,933 | 23.96 | 51,741 |
| Global | 19,026 | 18,956 | 14,685 | 3,146 / 4,271 | 23,525 | 10,424 | 23.12 | 40,145 |
| Class | 18,985 | 20,360 | **15,392** | 2,439 / 4,968 | 23,986 | 10,813 | 23.10 | 42,493 |
| Monotone | 19,000 | 20,210 | 15,349 | 2,482 / 4,861 | 23,987 | 10,761 | 22.99 | 42,303 |
| Context | 19,013 | 20,220 | 15,371 | 2,460 / 4,849 | 24,017 | 10,774 | 23.06 | 42,315 |

Class reached 86.32%, short by 656. Its 2,439 losses include 530 held by
26s .15, 1,429 first recovered by lowering .15 to .001 and 480 persistent.
Context recovered 143 old hits missed by class and dropped 164 held by class.
Its paired gain was **−21 [−67, +21]**, with 28 more FP. Monotone gave
−43 [−85, −4]. Among GT matched by both fixed .15 and each filter,
zero switched winning 26s rank at either IoU. The ID ledger includes the
union of hits, −1 for a miss and zero-based locations/ranks in separate
detector namespaces. Join to the v1.17 GT ledger for objects missed by all.

[Counts including 80 categories](results/upgrade/counts.csv) · [Hits](results/upgrade/hits.csv) · [AP, coverage and switches](results/upgrade/ap.csv) · [Cuts](results/upgrade/cuts.csv)

## Fold and priority failures

Signed FP changes use each fold's own v8s count. Strict common changes use
26s .15 at .75. Positive FP changes fail the fold gate. All learned arms
improved .50 TP in each fold. Global exceeded the .50 budget in four folds.

| Fold | Class ΔFP50 / ΔFP75 | Class Δcommon75 | Context ΔFP50 / ΔFP75 | Context Δcommon75 | Context − class common50 |
|---:|---:|---:|---:|---:|---:|
| 0 | +67 / +203 | −33 | +95 / +232 | −36 | −2 |
| 1 | +117 / +271 | −19 | +143 / +297 | −33 | −17 |
| 2 | +77 / +288 | 0 | +108 / +329 | −7 | +4 |
| 3 | −132 / −1 | −24 | −232 / −105 | −38 | −6 |
| 4 | −178 / −67 | −44 | −135 / −28 | −45 | 0 |

At .50, person had 6,417 old hits and 1,417 old FP. Dining table had
222 and 1,235. Compare each policy to a hindsight single-score prefix
within the same category at its realized FP cap over the .10 population.
All listed comparisons had exact FP matches. A positive excess loss fails.

| Filter | Person FP / lost | Excess lost | Dining table FP / lost | Excess lost |
|---|---:|---:|---:|---:|
| Global | 1,798 / 1,266 | 1 | 759 / 128 | 0 |
| Class | 3,798 / 546 | 0 | 333 / 172 | 1 |
| Monotone | 3,798 / 546 | 0 | 484 / 150 | 0 |
| Context | 3,798 / 546 | 0 | 613 / 139 | 0 |

All three learned policies exhausted the 14,132 person rows at .10.
The matched comparisons there have no selection headroom within this
population. Context saved 33 table hits versus class at 280 more table FP.
Its table gain at matched FP was 0 [−7, 6].

The [paired refits](results/upgrade/intervals.csv) include raw pooled
constraints, margins and fold margins. Positive room means fewer FP than
v8s. Gains are common hits except tp50_gain. above90 subtracts 0.9 times
the draw's old TP. Class FP50 room was 49 [−86, 146], FP75 room
−694 [−901, −522] and strict common change −120 [−182, −77].
Context gave 21 [−105, 136], −725 [−916, −516] and −159 [−213, −106].
Intervals are marginal percentiles over 1,000 within-fold image resamples
with all models and thresholds refitted. They condition on this partition
and previously studied data. A future deployment needs independent validation.

## Two hindsight bounds and the missing candidates

A separate exact-count DP rebuilt full tied prefixes from the sealed .001
replay. Within each group, count every FP and every old hit through each
equal-score block. Keep minimum cost for each attainable exact count,
combine groups by adding costs, then minimize over counts ≥16,048.
The budget remains pooled across all images.

| Oracle at .50 | Common at ≤19,034 FP | Gap to 90% | Minimum FP for 90% |
|---|---:|---:|---:|
| Global | 14,686 | 1,362 | 37,121 |
| One vector of 80 cutoffs | 15,625 | 423 | 25,109 |
| 80 categories × 5 folds | 15,910 | 138 | 20,874 |

A collection of five class rules can exceed the single-vector optimum
through extra cutoff freedom alone. The last row bounds fold-wise
original-score prefixes, including monotone cutoff policies. Context can
skip higher rows. None of the oracle assignments estimates generalization.
The .10 fitting floor further restricts the learned arms. [Bounds](results/upgrade/bounds.csv)

At .50 all 480 persistent losses were checked against every valid restored
rank, including scores below .001. Of the 28 with same-label support,
19 first qualify below .001, five beyond maxDets and four at a rank assigned
elsewhere. Of the remaining 452, **29** have a qualifying box only under
another label and **423** have no qualifying geometry even ignoring class.
Relabeling could address at most those 29 additional cases and could lose
other matches. At .75 the corresponding absences were 1,271 and 1,247 of
1,308. The 423 geometry failures and 423-hit single-vector gap are distinct
quantities. The support result alone allows up to 17,379 old hits at .50
before budget and assignment conflicts. [Per-GT audit](results/upgrade/support.csv)

Among the 423 geometry failures, 219 occurred on unfilled images at .001,
204 on filled images. For all 480 the split was 256 / 224. At .15 no image
filled Top-300. Raising capacity alone cannot add an above-cutoff pair there
under identical ranking. The archive cannot identify discarded candidates
on filled images. Filtering or suppressing returned boxes cannot create
absent geometry. Investigate the intact one-to-one head before truncation,
first checking production parity on 64 images, then tracing pair ranking,
label competition, cap and class-aware NMS on common tensors per
[the P1 plan](ROADMAP.md#p1--separate-candidate-loss-suppression-and-implementation-cost).
Keep the bus case separate. Defer GPU filtering and endpoint timing until
a decoder clears quality. This run used CPU only.

## Calibration and execution

For outer fold f (manifest index modulo five), train on three folds and
select one cutoff on (f+1) modulo five. The historical global control uses
all four outer training folds. Its .10 prefix already exceeds budget in every
fit, making lower groups irrelevant. All five observed cuts match v1.17
exactly. The inner scan counts common-population FP, a proxy when a
non-prefix deletion changes assignment. Every final set was restored and
rematched with historical COCOeval. The bootstrap reuses unchanged prefixes
and rematches groups with holes. Its point assignments agree row for row.
Replacing each held fold's targets and reference FP labels in turn left its
cutoffs and acceptance mask identical in a separate leakage check.

Context uses clipped center quartiles, relative area, original rank, signed
gap to the best competing label among all 300 identical padded boxes
(zero rival score if absent), best same-class IoU and count of other boxes
at IoU ≥.30 among valid .10 detections. The seven corrections use score
bands split at .15, .20, .30, .50 and .70. The preservation head predicts
a match to an old hit on the training population. Its ratio to predicted
FP is a selection utility. Every arm preserves score order and labels.
All fits run without v8s at inference. [Implementation](tools/upgrade_policy.py)

| Scores | Common Brier .50 / .75 | Accepted Brier .50 / .75 | Common IoU MAE .50 / .75 |
|---|---:|---:|---:|
| Raw (global) | .1738 / .1594 | .2112 / .2124 | .2862 / .3029 |
| Class | .1471 / .1370 | .1878 / .1889 | .2506 / .2535 |
| Monotone | .1515 / .1397 | .1927 / .1913 | .2602 / .2587 |
| Context | .1483 / .1361 | .1882 / .1856 | .2525 / .2505 |

The 68,010 common alerts yielded 64,284 scored rows at .50 and 63,932
at .75. Accepted populations differ. IoU MAE compares probability with
assigned overlap, using zero for FP. Reliability groups use predicted
deciles (0–9), restored pixel area (≤32², ≤96², larger) and COCO ID.
[Curves and support](results/upgrade/reliability.csv)

Cached FP32 Top-300 to accepted restored Python rows, µs per image on
an i7-8700. One warm pass then two measured passes rotating order,
10,000 calls per arm. Last column uses per-image differences within round.

| Arm | P50 | P95 | Median extra vs global |
|---|---:|---:|---:|
| Fixed | 246 | 399 | 18 |
| Global | 225 | 347 | 0 |
| Class | 283 | 429 | 51 |
| Monotone | 279 | 418 | 47 |
| Context | 1,255 | 3,847 | 1,031 |

Other tasks overlapped this CPU run. Use these observations only as a
rough implementation cost reference. The context timer includes feature construction and the shared prediction
routine including diagnostic heads. All timed outputs matched the selected
rank lists. Round medians varied (context 1,520 and 1,040 µs).
Graph execution, transfer, loading and
evaluation are outside the timer. The 7,200-byte tensor still returns in
full. Endpoint speed remains unmeasured. [Host samples](results/upgrade/host.csv)

## Reproduction

Python 3.10.20, NumPy 1.26.4, pycocotools 2.0.7. Use the
[frozen replay setup](REPRODUCE.md#frozen-archive-replay) with a clean
C17, INPUT17 and ENDPOINT. From this report checkout run the following
with its replay function and Python environment. host.csv varies by run.

```bash
python tools/check_replay.py
mkdir -p .work
CACHE="$REPORT/.work/audit.npz"
replay "$C17" "$INPUT17" "$REPORT/tools/upgrade_audit.py" "$ENDPOINT" "$CACHE"
replay "$C17" "$INPUT17" "$REPORT/tools/upgrade_policy.py" "$CACHE" intervals
replay "$C17" "$INPUT17" "$REPORT/tools/upgrade_report.py" "$CACHE" report
replay "$C17" "$INPUT17" "$REPORT/tools/upgrade_report.py" "$CACHE" time
PYTHONPATH=model:model/native:tools python -m unittest test_upgrade test_retention test_endpoint_results
```

The scratch cache contains private arrays. Rebuild it from verified inputs
before downstream runs. Public checks reconcile the hit ledger, folds,
category totals, constraints and support, and exercise tied thresholds,
isotonic pooling and reassignment.
