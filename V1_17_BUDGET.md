# v1.17 · What if false positives, not scores, set the budget?

**Post hoc CPU exploration, not a change to the [frozen study](V1_17_ENDPOINTS.md).**
At the same .15 cutoff, 26s produced 9,013 more false positives. With
one global threshold calibrated on four folds and applied to the fifth,
26s instead gained **1,125 net hits at 8 fewer FP** across the five held-out
folds. Targeting the original hit count instead saved **3,720 FP at 11
fewer hits**. These are two different operating choices, not simultaneous
gains. Neither guarantees the budget on an individual fold or a new stream.

## Six operating points

COCO val2017, 5,000 images, 36,335 nonignored GT, IoU .50 only. Keep
v8s at .15 throughout: **17,831 TP, 19,034 FP**. Differences are 26s
minus v8s. Lost and gained compare annotation IDs, not score ranks.

| 26s rule | Threshold | TP | FP | Lost | Gained | ΔTP [95%] | ΔFP [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same cutoff | .15 | 20,858 | 28,047 | 2,247 | 5,274 | +3,027 [2,758, 3,288] | +9,013 [8,447, 9,552] |
| Higher fixed cutoff | .25 | 17,964 | 15,701 | 3,668 | 3,801 | +133 [−116, 366] | −3,333 [−3,817, −2,878] |
| Fit FP on all images | .21367246 | 18,956 | 19,034 | 3,145 | 4,270 | +1,125 [853, 1,366] | 0 [−3, 0] |
| Fit TP on all images | .25509077 | 17,831 | 15,323 | 3,735 | 3,735 | 0 [0, 2] | −3,711 [−4,447, −2,876] |
| Five-fold FP target | .21243–.21611 | 18,956 | 19,026 | 3,146 | 4,271 | +1,125 [856, 1,364] | −8 [−38, 28] |
| Five-fold TP target | .25139–.25719 | 17,820 | 15,314 | 3,742 | 3,731 | −11 [−32, 18] | −3,720 [−4,464, −2,881] |

The .25 comparison is a retrospective check, not an independently
chosen deployment default. Its TP interval includes zero. Fitting and
evaluating on all images describes the empirical trade-off, not out-of-sample
performance. Even exact TP equality there hides **3,735 replacements**.
The [unrounded results](results/endpoints/budget/summary.csv) include all
80 categories and totals (category 0). Use the stored thresholds rather
than the rounded display values for inclusive comparisons.

## Calibration and uncertainty

Use zero-based **manifest position modulo five**, not image ID or sorted
GT order. Hold out 1,000 images at a time. On the other 4,000 compute
the v8s totals, then choose among observed 26s scores in those images
after maxDets, retaining **all scores equal to the threshold**:

- FP target: lowest observed threshold with FP ≤ reference FP.
- TP target: highest observed threshold with TP ≥ reference TP.

Use one threshold across all classes. Ignored rows contribute neither TP
nor FP. Do not interpolate between scores, use validation scores to set
a boundary, or move to the next floating-point value above a rejected
group. Score gaps that are immaterial on training images can matter on
held-out images. Pool disjoint evaluation folds, not the fitted counts.

| Held-out fold | FP-fit threshold | ΔTP | ΔFP | TP-fit threshold | ΔTP | ΔFP |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .212435 | +301 | +114 | .251392 | +94 | −564 |
| 1 | .212568 | +186 | +101 | .257187 | −56 | −749 |
| 2 | .213470 | +237 | +18 | .254856 | +6 | −727 |
| 3 | .216106 | +212 | −242 | .255332 | −5 | −940 |
| 4 | .213664 | +189 | +1 | .256936 | −50 | −740 |

The [training budgets](results/endpoints/budget/folds.csv) were met exactly
in the original sample. Four evaluation folds exceeded their FP target;
three missed their TP target. The small pooled discrepancies mask cancellation.
For a hard limit, leave headroom and verify on independent target traffic.

Use 2,000 paired image bootstrap draws (NumPy PCG64 seed 11703), resampling
1,000 images with replacement **within each fixed fold**, keeping all copies
of an image together. Recompute both reference budgets and refit all
calibrated thresholds in every draw. Fixed thresholds stay fixed.
Intervals are marginal percentile bounds on counts for 5,000 images,
rounded here to nearest integers. They are conditional on this partition,
not simultaneous across categories. They do not cover distribution shift
or post hoc choice of operating points. Tight intervals on the targeted
metric reflect matching by construction and overlapping training sets,
not prediction intervals for a future batch. The [primary report](V1_17_RESULTS.md)
uses its own prespecified all-image resampling and rate denominators.

## Who benefits?

At the five-fold FP target, TP rose 6.31% relative to v8s, but **17.64%
of its hits disappeared**: 3,146 lost [3,009, 3,311], 4,271 gained
[4,054, 4,486]. At the TP target, FP fell 19.54% but 20.99% of previous
hits disappeared: 3,742 lost [3,602, 3,883], 3,731 gained [3,598, 3,873].
A global budget can redistribute errors across categories.

| Category | FP target: lost / gained | ΔTP [95%] | ΔFP | TP target: lost / gained | ΔTP [95%] | ΔFP |
|---|---:|---:|---:|---:|---:|---:|
| Person | 1,266 / 1,526 | +260 [104, 414] | +381 | 1,567 / 1,368 | −199 [−304, −88] | +34 |
| Dining table | 128 / 22 | −106 [−134, −79] | −476 | 137 / 18 | −119 [−149, −90] | −591 |
| Cup | 33 / 125 | +92 [60, 127] | −42 | 47 / 109 | +62 [34, 96] | −171 |
| Donut | 13 / 99 | +86 [46, 135] | +41 | 15 / 87 | +72 [33, 119] | −3 |

These are the four largest absolute TP changes under FP calibration,
selected descriptively. Net hits increased / decreased / tied in 58 / 21 / 1
classes at the FP target and 48 / 30 / 2 at the TP target. FP increased
in 42 classes even under the pooled FP constraint. Review priority classes
and actual regression cases before any rollout. A person-focused system,
for example, cannot infer a reduction in person FP from the pooled saving.

**Deployment boundary.** With no recalibration, use the measured .15
trade-off. Where the operating point can change, 26s merits a local
calibration and independent validation against the required FP or recall
budget. No new AP, latency, payload or PCIe comparison is inferred at
these thresholds. The original L4 timings apply only to .15. This does
not establish native equivalence or evaluate a different decoder.

## Reproduction

Run `python tools/endpoint_budget.py` from the repository root with
NumPy 1.26.4. It uses the [manifest order](results/endpoints/geometry-0.15.csv),
[GT ledger](results/endpoints/gt-0.15.csv), [sparse v8s false counts](results/endpoints/budget/v8_fp.csv)
and [ranked events](results/endpoints/budget/ranked.csv). In the latter,
position and rank are zero-based; gt is the matched annotation ID, 0 for
FP or −1 for ignored. Filter by the stored score and join on annotation
ID to recover individual transitions. Run `python -m unittest test_endpoint_results`
to verify ties, thresholds, category counts, folds and primary evidence.

To rebuild the two score inputs from the sealed private archive, run
`model/native/endpoint_replay.py RUN` from the staged input directory
with the original Python path. It verifies the manifest, annotations,
completion digest and all 5,000 quality files, then reruns COCOeval at
.15 on the actual host arrays and checks both sets of GT matches against
the public ledger. No inference. Within image/category, raising the
threshold keeps a prefix of stable score order: lower rows cannot change
earlier greedy matches or displace them under maxDets=100. As a separate
check, filtering the archived raw Top-300 **before** restoration and
rerunning COCOeval for the five alternative rules reproduced every pooled
TP, FP, lost and gained count.
