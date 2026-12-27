# Returned-row retention study · CPU protocol

Post hoc on the known v1.17 manifest. Freeze before fitting. One run, no model expansion.
The descriptive oracle and support audit use all labels and supply no fitted inputs.

## Population

Use the independent v1.17 endpoints, collection 10cb654, replay 2b18e31.
Check source, manifest order, annotations, complete and timing seals, each quality
digest and both .15 assignments against the public record. Replay 26s at .001 too.
Count a common hit by image, category and annotation. Use v8s .15 as reference.
All 300 ranks enter the support audit, including the tail below .001. Count geometry
before assignment and separately test any label. Keep equal-score groups intact
in prefix bounds. Budget is shared even across the 400 category × fold groups.

For learning and common-population probability scoring take restored nonempty
26s rows from .10 inclusive (a bounded extension below .15). Allow repeated boxes
and labels. Apply inclusive filters, original order and scores, historical restoration,
COCO all-area maxDets 100 per image/category and fresh assignment. Exclude crowd
ignores and trimmed rows from probability targets and counts. Keep them in alert
volume before evaluator truncation. No reranking, box or label edits, extra head
or reference fallback. At inference use only the ranked tensor and image dimensions.

## Training

Hold out position mod 5. For each outer fold f use (f+1) mod 5 for inner
cutoff selection, the other three for learning. Keep these fits when scoring f.
The archived global control uses all four training folds as in v1.17.
For learned arms pick the lowest observed inner cutoff within the inner v8s .50 FP
budget, preserving ties. Use evaluated common-row FP labels for this scan,
then rematch accepted rows. Report overshoots. No held-out adjustment.

- Global and fixed .15 use raw probability scores. Reproduce global training on
  all evaluated ranks down to .001 and check every threshold against the ledger.
- Class baseline adds a class log odds correction to logit(score) using the
  ratio of observed to raw-expected odds with 50 pseudo-observations at the
  class mean raw score. Zero support gives zero correction.
- Monotone calibration uses .05-wide score bins with 50 pseudo-observations
  per class/bin at pooled bin correctness (fallback bin center), weighted
  isotonic regression and linear interpolation between centers. Filter on .50
  probability. Fit .75 separately for reporting.
- One context filter estimates .50 and .75 correctness and .50 old-hit match.
  Start with the monotone fit for each target. Add half the mean of smoothed
  log odds corrections conditional on score band for center x/y, relative
  area, rank, best other label score gap on identical padded coordinates,
  strongest same-label neighbor IoU and local density. Use 20 pseudo-observations
  per cell. Rank for acceptance by predicted old-hit probability divided by
  predicted .50 FP probability. Retain original scores for matching and AP.

## Gates and reporting

Require pooled .50 FP ≤19,034, TP ≥17,831 and common ≥16,048 (90% stress);
.75 FP ≤23,292 and common ≥10,933. Each fold must meet its own v8s .50
FP and TP limits and .75 FP limit and keep at least fixed .15 26s .75 common.
Require no extra .50 losses for person (1) and dining table (67) versus
a pooled original-score prefix at the policy's own class FP cap. Use the
lowest feasible observed cutoff, disclose FP slack. This retrospective
comparison cannot set thresholds. Require positive lower 95% bound on
paired .50 common gain over the class arm. Report marginal percentile
intervals on constraints and contrasts via 1,000 paired image draws
(PCG64 11704, replacement within fixed folds, refit including cutoff selection,
all copies together). Conditional on partition and design, exploratory.

Publish pooled accepted COCO AP, fold and category counts at both IoUs,
lost/gained IDs, changes of winning rank vs fixed 26s, alert volume, coverage,
Brier, binned reliability by score, size and category and mean absolute
probability error against assigned IoU (zero for FP) on common and accepted
rows. Compare feasible common counts and show violations without tuning.
Time incremental host work in a separate single-process pass over cached
arrays including features, prediction and filtering. Report reference path
and measurement boundary. Use support gaps to decide on upstream tracing.
Device optimization requires quality and separate endpoint evidence.
