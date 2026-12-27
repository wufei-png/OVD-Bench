# v1.17 · Should a v8s caller switch to YOLOE-26s?

**For more coverage at .15, consider 26s. For a 20 ms P95 inference
budget or fewer false positives at that same cutoff, keep v8s.** At .15, 26s
gained 2.489 AP points but added 3.053 ms to endpoint P95 and increased
estimated return payload on 99.48% of images. At GT IoU .50, each 1,000
images brought 1,054.8 newly matched objects, 449.4 lost matches and
1,802.6 more false positives. That's roughly three additional FP per net
additional hit, before accounting for the different costs of individual
misses. A ranking improvement is not an operating-point precision guarantee.

**Post hoc, CPU only:** [matching the error budget](V1_17_BUDGET.md)
changes the decision. With five-fold FP calibration at IoU .50, 26s
gained 1,125 net hits with 8 fewer FP overall, but exceeded the reference
FP count in four folds. No latency was measured at recalibrated thresholds.

This is one [independently frozen comparison](V1_17_ENDPOINTS.md) of two
**ORT deployments**. The v8s [D64 box failure](V1_17_D64.md) and 26s
[holdout score failures](V1_17_HOLDOUT.md) still stand. Neither qualifies
if native equivalence is required. These differences cannot be attributed
to export drift, model architecture, prompt encoder or decoder alone.

## Accuracy and prediction changes

COCO val2017, same 5,000 images, including diagnostic images. FP32, B=1,
1280², 80 ordered COCO prompts, each model's own runtime text embeddings.
v8s keeps the winning class per location with GPU filtering and .45 CPU
class-aware NMS. 26s uses the one-to-one head, two-stage global Top-300
and no second suppression. Both floors are inclusive; deltas are 26s
minus v8s in percentage points.

| Floor | Endpoint | AP | AP50 | AP75 | AR100 |
|---|---|---:|---:|---:|---:|
| .15 | v8s | 21.473 | 34.730 | 22.417 | 32.848 |
| | 26s | 23.961 | 39.229 | 25.127 | 38.256 |
| | Δ | +2.489 | +4.498 | +2.710 | +5.407 |
| .001 | v8s | 24.124 | 40.323 | 24.605 | 48.041 |
| | 26s, capped | 26.103 | 43.315 | 27.158 | 55.641 |
| | Δ | +1.978 | +2.992 | +2.553 | +7.599 |

Primary [paired AP difference](results/endpoints/ap_delta.csv):
**+2.489 [1.940, 3.103]**. Reused the v1.16 image bootstrap and pooled
101-point precision reconstruction, 2,000 valid draws (seed 11602);
one draw changed class support identically on both sides. Point estimates
reproduced COCOeval within 1e-6 points. No threshold optimization.
The low floor is an offline sensitivity check, not a second timing arm.

### Which objects change at .15?

There are 36,335 eligible nonignored GT. Lost means only v8s hit the
annotation, gained means only 26s did. Annotations are matched within
category by COCOeval, independently at each IoU.

| IoU | Both | Lost | Gained | Neither | Net / 1k images | FP v8s → 26s | ΔFP / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|
| .50 | 15,584 | 2,247 | 5,274 | 13,230 | +605.4 | 19,034 → 28,047 | +1,802.6 |
| .75 | 10,933 | 2,444 | 4,476 | 18,482 | +406.4 | 23,292 → 33,187 | +1,979.0 |
| .85 | 7,033 | 2,361 | 3,358 | 23,583 | +199.4 | 27,001 → 37,797 | +2,159.2 |

[Paired image intervals](results/endpoints/interval.csv), 10,000 draws
(seed 11601). Percent of eligible GT except last column, which conditions
on v8s hits. All intervals here and below are marginal 95% percentiles,
not simultaneous guarantees or estimates of new-device variation.

| IoU | Lost % | Gained % | Net pp | Lost / v8s hits % |
|---|---:|---:|---:|---:|
| .50 | 6.18 [5.90, 6.47] | 14.51 [13.99, 15.03] | +8.33 [7.70, 8.95] | 12.60 [12.05, 13.17] |
| .75 | 6.73 [6.44, 7.02] | 12.32 [11.88, 12.75] | +5.59 [5.02, 6.15] | 18.27 [17.54, 19.02] |
| .85 | 6.50 [6.22, 6.78] | 9.24 [8.88, 9.60] | +2.74 [2.27, 3.22] | 25.13 [24.17, 26.10] |

At .50 the FP increase was 1.803 [1.691, 1.914] per image. Losses affected
1,714 images; 909 contained both losses and gains. Of 80 categories, 67
had positive net hits and 13 negative. Person gained 1,803 and lost 834;
dining table gained 35 and lost 110. At .95 overall net was −26
(−0.072 pp [−0.294, +0.153]). Review the [category and cap strata](results/endpoints/counts.csv)
for the intended application, especially for strict localization.

Cross-model geometry is a different question. Match restored nonempty
boxes of the same class greedily by descending IoU before evaluator limits.
At .15, of 38,135 vs 51,741 rows:

| Match IoU | Pairs | Unmatched v8s / 26s | Mean Δscore | P05 / median / P95 Δscore |
|---|---:|---:|---:|---:|
| .50 | 24,900 | 13,235 / 26,841 | +.0912 | −.2961 / +.0847 / +.4670 |
| .75 | 21,308 | 16,827 / 30,433 | +.1041 | −.2722 / +.0963 / +.4735 |

Even matched scores move in both directions. Revalidate thresholds, class
regressions and alert volume before replacing the endpoint. These are
selected pairs, not a calibration measurement. See [.15](results/endpoints/score-0.15.json)
and [.001](results/endpoints/score-0.001.json) for both distributions.

## Three different limits

| Floor | 26s filled / unfilled images | Returned 26s rows | Distinct boxes | Multi-class boxes | Extra classes | maxDets excluded v8s / 26s |
|---|---:|---:|---:|---:|---:|---:|
| .15 | 0 / 5,000 | 51,741 | 44,715 | 5,492 | 7,026 | 0 / 74 |
| .001 | 2,127 / 2,873 | 1,074,720 | 465,275 | 185,690 | 609,445 | 33,251 / 6,616 |

1. **Global cap.** At .001, rank 300 cleared the floor on 42.54% of
   images. The filled group contained 24,418 GT (.50 lost/gained
   1,290/2,194); the rest contained 11,917 (594/825). Different scene
   densities make these groups nonexchangeable. Occupancy is not proof of
   a missing pair, much less a missed TP. The production output does not
   expose rank 301. At .15 no image filled the cap.
2. **Shared geometry.** Count distinct labels per exactly equal padded xyxy
   within each image, not inferred anchor identities. A [post hoc join](results/endpoints/labels.csv)
   of unchanged ranks to the GT ledgers found 758 of the 7,026 additional
   class rows at .15 matched at IoU .50 (577 at .75). At .001, 2,918
   additional rows matched at .50. These are observed assignments, not
   incremental TP under a one-class decoder. No row was removed or reranked.
3. **Evaluator limit.** After restoration and clipping, COCOeval keeps at
   most 100 detections **per image and category**, not per image globally.
   At .15 this trimmed 26s on three images despite zero filled global caps.
   At .001 clipping first removed 3,143 / 231 empty boxes; maxDets then
   trimmed rows on 315 / 211 images. Ignored detections are separate:
   for example .15, IoU .50, 26s had 51,741 − 74 − 20,858 TP − 28,047 FP
   = 2,762 ignored rows.

### A verified exception, not a prevalence estimate

[Image 211674](results/endpoints/case.csv), score ≥ .001. Replayed the
[archived trace](results/score_trace/peaks.csv) separately for native
and CUDA. Both had 427 eligible pairs on 283 positions. Anchor 32662
ranked 270th by best score, inside the first stage. Its bus pair ranked
393rd globally but 19th within class, with no tie at this pair or at
the returned boundary. It was excluded by the second stage, not maxDets.
The production 300 rows reproduced the CUDA archive exactly.

| Same evaluator, IoU .60 | Valid | maxDets excluded | Ignored | TP | FP | GT 166500 |
|---|---:|---:|---:|---:|---:|---|
| Returned | 300 | 16 | 7 | 12 | 265 | missed |
| All eligible pairs, offline | 427 | 48 | 7 | 13 | 359 | 32662, IoU .641878 |

The other 32 extra rows were excluded by maxDets. At .50 another returned
location already matched this bus; at .65 the recovered box is insufficient.
In the full comparison v8s hit this GT at .60 (location 32779). No
uncapped full-set estimate or decoder ablation was run; defer to v1.19.

## Latency and return cost

One reserved L4, ORT 1.20.2 CUDA HEURISTIC, TF32 off. Synchronized upload
precedes the clock. Include execution through host-ready Runtime.final at
.15; exclude preprocessing, text work, binding and warm-ups. The [10,000
matched calls](results/endpoints/times.csv) per model use 125 blocks × 40
images × two counterbalanced rounds. Resample paired blocks with both
rounds together 2,000 times (seed 117).

| Estimand, ms | P50 [95% interval] | P95 [95% interval] |
|---|---:|---:|
| v8s | 18.019 [17.996, 18.037] | 18.681 [18.650, 18.716] |
| 26s | 20.766 [20.754, 20.776] | 21.734 [21.709, 21.759] |
| Difference of endpoint percentiles | +2.747 [2.728, 2.770] | +3.053 [3.009, 3.088] |
| Percentile of paired differences | +2.735 [2.713, 2.755] | +3.722 [3.687, 3.757] |

Mean paired change +2.716 [2.694, 2.739] ms. 26s was faster on only
12/10,000 pairs. Use endpoint percentiles for a stage budget, paired
differences for per-request changes. Neither measures end-to-end service
latency under concurrent load.

| Bytes per image | v8s mean / P50 / P95 | 26s mean / P50 / P95 |
|---|---:|---:|
| Logical FP32 device output | 11,289,600 fixed | 7,200 fixed |
| Estimated useful return | 1,380.6 / 1,068 / 3,504 | 7,200 fixed |
| Final host array | 213.6 / 168 / 532 | 289.7 / 224 / 784 |

**Physical PCIe traffic was not measured.** v8s writes C candidate rows
to mapped memory before NMS (4 + 28C bytes including the count); 26s
returns all ranks before host filtering. The final array (28F) is not
another transfer. The smaller logical tensor thus needed an estimated
5.22× the mean useful payload. At break-even C=257, 4,974 images were
below, zero equal and 26 above. Even there a payload advantage need not
translate to lower latency.

[All count bins](results/endpoints/latency.json) use two-round mean ms
per image. v8s pre-NMS count correlated with latency (Pearson .668):
10–49 candidates averaged 17.928 ms (3,044 images), 100–256 averaged
18.467 (448), and 258+ averaged 20.168 (26). 26s post-cap, post-floor
count had r = −.012 with latency and no effect on the fixed payload.
These counts describe different stages. Correlations do not isolate
transfer or suppression cost.

## Audit and reproduction

Run `endpoint01`, 2026-12-27, frozen revision
`10cb6545d4efb105943897353a1a3429dc64c3ac`. Driver 570.133.07,
23,034 MiB, one allocation, no restart or observed overlap in 1,700
samples (maximum gap 1.604 s). [Placement](results/endpoints/placement.json):
64 / 102 CUDA convolutions, both 26s TopK on CUDA. The two untimed
profiles used only the production graphs. Quality verified both bound
decoders for all 5,000 pairs. All 1,500 warm-ups and 20,000 timed calls
reproduced their quality hashes; candidate counts and final bytes agreed.
No additional GPU arm. Allocation through deletion took 33 min 42 s
(~0.56 L4 h); 3.4 GiB run archive, 46 GiB free afterward on the worker.
Offline scoring, timing and bootstrap took 205, 2 and 141 s respectively,
plus 32 s for the descriptive label join. Excludes staging and transfer.

Use the [sealed inputs](results/endpoints/inputs.sha256), [execution
instructions](V1_17_ENDPOINTS.md) and [return accounting](V1_17_COLLECTION.md).
Private seal and evidence hashes are in [provenance](results/endpoints/provenance.json);
private allocations, original inputs and binary archives are not published.
For the additional join run `endpoint_labels.py RUN` after scoring.
Public [primary](results/endpoints/gt-0.15.csv) and [low-floor](results/endpoints/gt-0.001.csv)
ledgers use COCO IDs and IoU percent suffixes, −1 for misses, zero-based
v8s locations and 26s ranks. The two namespaces are not comparable.
Geometry files follow manifest order; times are ns with a/b for rounds
0/1. Run `python -m unittest test_endpoint_results` to recheck published
totals, signed latency estimands, payload and the archive counterexample.
