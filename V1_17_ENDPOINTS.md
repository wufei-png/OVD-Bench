# Frozen study · two deployed ORT endpoints

**Approved independently of native parity.** Both native-equivalence
studies ended in rejection. Their gates and reports remain in place.
The estimand here is the difference a caller sees when switching between
two specific deployed configurations, not a proxy for native accuracy,
architecture, or uncapped model quality. If native interchangeability is
required, these deployments do not qualify.

## Scope and integrity

Use a separate endpoint-only entry point and offline
analysis before collection. Do not call either failed gate with a bypass,
retune, change providers or reclassify the holdout. Keep the original graph,
checkpoint, prompt, encoder, filter, input, environment and code digests.
Use the same ordered 5,000-image manifest, including earlier diagnostic
images; this is a descriptive benchmark, not a fresh holdout.

Use one scheduler-reserved full L4, TF32 off, ORT 1.20.2 CUDA HEURISTIC,
FP32, B=1, 1280, K=80, exact runtime text rows per model. Preserve v8s
winner selection on GPU and class-aware .45 NMS on CPU. Keep 26s one-to-one
two-stage Top-300, no extra suppression. Retain placement, provider,
allocation, restart, process and disk checks. Verify bound outputs against
each endpoint's own decoder, not native parity. Stop on artifact, isolation,
coverage, nonfinite, shape, binding or repeatability errors. Preserve the
first invalid call. Require 5,000 unique image pairs, and exact per-image
quality hashes on every warm-up and timed final. Do not select a faster
variant from multiple attempts.

## Outcomes fixed before collection

* **Quality:** at inclusive .15 and .001, report each endpoint's COCO
  AP, AP50, AP75 and AR100 and signed differences (26s minus v8s) in
  percentage points. Report rank-300 occupancy at each floor and images
  with fewer than 300 available rows above the floor. A filled cap is a
  censoring indicator, not a count of missing detections. No extrapolation
  beyond the returned rows.
* **Operational impact:** retain paired nonignored GT outcomes at .50/.75,
  and include .85 as a prespecified secondary diagnostic motivated by the
  racket example. At each IoU report hit by both, v8s only (lost), 26s
  only (gained), neither, FP counts and differences per 1,000 images.
  Publish denominators, changes by category and cap-occupied versus
  non-occupied images. Do not infer a causal cap effect. Report unmatched
  detections and paired score differences for same-class boxes matched
  greedily by descending IoU at .50/.75 with stable index tie breaks.
  Do not match cross-model ranks to anchors. The current scorer needs the
  secondary .85 ledger and matched-score reporting before launch.
* **Latency:** use the [existing boundary and schedule](V1_17_PROTOCOL.md)
  unchanged. 125 blocks × 40 images, two counterbalanced AB/BA rounds,
  three warm-ups per model/block/round. Synchronize input upload before
  starting the clock; stop after host-ready Runtime.final at .15. Include
  the actual return and postprocessing. Report both P50/P95, paired delta
  distribution and mean; also report differences of endpoint percentiles.
  Use 2,000 paired block resamples (seed 117, both rounds together) for
  percentile 95% intervals. No warm-ups in statistics.
* **Transport:** follow the [accounting plan](V1_17_COLLECTION.md). Report
  raw output bytes, estimated useful payload, final array bytes and the
  fraction of paired images above/equal/below break-even. Report count
  bins and association with two-round per-image mean latency. v8s count is
  pre-NMS; 26s count is post-cap and post-cutoff. Neither association nor
  the payload formula measures PCIe transactions or isolates copy time.
  Do not introduce instrumentation inside the timed interval.

Publish native failures beside the endpoint results. Do not characterize
the endpoint delta as a measured effect of export drift: a two-endpoint
comparison cannot separate export, detector, vocabulary and decoder effects.

## Analysis lock

Run `endpoint_run.py RUN` once with externally verified STUDY_UUID and
STUDY_SEAL as in the collection plan. Require endpoint.json and recheck
the seal before offline deployment_quality.py, deployment_timing.py and
endpoint_stats.py (same RUN argument, from the staged input directory).
Timing rows include both rounds in ns, a/b denoting rounds 0/1, not order.
Cross-check counts and final bytes including warm-ups against quality replay.

Retain sorted image/category/GT keys and matched location (v8s) or zero-based
output rank (26s), -1 for a miss, at all ten IoUs .50:.05:.95. Use v1.16
paired image percentile bootstrap at .15 in manifest order: 2,000 pooled AP
reconstructions (11602, verify point AP within 1e-6 pp and common class
support), 10,000 draws (11601) for GT loss, gain and net / eligible GT,
loss / v8s hits and FP change / image. Intervals are marginal, descriptive,
not simultaneous guarantees. Categories use all 5,000 images as exposure;
filled/unfilled strata use their own image totals. No rank-to-location
replacement metric. Score deltas use all matched pairs, before maxDets.

Count distinct classes beyond the first per identical padded 26s xyxy
tuple above each floor, not assumed anchor IDs or false positives.
Separately count rows past 100 per image/category after clipping, before
ignore handling. No attribution of lost GT to these counts. Only
`endpoint_case.py TRACE OUTPUT` replays the already archived 211674
dense tensors with and without global truncation at .001, retaining
maxDets and ignore rules. No new dense output or decoder arm; defer
systematic ablation to v1.19.

## Budget

10,000 quality + 20,000 timed + 1,500 warm-up calls, plus untimed placement
and integrity checks. Reserve 0.5–1.25 L4 hours for the paired pass plus
0.1–0.25 for setup/checks, 0.25–1 CPU hour for scoring, and 10–16 GiB scratch
in addition to staged inputs and dependencies. Keep at least 10 GiB free.
Planning estimates only. Excludes implementation,
queueing and transfer. No new native gate or diagnostic sweep.
