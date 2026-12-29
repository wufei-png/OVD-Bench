# Mask-only boundary development on CPU

December 27, 2026 · [Frozen transfer protocol](BOUNDARY_PROTOCOL.md) · [Per-treatment evidence](results/boundary/cpu.csv)

**The single Mask probe localized the first observed strict win at the predicted upper side in 64/64 image-direction pairs.** Every lower side was unchanged. At t=1 all 64 first changed at block 12. Near the boundary only nine did. Four strict wins left even the sigmoid unchanged. These are sampled FP32 observations on reused images.

## Timing and localization

| Direction | Predicted range | Median | Upper side 12 / 15 / 18 / 21 | Exact singleton coordinates |
|---|---|---:|---|---:|
| Empty | .034485–.169662 | .090727 | 4 / 0 / 4 / 24 | 32/32 |
| Zero | .037824–.108162 | .063344 | 5 / 0 / 10 / 17 | 32/32 |

All 64 forecasts were finite, positive, inside (0,1) and unique. Observed brackets covered 64/64 at width .0002 (median and P95). Each upper side had exactly one strict win across all four blocks. No upstream discrepancies, empirical abstentions, unresolved brackets, sampled reversals or ties for the minimum occurred. Repeat tied the active maximum somewhere in all 128 image/block combinations. Mean had no strict wins. Both controls matched Mask at every measured stage. All 64 pairs abstain from a numerical certificate.

Assuming a single transition, absolute error for the estimated infimum lies in [0,.0001] on each bracket. The corresponding mean absolute error intervals for constants .05 and .10 are [.034437,.034637] and [.032230,.032430]. The center is chosen by the predictor, so midpoint error would be zero by construction. Finer error, unobserved earlier FP32 excursions and site identity arbitrarily close to the infimum remain unresolved. The [protocol](BOUNDARY_PROTOCOL.md) adds forecast-independent bisection. At the upper side constant block 12 gets 9/64 and constant 21 gets 41/64. A post hoc fixed site (21,1,35,1) gets 9/64. For image 41488 toward Empty the estimate .091231 points to (18,2,10,78), while the endpoint first changes at 12.

| Fixed-point rule, strict t above estimate | TP | FP | TN | FN | Accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Mask | 112 | 0 | 80 | 0 | 100% | 100% |
| Constant .05 | 112 | 16 | 64 | 0 | 91.67% | 90% |
| Constant .10 | 64 | 0 | 80 | 48 | 75% | 78.57% |

At .01 none changed, at .10 Empty changed on 18 images and Zero on 30, and at 1 both changed on every image. Only .10 contains both outcomes. Paired image bootstrap 95% percentile intervals for accuracy gains in percentage points were [5.73,10.94] versus .05 and [22.40,27.60] versus .10. For upper-side block gains they were [75.00,95.31] versus 12 and [25.00,46.88] versus 21. Use NumPy default_rng(20261227).integers(32,size=(10000,32)) on manifest indices, retaining both directions and all points. Uniform success in this sample gives no population guarantee.

## Propagation and counterexamples

Counts are images with any changed value. Scores and boxes had identical change counts, as did sigmoid and gated features. The GT columns count annotation losses/gains/location switches relative to Mask (37 and 30 matched).

| Arm | Maximum | Feature | Scores | Winner | Members | Rank | Kept IDs | Records | GT .50 | GT .75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Empty high | 32 | 32 | 32 | 23 | 0 | 0 | 0 | 1 | 0/0/0 | 0/0/0 |
| Zero high | 32 | 28 | 28 | 17 | 0 | 0 | 0 | 1 | 0/0/0 | 0/0/0 |
| Empty .10 | 18 | 18 | 18 | 16 | 0 | 0 | 0 | 1 | 0/0/0 | 0/0/0 |
| Zero .10 | 30 | 30 | 30 | 28 | 0 | 0 | 0 | 7 | 0/0/0 | 0/0/0 |
| Empty 1 | 32 | 32 | 32 | 32 | 23 | 23 | 22 | 23 | 21/0/14 | 18/0/10 |
| Zero 1 | 32 | 32 | 32 | 32 | 2 | 13 | 3 | 22 | 0/1/2 | 0/1/2 |

* Zero high on **508917, 391375, 308391, 119516** changed the maximum alone. On 119516 a strict excess of .00004196167 at (21,5,22,22) left sigmoid bytes unchanged. The Zero endpoint gained GT 1734828 at location 29038 at both IoUs.
* Only **489924** changed a kept FP32 record on either upper side, for both directions. All upper-side ordered kept IDs and GT assignments agreed. All lower sides and .01 matched throughout.
* At the endpoint Zero had 485,624 strict wins versus Empty's 371,853. Empty lost 21 GT at .50, including seven on 508917, while Zero lost none. Net FP changes were −5/−8 for Empty and 0/0 for Zero. Counts include downstream wins after inputs have changed. The CSV preserves every transition and exception, including the two Zero switches (384666 and 34760). No individual winning slot has been isolated as the cause of a GT change.

## Measured CPU cost

All 416 ordinary/probe pairs matched on every FP32 output byte (832 calls). On an i7-8700 the fresh run took 852.49 s wall. Summed session.run times were 383.54 s ordinary and 392.05 s tapped, including 37.70 and 38.54 s for the 32 references. The remainder includes input checks, startup, reductions, scoring and I/O. The private directory used 5.7 MiB. Observation JSONL SHA-256 was `2921a85afbdba125558cad2cd3f0ad88f0b91cc55ff1be0c2187d8e157a159ee`. See the [T4 results](BOUNDARY_RESULTS.md#collection-and-verification) for the measured transfer cost.

## Design and provenance

Development only. First 32 entries in the sealed v1.16 COCO val2017 manifest, within historical D64. The five ordered prompts are person, chair, book, bottle, cup (IDs 1,62,84,44,47), with 55 eligible GT. These images and endpoint behavior have informed the design. The pilot makes no population or transfer claim.

The [collector](tools/boundary_cpu.py) runs the pinned shared-mask YOLOv8s-worldv2 graph at 1280², B=1, W=80, FP32. Ordinary and tapped paths use ORT 1.20.2 CPUExecutionProvider, four intra-op threads each, sequential calls, NumPy 1.26.4 and ONNX 1.16.0. The tapped graph exposes incoming visual vectors, pre-exclusion logits, effective maxima, sigmoid and gated features for 12/15/18/21. The Mask pass excludes the encoded empty row and 74 zeros throughout. FP64 interpolation of these endpoint logits and the active-logit mean yields the estimated infimum and all minimizing sites. Each admission fills all 75 spare rows, with one FP32 cast after FP64 interpolation of the embeddings. Only active classes compete at decoding.

Before any admission, all 32 Mask outputs, plans and point schedules were written read-only and hashed locally. SHA-256 `e1fdfe1b1dbd82b8d281d924d30512e8a4d8a77a0e4259f5a9bcc4cb9f30678e`. This is a local ordering check without external timestamp. An earlier incomplete reference-only attempt was stopped to correct per-category FP aggregation. The fresh run used its own directory. Each image has two controls and two directions × five tests. Fixed t=.01, .10, 1 are independent of predictions. Low/high use t̂ ± .0001. Baseline choices and analyses are development diagnostics.

## Evidence fields

One row per admission, in collection order. Positions use zero-based head/y/x after the graph block number. Lists use pipes. `visual` and `active` list blocks with changed incoming vectors and active logits. `maximum`, `sigmoid` and `feature` compare FP32 bytes at each named tensor. `direct_wins` and `excess` count strict spare wins and give largest signed spare-minus-active logit on actual inputs at each block. `first_count` counts winning slots at the first changed maximum, with a coordinate for a singleton. The raw ledger keeps all such slots. `issues` flags disagreement on crossing, upper-side singleton localization, upstream consistency or output bypass.

`output` lists changed fields. Scores and boxes cover all 33,600 locations. Winners use first argmax, members use inclusive .15, rank is stable descending, kept compares ordered (location,label) after class-aware .45 NMS, records includes FP32 scores and boxes before restoration. GT columns list annotation:old_location>new_location at IoU .50 and .75, with −1 for a miss. FP columns are signed count differences. Scoring uses [restoration and Pool](model/native/val_score.py), including COCO ignore handling and maxDets 100. Equal locations can have changed winning scores and boxes. The pilot records stage changes and assignment associations. Suppressor-level attribution and a prospective GT risk comparison appear in the [transfer study](BOUNDARY_RESULTS.md).

## Reproduce

Use the [study environment](REPRODUCE.md#padding-and-batch-study-environment) from the project root. Set absolute paths for the original v1.16 inputs including val2017, full-01 archive, v1.18 replay tree at `6c0e309`, model directory with world-mask.onnx and world.npy, v1.18 blanks.npz and a fresh output directory. The original replay tree verified the 5,000-image assignment, manifest, decoder, source and annotation identities. The new pilot checks input digests against the public identity and verifies each preprocessed tensor. Keep the pinned historical checkout and archives read-only.

```bash
export PROMPTS=80 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
(
  cd "$INPUT16" || exit 1
  export PYTHONPATH="$C18:$C18/model:$C18/model/native:$C18/tools"
  python -c 'from pathlib import Path; import sys, paired; print(len(paired.assignment(Path(sys.argv[1]))))' "$ARCHIVE"
) || exit 1
cmp "$ARCHIVE/identity.json" results/paired/identity.json || exit 1
export PYTHONPATH="$PWD:$PWD/model:$PWD/model/native:$PWD/tools"
python -m unittest test_boundary test_invariance test_blank_full test_blank test_padding
python tools/boundary_cpu.py "$INPUT16" "$MODELS" "$BLANK" "$OUT"
python tools/boundary_report.py "$OUT" "$OUT/cpu.csv"
diff -u results/boundary/cpu.csv "$OUT/cpu.csv"
```

Host-specific FP32 differences require a fresh ledger and discrepancy review. Private raw observations, model binaries, text vectors, annotations and timings stay outside the repository.
