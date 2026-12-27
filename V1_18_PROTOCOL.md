# OVD-Bench v1.18 · When can spare text rows change a detection?

**Approved, December 26, 2026.** Freeze this protocol and the collection and scoring code together before deployment. Run A first and proceed automatically to B after acceptance. The [v1.16 review](V1_16_REVIEW.md#research-assessment) motivates two distinct tests. Explain known failures on a selected sample. Then predict agreement on a new combination of prompts over reused images. Neither stage estimates performance on unseen datasets.

## Prediction and failure rules

For each head, let `a_j = A x_j + b` denote an active projection and `p` a spare projection. If `p = Σ λ_j a_j` with nonnegative weights summing to one, `v·p ≤ max_j v·a_j` for every visual vector `v`. Conversely a point outside the projected hull admits a separating direction. The network need never produce that direction. Test the projected space separately at each head. Input hull membership is sufficient, and a projection can also collapse an outside point into the hull.

The frozen path applies `Cast → Expand → MatMul → Add → Reshape → Einsum`. All four attention contractions `bmchw,bnmc→bmhwn` reduce over the last (text) axis. The separate classification path normalizes each row along its embedding axis and preserves `k` in `bchw,bkc→bkhw` at all three scales. Thus classifier normalization does not renormalize the fill entering attention. Exclude spare classes before label selection.

If all preceding gates agree, the next block receives the same visual input. Induction predicts **zero strict spare wins and identical active output** for copies of row zero and the unnormalized mean, in exact arithmetic at fixed width. A tie preserves the maximum. FP32 averaging and projection can round. Normalizing the mean again invalidates the argument. Zero wins exactly when every active pre-bias contribution is negative at that slot. Neither literal zero nor an encoded blank carries a general guarantee. Changing width can change numerical execution.

Report byte equality, numerical tolerance and decision agreement independently. For instance, a one-ULP change across a tie can preserve the numerical envelope and change the label. Record the GT check separately after scoring.

| Check | Decision |
|---|---|
| Integrity | Reject a wrong shape, type, nonfinite output, changed active input, missing or duplicate record, stale identity or changed provider. Excluded `Where` entries alone may be `−∞`. |
| A1 bridge and probe parity | Zero tolerance. Require the SHA-256 of the complete 84-plane FP32 output to agree for each identical treatment. Never apply a numerical allowance to link a historical event. |
| Strict fixed-width prediction | Compare `mask` with `repeat` and `mean` separately. Any positive pre-mask spare margin in a hull control challenges strict local invariance. Any changed bit in any of the five active scores or four box planes at any location falsifies strict output equality for that implementation. Ignore spare output planes. Report both tests even if only one fails. |
| Numerical severity | Absolute tolerances only, `rtol=0`. Flag spare excess or effective maximum change above `1e−5` logit units, active score drift above `1e−6`, or any `cx,cy,w,h` drift above `1e−3` input pixels. These are reporting thresholds, not proved FP32 error bounds. Report actual maxima and counts below them too. |
| Decisions | No tolerance for a changed active winner (including ties resolved by first index), cutoff membership, ordered candidate or survivor identity, or matched GT location/status. A small drift crossing a decision fails this check even inside the numerical envelope. AP agreement cannot rescue a failure. |

Order discrepancies by manifest position, control (`repeat`, `mean`), location 0–33,599, then channel (`cx,cy,w,h` followed by prompt order). Compare every active score before compression. Seal the pre-GT comparison log and active hashes. At the first strict failure stop expansion, retain paired tensors, rerun the identical inputs twice and compare with an instrumented replay. Log nonrepeatability separately. Scan blocks 12, 15, 18, 21 in order, then row-major head and spatial slot. Compare incoming active logits, spare margin, effective maximum, sigmoid, gated feature, then dense output. A changed spare logit alone is expected. If needed inspect `gl/Add` and the visual input under a fresh parity check. If all maxima agree, investigate downstream execution. If parity fails, leave the cause unresolved. Preserve negative results and freeze any revised protocol separately.

**Validity and falsification.** Integrity failures, broken bridges, probe drift and unexplained nonrepeatability block inference. Preserve those attempts separately and resolve validity before extending. A reproducible counterexample with verified inputs, parity and a localized mechanism falsifies the corresponding scientific prediction. Keep it in the original denominator and finish the same matrix. The automatic continuation rule accepts a repeatable first strict spare win within `1e−5` with identical active logits and a realized maximum change at the first changed block. Inspect other patterns before continuing. Do not change the controls, margins or sample to recover a pass.

## A · Mechanism on A1

Use one T4 in the [v1.16 environment](V1_16_PROTOCOL.md#execution-record-and-replay), World ORT 1.20.2 FP32, `use_tf32=0`, `HEURISTIC`, B=1, 1280 square. Record device UUID, driver, placement, provider options, code, protocol, graph and input digests per run. Reuse the [archived identity](results/paired/identity.json), manifest, image tensors, `world.npy`, `val_nms.so` and score seals read-only. Verify each relevant shard seal against identity, ordered IDs and payload hashes. Write to a fresh output tree. Retain the v1.16 source set for `paired.assignment`.

1. **Selection.** Union the first 64 manifest entries with all images having a signed change for `A1-world-ort32-mask → zero_control`, score ≥ 0.15 and GT IoU 0.50 or 0.75. Cross-check [both IoUs](results/paired/traces.csv) against the two score ledgers. There are 51 losses and 45 gains at 0.50, 49 and 41 at 0.75, 142 distinct annotations and 133 images. Only image `561958` overlaps D64. Keep the 196 images in manifest order. Report D64 and selected cases separately. Do not estimate prevalence from the union.
2. **Bridge first.** Reuse zero-filled W=80 with just the original `person` row. Run the archived shared graph at both ends and the ordinary [independent graph](model/native/mask_export.py) at `0000` and `1111`. Each bit admits all 79 spare rows at blocks 12/15/18/21 from left to right. Require all four runs per image to reproduce their own archive endpoint. Check raw hashes, all active winners/scores/boxes, ordered rows before and after NMS, restored detections, both GT ledgers including locations and per-image FP. Verify event identities and direction, not just totals. On drift stop before attribution. Diagnose old graph vs archive, split inputs vs old graph, then instrumentation separately.
3. **Matched interventions.** Complete all 16 subsets in one ordinary session, reusing endpoint records. Repeat the 16 with [probe outputs](model/native/padding_study.py) and require full parity for each subset. Use D64 as the first tranche, include it once, time and project storage before extending. Stream summaries and retain dense winners once. Never infer raw effects from an unmatched probe.
4. **Local and inherited changes.** For each of 32 one-bit edges hold all other bits fixed. Check identical pre-mask logits at the toggled block. Measure `max(spare) − max(active)`, strict wins, ties, realized maximum change, sigmoid and feature deltas. With identical inputs, only strict wins can move a local gate and rounding can erase a win. Compare upstream-only toggles with the downstream switch fixed off to measure inherited feature and active-logit shifts. Check that downstream-only switches leave earlier probes unchanged. Compare a local edge across upstream contexts to measure effect modification. Never assign a GT change from a gate heat map alone.
5. **Object response.** At each IoU retain the 16 matched locations per `(image, category, annotation)` including misses. Set `Y(S)=1` for a hit. Report all inclusion-minimal sets changing `Y(∅)`, every signed edge, reversals back to baseline, and intermediate changes even when endpoints agree. A minimal set need not work in every superset. For each pair and each setting of the other bits report `Y(S+i+j) − Y(S+i) − Y(S+j) + Y(S)` (24 faces). A nonzero difference on a binary outcome can arise at a threshold. Check continuous score/coordinate contrasts at the same locations, then replay cutoff, stable rank, suppression parent, clipping, maxDets, IoU and GT competition. Separate changed matched location from hit loss. Use [decoder replay](V1_16_REVIEW.md#which-part-of-the-decoder-reproduces-a-change) for ambiguous edges.

Completion requires 196 paired images, 3,136 ordinary outputs and matching probes, 6,272 matched edges and 4,704 faces per set of image-level responses, with complete per-GT tables and discrepancy reports. The original events condition selection. No causal ranking across populations follows.

## B · Prospective vocabulary

Proceed after A passes. Keep the same device, manifest, runtime and preprocessing. Freeze `person, chair, book, bottle, cup` in that order. Gather COCO80 rows `0,56,73,39,41` from the original embedding file. Their contiguous FP32 SHA-256 is `4ba102eef38306f679f7abeca5aca8acb385230f3c815ef5fa99b998fb32833d`. Map winners through **`1,62,84,44,47`** before evaluation. Only the evaluation category list is sorted. Eligible GT counts in channel order are `10777,1771,1129,1013,895`, totaling **15,585**. Validate a channel permutation with inverse mapping. A first-five scorer would evaluate different categories.

| Control | Graph and spare rows | Question |
|---|---|---|
| `mask` | Original shared W=80 graph, zeros excluded | Fixed-width reference |
| `zero` | Same text bytes, all rows admitted | Effect of opening the mask |
| `repeat` | All admitted, copy row 0 | Degenerate hull prediction |
| `mean` | All admitted, FP32 arithmetic mean of the five active embeddings, no renormalization | Interior combination prediction |
| `empty` | All admitted, encoded `""` | A learned text embedding distinct from a zero vector |
| `exact` | Original dynamic `world.onnx` at W=5, no keep input | Separate width and graph reference |

Use an isolated CPU encoder with the checked ViT-B/32 weights. Preserve deployed whitespace validation. The local Torch 2.10.0+cpu check gave identical 77-token inputs (`49406,49407`, then 75 zeros) and identical normalized FP32 rows for `""` and `" "` (SHA-256 `44cdea87fa655cc893b49f4542e2c0e59211e539df4b3ab05304b7238ecc432c`). Save both token and vector arrays. Merge byte-identical embeddings. Recheck before use and budget a seventh setting if distinct.

Run D64 first including parity-checked probes on the five fixed-width cases, then extend ordinary outputs to all 5,000 images. Rotate cases by manifest index. Cache immutable input tensors, record preparation and upload bytes/time separately from synchronized detector and readback costs. Check `mask` against each case and compare each fill with `repeat` and `exact` on identical images. Only `mask → zero` changes admission alone. Compare the admitted cases for fill alone. Scope local conclusions to probed inputs. On the full manifest the prediction concerns dense active outputs. Keep order, K, distractor and backend sweeps separate.

After the pre-GT gate, replay inclusive FP32 cutoff 0.15, class-aware stable NMS at 0.45 and COCOeval in original coordinates with all areas, crowd/ignore handling and maxDets=100. Require one record per image per case including empty detections. Check D64 replay against the direct path. At GT IoU 0.50 and separately 0.75 report both-hit, lost, gained, neither, FP and ΔFP by class and pooled, affected images, losses per eligible GT and per reference TP. Keep zero denominators undefined. Report AP/AP50/AP75 at 0.15 and 0.001 separately with the v1.16 first-256 floor check at 0.0001. Resample paired images together for descriptive 95% intervals on losses and gains (10,000 PCG64 draws, seed 11801). Zero observed changes cannot establish universal equivalence. Record failed controls alongside successful ones.

## Costs and CPU reproduction

The [roadmap estimates](ROADMAP.md#planning-costs) assume staged inputs. At 960 seconds per 15,000 archived A1 calls, the ordinary cube alone takes 201 seconds. Budget **6,664 calls** for 3,136 ordinary, 392 archived-graph checks and 3,136 probes, about 7.1 minutes before extra transfer and instrumentation. The logits alone move about 108 GiB across all probes. Stream and discard them per image. Allow **15–35 minutes on the T4 host, 6–30 minutes separate CPU analysis and 3–6 GiB scratch**. This widens the roadmap's 9–24 minute host range to check every subset.

At 978 seconds per 15,000 archived A5 calls, 30,000 ordinary calls plus 320 D64 probes cost about 33 minutes at the uninstrumented rate. Allow **42–78 minutes on the T4 host, 18–60 minutes separate CPU analysis and 25–35 GiB scratch** with compact winners. A distinct second blank adds 5,000 ordinary calls plus 64 probes, about 5.5 minutes and 3.3 GiB. Both estimates reuse D64 and exclude queueing, setup, retries and failure investigations. Reforecast from D64 before scaling. No TensorRT builds.

Run from the checkout with the [CPU dependencies](.github/workflows/check.yml). For the optional real-input check set `RUN`, `INPUTS` and `MODELS` to absolute paths for the reference run, frozen input directory and World files. The blank check also needs the pinned `clip` package, CPU Torch and a fresh output path.

```bash
export CUDA_VISIBLE_DEVICES='' PROMPTS=80 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/model:$PWD/model/native"
python -m unittest model.native.test_attention test_padding
CHECK="$PWD/tools/padding_check.py"
(cd "$INPUTS" && python "$CHECK" "$RUN" "$MODELS")
python tools/padding_blanks.py "$MODELS/ViT-B-32.pt" "$OUT/blanks.npz"
```

The real CPU check compares the two graphs locally on image `41488` with ORT 1.20.2 and four intra-op threads. Both shared endpoints matched, and all 16 probe hashes agreed with ordinary CPU execution. On `0000 → 1000`, block 18 stayed masked. Its potential spare wins changed from 9,321 to 9,336. Among 16,050 slots where spare rows failed to beat the active row on both passes, 16,049 sigmoid values changed by a nonzero amount. This is evidence of upstream propagation on one CPU input. It establishes neither GPU endpoint parity nor a particular object loss.

## Collection and sealed replay

Use the frozen checkout, `PROMPTS=80`, the v1.16 Python path and one visible T4. From the original input directory pass absolute paths, the frozen revision and the actual device UUID and driver. `RUN` must be fresh. The collector verifies A before entering B and seals B before the offline scorer reads predictions. Either phase can be rescored with `padding_analysis.py`. Empty bootstrap event groups have undefined interval endpoints. The CSV tables encode unchanged edges and zero second differences implicitly through the complete matched-location vectors. For nonzero faces the continuous contrast uses the first matched location in base, first, second, both order.

```bash
python "$CODE/tools/padding_run.py" "$RUN" "$ARCHIVE" "$REV" "$DEVICE" "$BLANKS"
python "$CODE/tools/padding_analysis.py" "$RUN" "$ARCHIVE" B
```
