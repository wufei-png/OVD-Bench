# When do the same objects change again?

**The fixed-graph result survives review. Its object identities transfer only partly.** Of 96 person matches that changed at the primary operating point, 60 changed in the same direction under both other executions at fixed width. Replaying the changed scores with the original boxes reproduced 93 of 96 changes. At a stricter GT overlap requirement the corresponding numbers fell to 42 and 65 out of 90.

This review uses only archived `full-01` outputs. The [protocol](V1_16_PROTOCOL.md) and [original report](PAIRED.md) were committed at `8dd185a` and `b2ceeb8`. **All intersections, full-set hybrids, conditional intervals and mechanism hypotheses here are post hoc.** The published [D64 hybrids](results/paired/hybrids.csv) remain the protocol result. No new detector runs, engine builds or timing measurements enter this review.

## Audit of the frozen study

| Check | Evidence and limit |
|---|---|
| Intervention | The pinned World graphs have identical learned initializers. Undoing the four `Where` connections before reductions 12, 15, 18 and 21 restores the original node list. The mask graph fixes W=80. Only `keep` changes between `mask` and `zero_control`. This identifies their joint effect on these executions. D16 contains no primary transition, so its gate statistics cannot trace a lost person to a particular block. |
| Assignment | Rechecked the order, all 5,000 JPEG digests, manifest, category map, GT eligibility, both embedding files, nine ONNX files, 23 source hashes, 450 shard manifests and 50 score seals. Rechecked payload hashes for the 50 A1 endpoint files and 150 TensorRT batch files. The other dense payloads rely on the [original audit](results/paired/audit.csv). |
| Scoring | Independently joined the GT ledgers for all 454 cells, including FP totals and the signed annotation IDs of all 6,666 traces. Reran unsharded COCOeval on both A1 endpoints. Matched locations, per-image FP at both IoUs and AP agreed. The [replay](tools/paired_cross.py) shares restoration code and pycocotools with v1.16. This cannot exclude a common preprocessing or annotation error. |
| Inference | The primary comparison loses 51 of 10,777 eligible people and gains 45. Reindexing whole images for 10,000 paired draws reproduced **4.73 losses per 1,000** (95% interval 3.43–6.14). Expanding repeated images in numeric ID order and sorting detections again for 2,000 AP draws reproduced −0.021 points (−0.228 to +0.046). The benchmark counts are exact. Population intervals assume exchangeable images conditional on fixed artifacts. |
| T4 | Reconciled all 52,500 calls to their block logs, the six throughput ratios and both block widths, 18 memory records and 816 / 757 in-window telemetry samples. B=4 vs B=1 remains +15.19% / +15.88% throughput for World / YOLOE. B=4 adds 28.22 / 24.90 ms to call P95 and 192 MiB to each sampled peak. No queue, admission, deadline or independent build was measured. |

The extra batch check compared `ids`, `raw`, `dense`, `labels`, `rows`, `kept`, `offsets` and `ends` in the verified B=1/2/4 archives for every 200-image shard of each TensorRT plan. All agreed, including the saved per-image SHA-256 digests of **all 84 output planes**. Only D64 retains those full planes for direct comparison. A second device, build or vocabulary could behave differently.

**Provenance caveat.** Git timestamps the freeze at 12:59:32 UTC on December 25, 2026. The collection log starts at 12:59:24 UTC on a different clock. A later check found the logging clock about 17 seconds behind. The [identity](results/paired/identity.json) names the full commit and source hashes, and the seals bind to that identity. The clocks alone cannot certify ordering. This is a locally frozen analysis with prior use of val2017 and a pilot on its first 64 images. There was no independently timestamped preregistration or untouched test set.

The one-per-thousand landmark is a reporting choice. Losses test preservation even if gains compensate. The signed AP and recall intervals include zero. Neither benefit nor damage to average accuracy is established. The 6,666 rows repeat objects over correlated contrasts and thresholds. They cannot serve as independent observations.

## Do the same objects change across executions?

Use the same `(image, category, annotation)` and direction throughout. At W=80 compare **repeat → zero** within each dynamic-vocabulary execution. This reverses the stored `zero → repeat` direction. At K=1 and K=5 the World ORT FP32 endpoints agree with `mask` and `zero_control` on every GT status. The [graph checks](results/paired/agreement.csv) also show identical active winners, scores and boxes for matching fills. The mixed and TensorRT comparisons change the fill while holding their own graph and width fixed. They have no independent mask switch in this run.

| World at score 0.15 | ORT FP32 L/G | ORT mixed L/G | TensorRT L/G | Shared / union losses | Shared / union gains |
|---|---:|---:|---:|---:|---:|
| K=1, GT 0.50 | 51/45 | 56/49 | 51/43 | 34/75 | 26/73 |
| K=1, GT 0.75 | 49/41 | 49/44 | 52/40 | 24/83 | 18/73 |
| K=5, GT 0.50 | 24/22 | 17/14 | unmeasured | 5/36 | 5/31 |
| K=5, GT 0.75 | 19/25 | 27/20 | unmeasured | 7/39 | 6/39 |

At K=1 and IoU 0.50, **60/96** measures recurrence conditional on the FP32 changes (62.5%, 52.0–72.9%). **60/148** measures the fraction of all affected annotations shared by all three (40.5%). Exactly one execution changed 61 people and two changed 27. There were no direction reversals. Of the 36 FP32 changes that failed to recur everywhere, 23 had execution disagreement only at the repeat endpoint, nine only at zero and four at both. The reference set itself moves.

Three annotations reversed direction across executions at IoU 0.75. On image `134856`, person `253153`, location `18282`, repeat → zero moved GT IoU from 0.73987 to 0.75243 in FP32 and 0.75996 to 0.74659 in mixed ORT. TensorRT matched both. The two signed unions at this IoU contain 153 distinct people.

Three checks constrain the interpretation.

- **Width.** Exact K → zero gives 34/75 losses and 26/72 gains shared at K=1, IoU 0.50. One mixed ORT gain in the fixed-width comparison vanishes because exact K already matched it. Pooling these two contrasts obscures a baseline change.
- **Execution alone.** Keeping repeat fixed and switching from FP32 to mixed ORT or TensorRT lost 11 or 10 people, with two shared. The corresponding gains were 30 or 24, with 15 shared. At K=80, B=1, even the World execution changes alone shared 31/81 losses and 23/104 gains. YOLOE had identical zero and repeat winners for every measured K=1/5 pair, yet also changed GT across executions. Shared changes can arise from common decision boundaries. Backend contrasts confound conversion, precision, kernels and build choices.
- **Vocabulary.** Among people, the K=1 and K=5 FP32 mask interventions shared just one change at 0.50, a loss on `95862` / `2164733`, out of 96 and 38 changes. The active words, label competition and spare count changed together. The K=1 list therefore covers only one of the 38 K=5 changes. The comparison gives no estimate of the isolated effect of K.

The [event table](results/review/backend_events.csv) retains every GT whose status differs anywhere in its model, K and IoU group. Blank fields denote unmeasured combinations. `exact` at 80 denotes the batch graph at B=1. [Overlap](results/review/overlap.csv) lists pairwise and all-execution intersections. `from_ort32_*` compares the two changes from a common FP32 reference. A reversal appears in both direction rows. Empty unions have undefined Jaccard similarity.

## Which part of the decoder reproduces a change?

On **all 5,000 images**, replay the K=1 mask and admitted-zero archives, including all 33,600 locations per image on each side. For each location choose four inputs independently. Each bit in [the decoder table](results/review/decoder.csv) selects mask (0) or admitted zero (1), from left to right.

1. Membership in the candidate set at FP32 score ≥ 0.15.
2. Scores used for stable descending order, both in suppression and evaluation.
3. Padded coordinates used to decide suppression at IoU 0.45.
4. Coordinates returned at surviving locations, then restored, clipped and matched by COCOeval.

`0000` and `1111` are the real endpoints. `1100` swaps scores and `0011` swaps boxes. The other twelve combinations isolate downstream decisions. A candidate admitted by one score can rank using a score below 0.15 from the other side. **Do not threshold it again.** The two NMS implementations agreed on every replay. These hybrids can be impossible network outputs. Their match statuses diagnose sensitivity without assigning a unique causal share of AP to each operation.

| GT IoU | Actual changes | Scores alone suffice, boxes alone do not | Boxes alone suffice, scores alone do not | Either suffices | Both required | Unchanged endpoints with a hybrid change |
|---|---:|---:|---:|---:|---:|---:|
| 0.50 | 96 | 91 | 3 | 2 | 0 | 2 |
| 0.75 | 90 | 64 | 21 | 1 | 4 | 3 |

Thus 93/96 and 65/90 are conditional on an actual change. At 0.50, swapping scores alone also lost one otherwise retained match and gained one otherwise missed match. It produced **50 losses and 45 gains**, close to the real totals with different identities.

For each changed GT, mark whether each of the 16 outcomes differs from `0000`. The following six rules describe the entire observed truth table for each object. Each row counts objects whose rule holds in **every** combination. A switch means using the corresponding input from the zero condition.

| Switches that reproduce the change | GT 0.50 L/G | GT 0.75 L/G |
|---|---:|---:|
| Membership | 38/34 | 23/15 |
| Order | 11/8 | 15/11 |
| NMS coordinates | 1/0 | 0/1 |
| Returned coordinates | 1/1 | 9/11 |
| Order OR returned coordinates | 0/2 | 1/0 |
| Order AND returned coordinates | 0/0 | 1/3 |

**First failure and sufficient change answer different questions.** Of the 23 primary events first failing at NMS, 19 followed order alone, one NMS geometry, one returned geometry and two either order or returned geometry. The 72 cutoff events followed membership alone. Of these 72, 50 recurred on both other executions. Only 9/23 NMS events did. The latter count is fragile.

- `213035` / `426246` lost its match when only the NMS boxes changed. Location `32887` still scored 0.18009 with GT IoU 0.72447. The suppressor overlap on the zero side exceeded 0.45 by just 0.00074.
- `163257` / `1747759` gained a match. The traced location was suppressed in the reference, yet changing only returned coordinates reproduced the gain. A different surviving detection can satisfy the same GT.
- `381639` / `467233` at IoU 0.75 required both order and returned geometry. The formerly suppressed location's GT IoU rose from 0.72338 to 0.75560. Either swap by itself missed the person.

**Lowering the cutoff changes the population of errors.** At 0.001 and GT IoU 0.50 the real endpoints lost 39 and gained 43. Only five losses and five gains persisted from 0.15. Another 72 changes appeared. FP rose from 2,660/2,704 to 72,896/74,981 across the two endpoints as the score floor fell. At GT 0.75, 49/90 persisted. Every match already present at 0.15 kept its location within its own execution at 0.001. Additional lower-ranked detections can rescue a miss. They also introduce disagreements on other objects. The lower floor remains truncated.

[Event rows](results/review/decoder_events.csv) include every annotation varying in any hybrid or between low-floor endpoints. [Responses](results/review/responses.csv) join first failures to the switch rules. [Conditional intervals](results/review/conditional.csv) use 10,000 paired image draws with PCG64 seed 11604. Each draw recomputes the fraction of that draw's FP32 changes reproduced by the indicated check. Endpoints near 0 or 1 have sparse successes or failures. The intervals are exploratory, conditional on this benchmark design and unadjusted for multiple questions.

## Research assessment

The best current paper is a focused empirical study of **when an inactive prompt changes an annotated detection and which changes survive deployment choices**. A reproducibility or evaluation workshop submission is plausible now. A broad detector-method claim would be premature. The strongest evidence is the same-graph intervention coupled to identity-level counterexamples and full decoder replay. The T4 results supply a deployment case and a negative control.

| Prior evidence checked through December 26, 2026 | Consequence for the claim |
|---|---|
| [YOLO-World](https://arxiv.org/abs/2401.17270) and the authors' [V2.1 training note](https://github.com/AILab-CVC/YOLO-World/blob/master/docs/update_20250123.md) already describe text fusion and a role for space padding. The [earlier project ablation](ATTENTION.md) tested the maximum. | Neither padding sensitivity nor masking alone is a new algorithm. An encoded background prompt can help a trained system. Excluding a literal zero here tests a different operation. |
| [Positive-Congruent Training](https://arxiv.org/abs/2011.09161) counts individual regressions. [TIDE](https://arxiv.org/abs/2008.08115) separates detection errors. [Shift Equivariance in Object Detection](https://arxiv.org/abs/2008.05787) studies sensitivity to small translations. | A small AP change hiding different predictions is established motivation. Preserve the direction of each annotation transition and distinguish a trace from a counterfactual decoder test. |
| [LexiDet-OVD](https://arxiv.org/abs/2611.29851), accepted at WACV 2027 according to its authors, reports instance consistency and threshold crossings under lexical changes. [Calibrate Once, Grow the Vocabulary](https://arxiv.org/abs/2611.20715) studies scores when active labels are added in segmentation. | Keep active embeddings byte-identical. No evidence here establishes robustness to synonyms or a calibration guarantee for detection. |
| The December 24 preprint [Cross-Class Interference in Streaming Open-Vocabulary Aerial Detection](https://arxiv.org/html/2612.40868v1) traces losses on unchanged classes after template updates through score drift and top-k limits. It compares rescued GT identities and reverse losses. | Even signed overlaps have precedent. Here a spare row cannot win a label. At K=1 there is no competing class or pre-NMS top-k. A failure can start upstream of class selection. The distinction needs a prospective test. |
| [PointNet, §4.3 and Fig. 7](https://arxiv.org/pdf/1612.00593) describes additions that preserve max-pooled features. | The geometric fact below follows from elementary convexity. A detector-specific prediction, a measured boundary of validity and an independent replication would carry the scientific contribution. |

For one head let the projected active vectors be `a_j`, and a projected fill be `p`. The maximum stays unchanged for **every** visual vector `v` exactly when `p` lies in the convex hull of the `a_j`. Inside the hull, `v·p` is a weighted average of active logits. Outside, take the nearest hull point `q` and `v = p − q`. Every active vector satisfies `v·a_j ≤ v·q < v·p`. The separating vector need not occur in the detector.

The archived attention path applies `Cast → Expand → MatMul → Add → Reshape → Einsum`. Its affine projection preserves convex combinations. Repeating an active row or using an **unnormalized arithmetic mean** of active embeddings therefore preserves all four maxima by induction in exact arithmetic, provided the active rows and other inputs stay fixed and spare rows have no other active path. Renormalizing the mean removes that guarantee. A literal zero can win when every active contribution before the shared bias is negative. Rounding, width changes, different reductions and additional text interactions require separate tests.

**Evidence still needed.** Predict and test the first divergence on a new prompt set. Separate direct and propagated block effects, check one other implementation or checkpoint, and report failures and cost against simple repeat and exact width. A held-out vocabulary on reused images still leaves external validity open. Defer a learned risk predictor while a cheap unconditional control reproduces the reference. The [next two studies](ROADMAP.md#next-two-studies) test different parts of this argument.

## Reproduction

With the [CPU check dependencies](.github/workflows/check.yml), rejoin the public events, recompute overlaps and conditional estimates, and check them against the original signed traces.

```bash
export PYTHONPATH="$PWD/model:$PWD/model/native"
python tools/paired_overlap.py results/review
python tools/paired_response.py results/review
python -m unittest test_paired_results test_paired_review
git diff --exit-code -- results/review
```

To reconstruct the event tables from the matching private archive, use the [study environment](REPRODUCE.md#padding-and-batch-study-environment), frozen `val_nms.so`, manifest and annotation file. Set `RUN`, `INPUTS` and a fresh `OUT` to absolute paths. The cross needs only the sealed mask and zero files from A1, the identity and scores. The overlap pass uses only the identity and scores. Keep all output outside the archive.

```bash
TOOLS="$PWD/tools"
export PYTHONPATH="$PWD:$PWD/model:$PWD/model/native:$TOOLS"
export PROMPTS=80 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd "$INPUTS"
python "$TOOLS/paired_cross.py" "$RUN" "$OUT"
python "$TOOLS/paired_overlap.py" "$OUT" --run "$RUN"
python "$TOOLS/paired_response.py" "$OUT"
```

The public checks do not recover raw detector outputs. The archive commands target this identity and fail on source or input drift. A different artifact needs its own run and new endpoint checks.
