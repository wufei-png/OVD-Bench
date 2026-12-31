# Competition replay predicted survival for all 266 old hits and missed three losses

**December 29, 2026 · World-s on 512 independent VOC2007 test images.** With person added to dog, bicycle, horse, car, cat and bus, the sealed competition-only forecast missed every old hit lost at IoU .50. Two scores fell below .15 and one box moved across the IoU cutoff. Full expansion also gained four old hits. Looking only at the old TP total would show an increase of one.

[Protocol at 3a26fdb](EXPANSION_PROTOCOL.md) · [Prior work and CPU development](EXPANSION_CPU.md) · [Sample](results/expansion/sample.csv) · [Run evidence](results/expansion/person01/evidence.json) · [Full statistics](results/expansion/person01/metrics.csv)

## Sealed prediction test

F admits person at four fusion maxima. C lets it compete before first argmax. The same 80 text rows, including person, enter both F states. The reference is the set of eligible old GT matched in 00. For each such object, predict loss if 01 misses it. The positive outcome is a miss in 11. Match independently after full decoding, including stable class-aware .45 NMS, restoration, single-use difficult ignores and maxDets 100 per class. Repeat at .75 with its own reference.

| IoU | Reference hits / images with hits | Predicted / actual losses | Forecast TP / FP / FN / TN | Precision | Recall | Disagreement, 95% CI |
|---|---:|---:|---:|---|---|---|
| .50 primary | 266 / 190 | 0 / 3 | 0 / 0 / 3 / 263 | undefined | 0/3 | 1.128% [0, 2.536] |
| .75 secondary | 170 / 116 | 0 / 2 | 0 / 0 / 2 / 168 | undefined | 0/2 | 1.176% [0, 2.941] |

**Exact agreement is refuted. The net direction is inconclusive.** The primary result has three discordant images against the required 20, and its interval includes zero. The forecast makes exactly the same calls as always predicting survival. The .50 false-positive rate is 0/263 and false-negative rate 3/3. Forecast FP count is 0 [0,0], FN count 3 [0,7]. At .75 these counts are 0 [0,0] and 2 [0,5]. The car loss occurs at both IoUs.

Intervals are marginal percentile intervals from 10,000 paired image draws, PCG64 seed 20261229. Ratios with zero denominator are undefined. Precision has zero valid draws at both IoUs. Recall has 9,484 and 8,685 valid draws respectively. The conditional recall intervals [0,0] follow mechanically from the absence of positive forecasts in this sample. All 10,000 draws support disagreement and the conditional loss contrasts. Event support limits inference despite the 512 images. [Per-GT predictions and locations](results/expansion/person01/gt.jsonl) · [Per-image counts](results/expansion/person01/images.json)

## How far did competition reach?

This supplementary offline analysis uses the same two sets of saved planes. At fixed F, count old winners scoring at least FP32 .15. A strict person advantage transfers that location to person. A tie favors the earlier old class. Compare the old-only survivor set with the old survivors after seven-way competition. At F=1 the starting locations come from 10. The sealed forecast always uses F=0.

| Contrast | Taken / accepted old candidates | Images with any taken | Taken / old NMS survivors | Newly released / newly suppressed | Taken / matched locations .50 | Lost / gained / switched GT .50 |
|---|---:|---:|---:|---:|---:|---:|
| CPU 00→01 | 3/546 | 3/64 | 2/78 | 0 / 0 | 0/33 | 0 / 0 / 0 |
| T4 00→01 | 42/4,899 | 13/512 | 6/611 | 0 / 0 | 0/266 | 0 / 0 / 0 |
| T4 10→11 | 33/4,890 | 14/512 | 4/614 | 0 / 0 | 0/267 | 0 / 0 / 0 |

* **Opportunity was sparse.** At F=0 person took 0.857% of accepted old candidates. Among the 190 images with .50 reference hits, it took just 4 of 3,820 candidates on two images. Only one of 445 original survivors on those images was taken. It was a false detection. None of the four distinct images with a forecast error at either IoU had even one accepted old candidate taken at either F.
* **Suppression filtered the exposure.** Of 42 transferred candidates, 36 were already suppressed. The six surviving locations were dog predictions, five FP and one difficult ignore at .50. The ignore on 000533 is an FP at .75. At F=1, 29 of 33 were already suppressed and four were FP. There were zero score ties at eligible locations. On either contrast, zero remaining old candidates changed first suppressor, including transitions into or out of suppression. The final old survivor counts were 605 and 610.
* **The assignment stayed fixed when switching C.** At .75 the direct matched-location counts were 0/170 and 0/171. Neither IoU showed losses, gains or switches from changing C alone. The [synthetic chain](test_expansion.py) demonstrates how removing a suppressor can cause a loss at an untouched location. These two observed contrasts provide no such event.

[CPU recount](results/expansion/cpu_competition.csv) · [Formal per-image counts and locations](results/expansion/person01/competition.csv) · [Offline code](tools/expansion_competition.py)

## Fusion and the identities of the losses

| .50 cell | Old TP / FP | Lost / gained / switched vs 00 | Images with ordered old record changes | Person TP / FP | Combined FP/image |
|---|---:|---:|---:|---:|---:|
| 00 old reference | 266 / 312 | 0 / 0 / 0 | 0 | 0 / 0 | .6094 |
| 01 competition only | 266 / 307 | 0 / 0 / 0 | 6 | 381 / 209 | 1.0078 |
| 10 fusion only | 267 / 313 | 3 / 4 / 24 | 283 | 0 / 0 | .6113 |
| 11 full | 267 / 309 | 3 / 4 / 24 | 283 | 384 / 221 | 1.0352 |

The old hit set at .50 has 263 × 000 and 3 × 011 in (D01,D10,D11) loss-bit order. All other patterns have zero counts. Net additional losses on the fixed set, FN−FP, are +3 [0,7]. The all-GT old TP deficit, losses minus gains, is −1 [−6,4]. At .75 there are 168 × 000 and 2 × 011, with two losses, three gains and 15 switches in 11.

| Risk difference in percentage points | .50 | .75 |
|---|---:|---:|
| Fusion given competition, L11−L01 | +1.128 [0, 2.536] | +1.176 [0, 2.941] |
| Fusion with old outputs only, L10−L00 | +1.128 [0, 2.536] | +1.176 [0, 2.941] |
| Additive interaction, difference of the two | 0 [0,0] | 0 [0,0] |

In this sample the two conditional fusion effects agree for every reference GT. The interaction interval collapses because every image contributes zero to its numerator. This observation covers one operating point and one vocabulary change.

### Counterexamples

The [error ledger](results/expansion/person01/errors.jsonl) records all five image/IoU events, including the rank, suppressor, restored box, assignment, scores-only, boxes-only and single-score swaps. The same four objects were lost in 10 and 11 at the indicated IoUs. Each retained its old winning label at the queried location.

| Image · GT | IoU | Location | What changed from 01 to 11 |
|---|---|---:|---|
| 007013 · bicycle 603 | .50 | 32866 | .163387 → .149161, crossing the score floor. Person was absent from the annotations. |
| 002331 · car 230 | .50 and .75 | 27534 | .150277 → .147519. The restored box would still have IoU .8954. |
| 002398 · horse 241 | .50 | 32699 | Rank zero in both. Score .733257 → .707328. Restored IoU .502117 → .498603. Only the box hybrid reproduced the loss. |
| 007661 · cat 671 | .75 | 32857 | Location 32856 overtook and suppressed 32857. Its restored IoU .747818 missed .75. At .50 the same change was a switch. |

For the bicycle and car, transferring only the queried class score into 01 caused the loss and the reverse swap rescued it in 11. For the horse, the score-only hybrid kept the hit. For the cat, the all-score hybrid reproduced the loss but changing only the original winner's score failed to do so. The neighboring cat score rose from .233258 to .447991 while the reference score changed from .394476 to .393650. This is a fusion-induced ranking and NMS change. The fixed-F competition checks on 007661 had zero takeovers. The swaps isolate relevant decoder inputs, with upstream attention-site attribution unresolved.

## Utility of reporting person

At .50, 11 detected 384 of 426 eligible people (90.14% [85.84,93.78]) with 221 person FP and precision 63.47%. Relative to 00 it added .4258 combined FP/image [.3535,.5039]. The fixed-context 01 detected 381 (89.44% [85.11,93.20]) with 209 person FP and precision 64.58%.

* **Marginal effect of admitting person to fusion.** Relative to 01, 11 gained four person hits, lost one and switched 133. Net +3 TP [−1,9], recall +.704 pp [−.295,1.987], precision −1.105 pp [−2.093,−.183]. Person FP increased by 12 [4,21] or .0234/image [.0078,.0410]. Combined FP increased by 14 or .0273/image [.0078,.0488].
* At .75, 01 had 274 person TP and 334 FP. The full arm had 272 TP and 351 FP, with three gains, five losses and 98 switches. The paired changes were −2 TP [−7,4] and +17 FP [7,28]. These secondary comparisons have marginal intervals and no frozen policy margins.

| Person annotation stratum | Images | .50 reference old hits | Forecast FN | Person FP 01 → 11 |
|---|---:|---:|---:|---:|
| Absent | 302 | 156 | 1 | 74 → 78 |
| Difficult only | 11 | 9 | 0 | 8 → 8 |
| Eligible | 199 | 101 | 2 | 127 → 135 |

On the 74 images with both sides eligible, both arms returned 127/149 person hits. The two old losses there accompanied one gain. Difficult-only images allow single-use ignores. Only the absent stratum measures the person-negative FP rate, .2450 → .2583 per image. [All joint strata and intervals](results/expansion/person01/metrics.csv)

## Endpoint, path and final risk

The first strict person win at the endpoint was block 12 on all 512 images. All 512 complete first-block sets agreed. Constant 12 also achieved 100%, improvement 0 [0,0], balanced accuracy undefined. There were no abstentions or first-block ties. Across the four layers there were 29 excluded-state and 26 admitted-state equalities. The block comparison adds no predictive information under the frozen criterion.

The reference-ray calculation gave unique minimizing sites on 512 images, at blocks 12/15/18/21 on 1/5/377/129 images. Those are analytic onset estimates on fixed inputs. This two-state experiment observes the endpoint only. Even exact endpoint sites coexisted with the missed GT losses. [Endpoint ledger](results/expansion/person01/endpoints.csv) · [Block metrics](results/expansion/person01/blocks.json)

## Contribution, limits and next study

The [prior-work review](EXPANSION_CPU.md#independent-assessment-of-the-contribution) identifies existing conditioning and competition interventions. The added evidence here is a prospective per-object test through moving boxes, ranking, suppression and reassignment, together with a measured count of how many old hits were exposed to competition. Here the forecast had no positive calls. Fusion alone reproduced all observed losses. The sparse exposure prevents estimating how often a positive competition forecast would survive admission.

The 512 images support a counterexample to exact agreement. Three primary events and one added name leave substantial uncertainty about direction and transfer. Further work should first preregister a class pair and population with demonstrable competition opportunity on separate development data. Estimate both predicted-loss and actual-loss image support before sizing an independent test. Retain an unselected prevalence sample if enriching for overlapping labels. Compare a frozen near-threshold and localization diagnostic against competition and always-survive, keeping detector FP costs and policy margins explicit. This run ended at 512 images.

## Collection and independent receipt

Run `person01` used one dedicated Tesla T4, B=1, 1280², W=80, ORT 1.20.2 CUDA FP32, HEURISTIC and TF32 off. The frozen graph and decoder digests matched. All 512 Mask controls matched the F=0 boxes and six old planes. All 1,024 ordinary/probe pairs matched the 84-plane output. Both session profiles placed 249 nodes on CUDA. The Pod completed once with zero restarts.

The entire F=0 forecast SHA-256 was `0523f39d9946c695547b8357a3b69882830fddc02454033b5338f23dbd9d6b34`. A separate host copied the ledger, verified its digest, ordered IDs, eligible GT keys, prediction bits at both IoUs and absence of observations, persisted its UTC receipt and atomically returned the digest. The collector clock recorded seal creation at 10:37:02.589 UTC, receipt rename at 10:37:10.573 and observation file creation at 10:37:10.653. The independent host recorded 10:37:28.640 on its own clock. A post-run clock comparison put that host about 20 seconds ahead. The collector required the receipt and a matching rehash before admission. The pre-admission copy matched the final forecast byte for byte.

The first eight images projected 585.43 s. Collection took 506.40 s, Pod wall 508 s (0.1411 T4 hours). The 2,560 calls comprised five groups of 512. Synchronous control / ordinary F=0 / probe F=0 / ordinary F=1 / probe F=1 totals were 21.96 / 24.84 / 34.12 / 22.44 / 33.68 s. The remaining 369.36 s include initialization, decoding, hashing, preprocessing, persistence, telemetry and the receipt wait. Sampled peak device use was 2,197 MiB, peak RSS 1,030,572 KiB. Dense files used 1,514,012,672 bytes and the two ledgers 4,524,760 bytes. All periodic projections stayed inside the budget.

The frozen report replayed both ledgers twice with byte-identical outputs. An additional direct seven-category COCOeval check rebuilt the kept rows and verified old/person assignments and FP for all 2,048 cells at both IoUs. The public verifier independently reproduced the primary paired estimates. See [evidence](results/expansion/person01/evidence.json).

## Public verification and private replay

The [protocol](EXPANSION_PROTOCOL.md) and collection code are pinned to `3a26fdb19f2a65f660c61b64fb9e3d6893106e6b`. Use this report checkout for the additional offline analysis. The [public verifier](tools/expansion_verify.py) rebuilds the metrics and block summaries from per-image ledgers, then independently counts errors from per-GT locations and resamples by direct image indexing. It checks both IoUs against both fixed-fusion competition contrasts. Use the [study environment](REPRODUCE.md#padding-and-batch-study-environment) and run from the project root.

```bash
export PYTHONPATH=.:tools:model:model/native OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/expansion_verify.py
```

With private inputs and the sealed run, use new destinations for replay. The CPU fixture uses its own previous images and ledger. Keep the JPEGs, XML, embeddings, graphs, dense planes, cluster configuration and raw logs private.

```bash
g++ -shared -fPIC -O3 -ffp-contract=off -std=c++17 model/native/val_nms.cpp -o val_nms.so
python tools/expansion_report.py "$INPUTS" "$RUN" "$REPLAY"
python tools/expansion_competition.py "$INPUTS" "$RUN" "$REPLAY/competition.csv"
diff -qr --exclude=evidence.json "$REPLAY" results/expansion/person01
python tools/expansion_competition.py "$DEV" "$CPU_RUN" "$CPU_CSV"
cmp "$CPU_CSV" results/expansion/cpu_competition.csv
```

Each [competition row](results/expansion/person01/competition.csv) holds one image and F. Events encode location, old class ID and either `suppressed` or the original disposition at .50 and .75, separated by colons. `parent_changes` counts retained old candidates whose first suppressor changed, including transitions to and from a survivor. `remaining_kept` counts old NMS survivors after competition. Removed match locations can be rescued by other locations. `lost` uses fresh GT assignment. The public tables support count and uncertainty checks. Full tensor parity and upstream checks rely on the collection-time evidence.

## Subsequent offline analysis

[Fixed-fusion NMS prefix proof and exhaustive single-candidate deletion replay](EXPANSION_PREFIX.md) · [Independent development design and cost](EXPANSION_NEXT.md).
