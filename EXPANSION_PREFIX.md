# Fixed-fusion competition and the invariant NMS prefix

December 30, 2026. Post hoc analysis of person01 at `b7eae03`. No new model executions. [Original results](EXPANSION_RESULTS.md) and [next study proposal](EXPANSION_NEXT.md).

## Proof

Fix an image, fusion output, old category, threshold, boxes and scores. Order its accepted old candidates by descending FP32 score with the original location tie order. Call this list R and its greedy class-aware NMS survivor sequence S. Admitting the seventh class in first argmax deletes exactly the old candidates D whose person score strictly exceeds their best old score. Equal scores favor the old class. The remaining same-class candidates have identical records and relative order.

Let s be the first element of S belonging to D. If none exists, take s to be beyond the end of R. Scan R in its original order up to s (exclusive). Inductively the retained lists so far agree. A deleted row earlier than s was suppressed in the original scan, so skipping it leaves the retained state unchanged. Every surviving row is tested against the identical earlier kept rows with identical geometry and suppression rule, giving the same decision and first suppressor. This proves equality of the per-class kept prefix before s. At s the original scan retains a row that is absent from the deletion scan. The two suffixes may differ. If s does not exist, the induction covers the entire scan and all surviving old records and their first suppressors agree.

Raw candidate rank numbers may change as soon as any candidate is deleted, including an originally suppressed one. The theorem concerns the relative order of surviving rows and the old-class kept sequence. New-class rows may be interleaved in the global score order. Projecting onto old classes with unchanged records also preserves the global old kept prefix before the earliest stolen old survivor across classes.

Restoration and positive-area filtering act on individual rows. The common per-class kept prefix therefore has a common restored prefix. The evaluator scans that prefix in stable score order, with identical GT, eligible-first matching, single-use difficult ignores, and per-category maxDets. By induction its assigned GT set (including difficult ignores), matched locations, FP decisions and per-category count agree at each prefix step. Later rows cannot undo a prefix assignment. Thus each eligible GT matched by a prefix row retains that exact location. If no kept row is deleted, all per-class assignments and FP counts agree. A suffix GT can still change assignment even when its original row remains, because earlier suffix rows may consume its GT or another GT. An earlier original survivor that is removed only after the evaluation cap or clipped may leave evaluation unchanged. The prefix is a sufficient guarantee.

The assumptions are fixed scores, labels, boxes, original relative tie order, image-local and class-local greedy NMS, row-local restoration and class-local sequential matching. A global candidate cap can evict old candidates when new labels enter, class-agnostic NMS can allow a new class to suppress an old row, soft-NMS changes ranking, and fusion changes scores and geometry. Each requires a separate analysis. A single deletion of an original survivor may release a candidate that suppresses another originally retained candidate, and reassignment can switch hits without a new suppression. In a two-survivor fixture deleting the first row lets the second row take its GT, leaving the second GT missed even though its original location survives NMS. [Synthetic fixtures](test_expansion_prefix.py).

## Natural exposure

Counts weight each matched GT once at its own image and category in the original C=0 assignment, including when several GT share the same image. The filters are nested.

| F | Reference hits .50 | Any old candidate taken on image | Same old class taken | Same class original survivor taken |
|---|---:|---:|---:|---:|
| 0 | 266 | 2 | 1 | 0 |
| 1 | 267 | 5 | 4 | 0 |

All 533 reference matches are protected by the no-deleted-survivor property. The 10 changed image × class × fusion-state sequences involve seven distinct images, all dog, all with exactly one original survivor, which was taken. At F=0 these are 005329, 001558, 000533, 008751, 002736 and 000421. At F=1 these are 005329, 008496, 001558 and 000421. No remaining old candidate was released or newly suppressed in the natural contrasts. The 3 actual .50 losses across fusion states remain fusion effects.

## Exhaustive single-candidate deletion

Replay each accepted old candidate once as the only deleted row from its original image/class/F group, even if it was already suppressed. These are artificial interventions on archived detections, without a change to the model or a claim that a real new class can implement each deletion. The unit is a deletion intervention, with repeated correlated interventions on the same images and two fusion states. The following counts are mechanism coverage, with no natural incidence estimate or population CI.

| Deleted row group | Trials | Any release | Any newly suppressed old survivor | Any GT loss .50 | Any GT gain .50 | Any switch .50 |
|---|---:|---:|---:|---:|---:|---:|
| Originally suppressed | 8,564 | 0 | 0 | 0 | 0 | 0 |
| Originally retained | 1,225 | 1,120 | 30 | 22 | 14 | 517 |
| Retained, at least two original same-class survivors | 790 | 728 | 30 | 13 | 10 | 341 |
| Retained, nonempty guaranteed kept prefix | 492 | 436 | 4 | 11 | 4 | 163 |

Columns overlap. The 30 re-suppression interventions remove 32 additional original survivors. At .75 the 1,225 retained deletions cause losses in 35 interventions (36 GT loss events), gains in 7, and switches in 306. The 790 multi-survivor subset has 30 loss interventions (31 losses), three gain interventions and 190 switches. All tested prefixes agree bytewise, with 527 .50 and 372 .75 protected match occurrences in the 492 nonempty-prefix interventions. Every suppressed-only deletion preserves the entire kept sequence and both matching outcomes.

Examples from real outputs:

* 007658 F=1 bicycle. Delete location 33111. The original kept sequence [33111,33098] becomes [33022]. GT 668 misses at .50 and GT 667 switches. Both miss at .75, including GT 667 whose original match was never deleted. Release and re-suppression occur together.
* 001781 F=0 bicycle. Delete 32712, releasing 32671 and 32714. The surviving 32718 remains. GT 143 gains a hit at both IoUs, with no original hit to lose.
* 008798 F=0 bus. Delete 32945. Prefix [29313,32978] remains and 32946 replaces the deleted row. One reference match in the prefix stays exact, GT 780 switches at both IoUs.

## Additional .50 deletion audit

Among the 533 interventions deleting a reference-matched location, the same GT was matched by another location in 512 and lost in 21. One additional loss occurred at a different location: image 009182, F=1, delete 32549, and released candidate 32589 re-suppresses original location 32782 (GT 802). The retained sequence changes from [32549,26543,26629,32807,32478,32782] to [32589,26543,26629,32807,32478]. These counts describe the artificial single-deletion interventions only.

## Reproduction

Read-only replay verifies input manifest, both sealed ledgers and each dense plane hash. For each of 6,144 natural groups compare both survivor sequences against the collected cells. For each deletion compare native and NumPy NMS, kept bytes before the first removed survivor, and prefix hits against full old and new matches at both IoUs. The public tables retain original and resulting sequences, prefix lengths and all eligible GT transitions. Full replay requires the private inputs and dense archives. Public summary needs only the CSVs.

```bash
export PYTHONPATH=.:tools:model:model/native OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/expansion_prefix.py "$INPUTS" "$RUN" "$NEW_REPORT"
diff -qr "$NEW_REPORT" results/expansion/prefix
python tools/expansion_prefix_summary.py
python -m unittest test_expansion_prefix
```

[Natural groups](results/expansion/prefix/natural.csv) · [Deletion trials](results/expansion/prefix/deletions.csv)
