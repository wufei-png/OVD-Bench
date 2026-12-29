# Where did the old YOLOE hits go?

**CPU verdict on endpoint01.** Raising the global cap alone has zero opportunity
at .10 or .15 on these 5,000 images under the original scores and ordering.
The 300th score peaked at **0.05216652** on image 345469. At most 197 and
152 pairs respectively passed. At .001, 2,127 images filled the cap.
The [L4 study](ATTRIBUTION.md) traced localization and class scores before
both caps. The [P0 joint rejection](UPGRADE.md) stands.

## Score support versus assignment

The reference is v8s .15 at IoU .50, with 17,831 old hits and a 19,034 FP
limit. Follow the same 2,247 old hits missed by 26s .15. Match the original
returned ranks after clipping. Among remaining misses, first check for
any box at IoU ≥.50 at that cutoff, then the correct label, then its first
valid within-class rank and actual COCO assignment.

| 26s cutoff | Common | FP | Recovered from 2,247 | No qualifying geometry | Other label only | Past 100 | Assignment |
|---|---:|---:|---:|---:|---:|---:|---:|
| .15 | 15,584 | 28,047 | 0 | 2,056 | 178 | 1 | 12 |
| .10 | 16,226 | 41,630 | 642 | 1,435 | 158 | 1 | 11 |
| .001 | 17,351 | 1,017,796 | 1,767 | 444 | 27 | 5 | 4 |
| All 300 | 17,370 | 1,438,697 | 1,786 | 423 | 29 | 6 | 3 |

Of 1,605 remaining .10 losses, lowering to .001 recovered 962 with no
qualifying geometry at .10, 155 with only another label and eight with
a matching conflict. A different rank can win. These are observations
after score selection. A low class score can hide a well-localized position.
Only dense output can separate the two. [Capacity](results/candidates/capacity.csv)
· [First eligible and actual winning ranks](results/candidates/loss_trace.csv)

### What can the tail change?

The 480 .001 misses span 464 images. Of these, 256 on 251 unfilled images
cannot gain an above-floor pair by extending the same ranking. The remaining
**224 on 213 filled images** include 204 without qualifying returned geometry,
14 with only another label, five trimmed and one with an assignment conflict.
In 11 of the 224 cases (the five trimmed and six without qualifying geometry),
100 valid same-class detections already precede the tail. Thus **at most 213
of 224 GT** could benefit at .001 by appending pairs while freezing the first
300 and maxDets. The numerical equality to the image count is incidental.
Tied replacements, suppression or rescoring change this question.

Isolating the evaluator instead, increasing per-class maxDets from 100 to
300 on the same .001 return recovered exactly five old hits and 69 TP
overall, with 3,015 additional FP. On the 213 target images alone this was
five old hits, 21 TP and 333 extra FP. At .10 the full-manifest change
was one old hit, five TP and seven FP. These are diagnostic evaluator changes.

Keeping maxDets 100 and admitting all sub-.001 returned scores recovered
19 old hits at 420,901 extra FP. Eighteen first qualified below .001.
GT 172582 on image 502229 already had a qualifying row assigned elsewhere
and gained a later match. Combining both relaxations recovered 25 at
427,102 extra FP. First support and actual recovery answer different questions.

## What does the .10 floor cost?

At .10 the unfiltered set exceeds the 90% stress target by 178 old hits
but needs to shed 22,596 FP. Each hindsight bound below includes entire
tied score groups after selection and maximizes common hits at the same
pooled limit. The fold rule has 400 possible prefixes. Its extra freedom
does not give a deployable cutoff vector.

| Floor | Class common | Min FP for 90% | Class × fold common | Min FP for 90% |
|---|---:|---:|---:|---:|
| [.001](results/upgrade/bounds.csv) | 15,625 | 25,109 | 15,910 | 20,874 |
| [.10](results/candidates/bounds.csv) | 15,600 | 27,737 | 15,852 | 22,633 |

The restriction costs 25 and 58 attainable hits at budget. Even with fold
freedom the .10 gap is 196. The retained-prefix optimization here uses
the independent minimum-cost frontier routine from the review.

## Returned-row ablations

**Geometry** keeps the first archived rank per exactly equal padded FP32
xyxy tuple, without refilling. The archive lacks position IDs. This proxy
can merge coincident positions. **NMS** applies stable class-aware suppression
above .45 IoU on the historical padded xywh path. The combination runs
geometry first. Selection precedes restoration, clipping and maxDets 100.
Each arm was rematched. Fixed score and within-category prefix cuts preserve
the earlier assignments of that arm. The frozen P0 class filter is applied
after these interventions. No new model was selected.

| At .10 | FP50 | TP50 | Common50 | Old saved / lost vs original .10 | AP |
|---|---:|---:|---:|---:|---:|
| Returned | 41,630 | 22,654 | 16,226 | 0 / 0 | 24.602 |
| Geometry | 30,390 | 21,700 | 15,843 | 0 / 383 | 24.180 |
| NMS | 34,120 | 22,260 | 16,048 | 0 / 178 | 24.563 |
| Both | 23,935 | 21,322 | 15,665 | 0 / 561 | 24.126 |

At .15 geometry dropped 7,026 rows, 742 net TP and 334 old hits after
reassignment. NMS lost 134 old hits. At .001 no arm recovered a persistent
old hit at fixed maxDets. On the 213 diagnostic images, geometry, NMS and
both respectively retained 882, 903 and 870 of 1,141 old hits versus 917
originally. Applying the locked P0 class rule gave 15,095, 15,266 and 14,971
common across all images versus 15,392 originally.

### Reusing the saved FP budget

First match exactly 19,034 FP post hoc with one global cutoff per arm.
Then repeat the archived five-fold global procedure on each decoder,
selecting the lowest feasible observed training score on four folds.
Every cutoff exceeded .10. The exact pooled common counts in table order
were **14,686 / 14,945 / 15,003 / 15,274**. Below are disjoint held-out
totals. Changes compare the same GT or original detection rank against the
returned global control. All AP values use .50 through .95.

| Global five-fold | FP50 | TP50 | Common50 | Old saved / lost | FP added / removed | FP75 | Common75 | AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Returned | 19,026 | 18,956 | 14,685 | 0 / 0 | 0 / 0 | 23,525 | 10,424 | 23.123 |
| Geometry | 19,026 | 19,464 | 14,940 | 519 / 264 | 3,401 / 3,401 | 23,780 | 10,525 | 23.263 |
| NMS | 19,029 | 19,587 | 14,997 | 405 / 93 | 2,753 / 2,750 | 23,928 | 10,522 | 23.499 |
| Both | 19,028 | 20,234 | 15,269 | 934 / 350 | 5,945 / 5,943 | 24,277 | 10,596 | 23.703 |

The combined improvement of **584 [510, 678]** over global depends on lowering
the score cutoff. It still trails P0 class by 123 at 43 more FP, exceeds
the .75 limit by 985 and misses the .75 common target by 337. Four folds
exceeded their .50 FP budgets. Person contributed 457 of the net gain
over global, dining table 13. NMS alone raised the .10 class × fold oracle
to 15,922, still 126 short. The combined arm can reach only 15,665 even
without an FP limit at this floor. No advance to deployment.

[Effects](results/candidates/effects.csv) · [GT changes](results/candidates/old_changes.csv)
· [Groups](results/candidates/groups.csv) · [Cuts](results/candidates/cuts.csv)
· [Paired intervals](results/candidates/intervals.csv)

In the ledgers, floor means .001, all includes every returned score, and
300 suffixes relax maxDets. Compare each row with the unmodified 100-limit
return at its rule, using .001 for all. For the isolated maxDets effect
within another decoder subtract its own 100-limit totals. Blank AP means
unscored. Intervals use 1,000 paired draws within the five fixed folds,
PCG64 11902, with budgets and global thresholds refitted. They describe
these contrasts marginally on the reused benchmark. Prior CPU host samples
overlapped other tasks and serve only as implementation cost references.

## Where the FP budget went

Post hoc on the same 5,000 images at IoU .50. Compare the locked P0 class
filter with equal-padded-box deletion followed by NMS and a refitted
global cutoff. Both use held-out decisions. Micro pools 17,831 old hits.
Macro averages 79 class retention rates equally. COCO category 89 had
zero old hits and still contributes FP.

| Policy | Common | FP | Micro % | Macro % |
|---|---:|---:|---:|---:|
| Class | 15,392 | 18,985 | 86.32 | 80.47 |
| Both | 15,269 | 19,028 | 85.63 | 83.37 |
| Paired difference, 95% interval | −123 [−193, −46] | +43 | −0.69 [−1.08, −0.26] | +2.90 [1.94, 3.83] |

Both recovered 503 [456, 558] and lost 626 [574, 676] old hits relative
to class. Of 52 categories with more hits, 40 also spent more FP. Person
lost 263 (5,871 → 5,608) as its FP fell from 3,798 to 2,060. Dining
table gained 57 (50 → 107) as FP rose from 333 to 832. At exactly 333
FP the two pooled prefixes kept 51 and 54 tables. At 832 they kept 100
and 107. The large observed table change depends on the allocation.

To isolate candidate selection, give each decoder the same class caps.
For each class use its best pooled original-score prefix down to .10,
including whole ties, with that decoder's rematched labels. The shared
vector takes the smaller observed spend and clips to both decoders'
available .10 FP counts in each category.

| Hindsight class caps | Original FP | Both FP | Original common | Both common | Δ common [95%] |
|---|---:|---:|---:|---:|---:|
| Class spend | 18,985 | 16,562 | 15,413 | 15,343 | −70 [−126, −11] |
| Both spend | 19,028 | 19,028 | 14,824 | 15,278 | +454 [385, 553] |
| Shared attainable | 15,027 | 15,027 | 14,590 | 15,076 | +486 [413, 587] |

Both exhausts its supply with 2,423 FP unused under class caps. Each
of the last two rows matches actual spend in all 80 categories. With
shared caps 54 classes gained and 14 lost. Micro rose 2.73 [2.31, 3.29]
points and Macro 1.86 [1.18, 2.55]. Moving the original decoder from
class spend to Both spend costs 589 hits [512, 692]. Switching decoder
there recovers 454. This yields −135 across pooled prefixes. The
out-of-fold difference is −123 because pooling also changes which
scores pass within a category (class +21 and Both +9 on pooling).
The allocation and selection terms depend on the path through the table.
These label-informed budgets supply no deployment rule or revised gate.

[Category transfers](results/candidates/transfer.csv) ·
[Marginal paired intervals](results/candidates/transfer_intervals.csv).
PCG64 11904, 1,000 image draws with replacement within the five folds.
Condition on the frozen out-of-fold decisions, recompute class spend,
support, available supply and pooled prefixes on each draw.

## Reproduction

Use the clean 2b18e31 [replay setup](REPRODUCE.md#frozen-archive-replay),
Python 3.10.20, NumPy 1.26.4 and pycocotools 2.0.7. Start in this checkout.
Use a private scratch directory for the verified P0 cache and per-arm arrays.
The replay checks the historical NMS binary hash, cache digest, manifest and
annotations. Use the sealed binary if local compilation differs.

```bash
python tools/check_replay.py
mkdir -p "$REPORT/.work"
replay "$C17" "$INPUT17" "$REPORT/tools/upgrade_audit.py" "$ENDPOINT" "$REPORT/.work/audit.npz"
g++ -shared -fPIC -O3 -ffp-contract=off -std=c++17 "$C17/model/native/val_nms.cpp" -o "$REPORT/.work/val_nms.so"
replay "$C17" "$REPORT/.work" "$REPORT/tools/candidate_replay.py" "$INPUT17"
replay "$C17" "$REPORT/.work" "$REPORT/tools/candidate_report.py"
replay "$C17" "$REPORT/.work" "$REPORT/tools/candidate_intervals.py"
replay "$C17" "$REPORT/.work" "$REPORT/tools/candidate_transfer.py"
PYTHONPATH=model:model/native:tools python -m unittest test_candidates test_upgrade test_retention test_endpoint_results
```

The returned .001 ledger agreed row by row with the sealed P0 reconstruction
at both IoUs. A separate historical COCOeval pass on each held-out global
selection reproduced all ten assignments and AP within 0.000001 point.
