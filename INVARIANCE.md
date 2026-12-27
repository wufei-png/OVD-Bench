# Which spare rows change an annotated detection?

**At fixed width, repeating one active row or filling with the unnormalized mean preserved every active FP32 bit on 5,000 images.** Admitting zero rows changed matches. With just `person`, a single attention block reproduced 79 of 96 known changes at GT IoU 0.50. With five prompts, zero fill lost one match and gained 15. Encoding an empty string lost 5,273.

We froze the [predictions, tolerances and stopping rules](V1_18_PROTOCOL.md) at `e810ea9` before collection. A passed its archive and probe checks before B began. Both fixed-width hull controls passed. No counterexample triggered an expansion pause. The decoder swaps and extra CPU checks below are post hoc. The results cover YOLOv8s-worldv2 on one T4 in ORT FP32 with 1280² inputs and batch one.

## A · From a local maximum to a person match

We replayed the two [v1.16 A1 endpoints](PAIRED.md) on 196 images. The first 64 manifest entries (D64) and 133 images with an endpoint change overlap on image `561958`. The union contains 1,082 eligible people. All 784 [endpoint checks](results/invariance/bridge.csv) reproduced the archived 84-plane hashes. The 3,136 instrumented calls also matched their ordinary counterparts. The two GT ledgers, including matched locations, and per-image FP agreed at both IoUs.

Each bit in `0000 → 1111` admits the same 79 zero rows at one attention maximum, in block order 12, 15, 18, 21. Only `person` can win the class. Each [single-block contrast](results/invariance/local.csv) holds the other three switches fixed. For each person and IoU we store all [16 matched locations](results/invariance/objects.csv), with `−1` for a miss. A change here means hit ↔ miss unless stated otherwise.

| On the 133 selected images | IoU 0.50 | IoU 0.75 |
|---|---:|---:|
| Endpoint losses / gains | 51 / 45 | 49 / 41 |
| Smallest sufficient subset has 1 / 2 / 3 blocks | 84 / 9 / 3 | 80 / 8 / 2 |
| Block 12 alone reproduces the endpoint | 79 | 71 |
| Block 12 belongs to every sufficient subset | 80 | 77 |
| Multiple inclusion-minimal subsets | 13 | 5 |
| Endpoint changes with a nonzero pair contrast | 25 | 16 |
| Additional changes only in intermediate subsets | 6 | 1 |

**The first block accounted for most endpoint changes.** At IoU 0.50, block 12 alone reproduced 48 losses and 31 gains. Blocks 18 and 21 alone each reproduced eight changes, with overlap. All 12 people requiring multiple blocks needed block 12. The corresponding counts at IoU 0.75 were 41 losses and 30 gains for block 12 alone, seven changes each for blocks 18 and 21, and ten multi-block cases requiring block 12. A sufficient subset need not work in every superset.

These counts condition on known changes. In [D64](results/invariance/blocks.csv) there was one endpoint change at IoU 0.50 and none at 0.75. The pooled sample cannot estimate prevalence. Across the union, 93 people at IoU 0.50 and 53 at 0.75 stayed matched under all subsets but changed location at least once.

### A local effect can disappear before matching

Block 15 changed its gated feature in 1,544 of 1,568 matched toggles. None of its toggles changed a person's hit status at either IoU. A large count of local changes is a poor guide to which block determines a match in this sample.

Conversely, a downstream gate can change when its spare rows stay excluded. On `0000 → 1000` the block 18 spare maximum failed to beat the active logit on both passes in 3,267,715 head/spatial slots. Of those, 3,267,422 sigmoid values changed by a nonzero amount. We counted exact FP32 differences, including small ones. The [upstream probes](results/invariance/inherited.csv) compare fixed downstream switches. They establish propagation through the network, without identifying any one slot as the cause of an object event.

### A joint effect and a reversal

On image `1296`, person `470530`, location `32735` stayed above GT IoU 0.50. Neither block 12 nor 21 alone reached the score threshold. Together they produced a hit.

| Admitted at | Bits | Score | GT IoU | At 0.15 / 0.50 |
|---|---|---:|---:|---|
| None | `0000` | 0.041715 | 0.5404 | Miss |
| 12 | `1000` | 0.058365 | 0.5406 | Miss |
| 21 | `0001` | 0.137345 | 0.5428 | Miss |
| 12 and 21 | `1001` | 0.179931 | 0.5430 | Hit |
| All | `1111` | 0.175656 | 0.5429 | Hit |

At this location the score contrast `s(1001) − s(1000) − s(0001) + s(0000)` was **+0.025936**. The score already showed nonadditivity before the cutoff. On this same image changing block 12 altered block 21's potential spare wins from 8,138 to 8,117. These observations concern different tensors. The winning-slot count cannot identify which feature produced the score. See the [original endpoints](results/paired/traces.csv), [toggled edges](results/invariance/edges.csv) and [nonzero response contrasts](results/invariance/faces.csv).

On image `75612`, person `1265548`, location `32977`, the path `0000 → 0001 → 1001` moved the score `0.148062 → 0.150775 → 0.148459` at GT IoU near 0.747. Block 21 gained the match and adding block 12 lost it again. Comparing only the two endpoints misses this person at IoU 0.50.

### Which decoder inputs were sufficient?

For every change we traced the matched location on the side where it missed. Then we [reran the decoder](tools/invariance_audit.py) with all 16 combinations of score cutoff, ranking score, suppression geometry and final geometry from the two sides. These [four bits](results/invariance/decoder.csv) describe decoder inputs. Within each row the attention block being toggled is fixed. `1100` swaps both score uses and `0011` swaps both box uses. Each test asks whether the swap reproduces the new hit status.

| GT IoU | Changing edges | Miss at cutoff / NMS / localization | Only score swap sufficient | Only box swap sufficient | Either | Neither alone |
|---|---:|---:|---:|---:|---:|---:|
| 0.50 | 822 | 612 / 190 / 20 | 774 | 32 | 16 | 0 |
| 0.75 | 726 | 310 / 260 / 156 | 518 | 164 | 12 | 32 |

At 0.50, swapping scores sufficed on 790 edges, including changes that appeared at suppression. At 0.75, more edges depended on geometry. The miss stage alone cannot tell us which input mattered. The same person can contribute many correlated edges. The swaps test sufficiency at the decoder and do not identify a unique upstream feature.

## B · A prospective five-prompt test

We reused COCO val2017 with the new ordered combination `person, chair, book, bottle, cup` (IDs `1,62,84,44,47`). The ordered mapping gave 15,585 eligible annotations. Spare rows never competed for class labels. Empty text and a single space produced identical tokens and FP32 embeddings, so `empty` covers both. Only `mask → zero` keeps the text bytes fixed while admitting the spare rows. Comparisons among admitted fills hold the mask fixed.

### The local prediction and the dense test

Each head projects the text rows by an affine map. A convex combination stays a convex combination after projection. Its dot product with a fixed visual vector cannot exceed the largest active dot product in exact arithmetic. Preserving that maximum preserves the input to the next block. Repeating the first row tests ties. Averaging the five rows **without renormalizing** tests an interior combination subject to FP32 rounding.

On D64 the 320 [fixed-width probes](results/invariance/probes.csv) matched ordinary execution. Each fill covered 7,372,800 head and spatial positions across the four blocks. `repeat` and `mean` each had zero strict wins. Their largest spare margins were 0 and −0.001383 respectively. Active logits, effective maxima, gates and gated features agreed with `mask`. The `wins` field for `mask` counts potential wins before exclusion. With admission, zeros won 947,155 times and the encoded blank won 741,936 times. On these same 64 images at IoU 0.50, zeros lost no matches and gained one. The blank lost 40 and gained none despite fewer wins. Raw counts ignore margin, context and the downstream decoder.

On all 5,000 images we compared four box and five score planes at 33,600 locations **before** retaining winners. Each contrast covers 168 million locations. The [comparison table](results/invariance/disagreements.csv) separates byte, tolerance and decision failures. The table below counts images relative to `mask`. Absolute limits were `1e−6` for scores and `1e−3` input pixels for boxes. The decision check includes every dense winner, candidate membership, stable ranking and ordered NMS survivors at 0.15. GT is checked separately.

| Variant | Any bit changed | Outside tolerance | Decision changed | Candidate IDs changed | Survivor IDs changed |
|---|---:|---:|---:|---:|---:|
| Repeat | 0 | 0 | 0 | 0 | 0 |
| Mean | 0 | 0 | 0 | 0 | 0 |
| Zero | 5,000 | 5,000 | 5,000 | 747 | 477 |
| Encoded blank | 5,000 | 5,000 | 5,000 | 3,723 | 3,708 |
| Dynamic W=5 | 5,000 | 4,650 | 128 | 0 | 0 |

**Changing width crossed decisions even within tolerance.** The dynamic graph produced [128 label flips](results/invariance/width.csv) on 125 images. All were below cutoff, with a maximum winning score of 0.0011831522. Three other images changed candidate rank alone. Six flips occurred on images wholly inside both limits. On image `450100`, location `23142`, `bottle` at `1.1920929e−7` became `person` at zero. The largest score and coordinate changes on that image were `4.77e−7` and `0.000794`. Across the full manifest the maxima were `3.26e−5` and `0.028534`. Dynamic W=5 changes both graph and shape, outside the fixed-width prediction. This comparison does not isolate the responsible kernel.

At the lower 0.001 cutoff the [width flip on image 456559](EMPTY.md#two-corrections-to-the-original-reading) entered the candidate set under two different classes. Both candidates were suppressed, by different parents. Candidate agreement at 0.15 does not extend to 0.001.

### Match and accuracy effects

We applied the inclusive 0.15 cutoff, stable class-aware NMS at 0.45, restoration to original coordinates and COCOeval with maxDets 100. Masked TP / FP were 9,443 / 6,405 at IoU 0.50 and 7,594 / 8,123 at 0.75. Changes below are relative to those baselines. AP uses the full COCO IoU sweep and is in points.

| Variant | Lost / gained at 0.50 | ΔFP | Lost / gained at 0.75 | ΔFP | AP at 0.15 | AP at 0.001 |
|---|---:|---:|---:|---:|---:|---:|
| Mask, repeat, mean | 0 / 0 | 0 | 0 / 0 | 0 | 25.449457 | 28.882532 |
| Zero | 1 / 15 | +24 | 4 / 17 | +24 | 25.484624 | 28.902642 |
| Encoded blank | 5,273 / 65 | −3,798 | 4,302 / 90 | −4,667 | 12.281911 | 19.974584 |
| Dynamic W=5 | 0 / 0 | 0 | 0 / 0 | 0 | 25.449450 | 28.882527 |

* **Zero fill.** At 0.50, 152 additional matches switched location. Of the 16 [status changes](results/invariance/zero.csv), 14 crossed the cutoff, one changed at NMS and one at localization. On image `234526`, person `1697084`, location `27091` kept its class and improved IoU from 0.597835 to 0.597984. Its score fell from 0.155327 to 0.148416, losing the only primary match. At 0.75, three losses appeared at suppression and one at localization. A small AP increase coexisted with individual regressions.
* **Encoded blank.** At 0.50 it lost 55.84% of reference hits, including 4,482 people. The loss rate per eligible annotation was 33.83% (paired image bootstrap 95% interval 32.56–35.14%). It reduced total FP while increasing book FP by 132. See the [per-class counts and intervals](results/invariance/counts.csv) and [individual events](results/invariance/events.csv). Category `0` pools the five classes. Empty event groups have blank interval endpoints.
* **Dynamic W=5.** Matched locations and FP agreed at both IoUs despite the dense changes. The small AP difference survives [unsharded replay](results/invariance/audit.csv). The [floor check](results/invariance/ap.csv) on the first 256 images raised masked AR100 from 59.44 to 62.03 when the cutoff fell from 0.001 to 0.0001. Even the lower full-run cutoff limits recall.

The [Empty decoder replay](EMPTY.md) follows all 5,273 lost annotations to 0.001. It finds 5,033 recoveries, 4,124 at different locations, and 1,437 new relative losses as Mask also gains recall.

The [D64 four-mask intervention](BLANK.md) holds the encoded blank fixed. Block 12 alone reproduced all 40 primary losses. Masking only 12 recovered every original match location but only four exact predictions. The downstream group changed one low-cutoff match location and two FP counts even with block 12 admitting blanks.

On the [remaining 4,936 images](BLANK_FULL.md), block 12 alone reproduced all 5,233 primary losses, but masking only 12 failed to rescue two. At score .001 and GT IoU .75, one loss required joint admission. [Cutoff partitions](BLANK_FULL.md#exploratory-cutoff-analysis) show why sufficiency at one threshold does not establish it at another.

For this fixed graph, repeating a row is the simplest tested way to preserve the masked result while admitting all rows. This conclusion requires excluding spare classes from selection. We tested one new vocabulary on reused images, with internal probes on the first 64 only. Other vocabulary orders, distractors, precisions, implementations and datasets remain open.

The [closing review](V1_18_REVIEW.md) distinguishes simultaneous exceptions from failures at any cutoff and tests whether adjusting Empty to Mask's FP budget restores the same objects.

## Cost and replay

The [frozen collection](results/invariance/identity.json) ran on December 26, 2026 from 14:26:08 to 15:33:33 UTC on one Tesla T4 (driver 570.133.07, ORT 1.20.2, TF32 off, cuDNN `HEURISTIC`). A took 832 s through sealing for 6,664 calls. B took 3,186 s for 30,320 calls. The total host window of 67 min 25 s includes setup and A scoring. The run retained about 21.8 GiB. Separate CPU scoring of B took 225 s and the decoder and unsharded checks took another 191 s. [Graph and run digests](results/invariance/evidence.json) include first-call placement. Fixed graphs recorded 249 CUDA nodes. The dynamic graph recorded 252 CUDA and 17 CPU nodes.

**Order confound.** Mask ran first on 834 images (35.996 ms median) and immediately after dynamic W=5 on the other 4,166 (42.498 ms). The [predecessor split](results/empty/timing.csv) rules out reading the pooled difference as the isolated overhead of masking. The schedule cannot separate configuration, position and predecessor effects.

| Median cost | Feed preparation (µs) | Bound detector (ms) | Full readback (ms) |
|---|---:|---:|---:|
| Mask | 15.70 | 42.242 | 2.744 |
| Zero | 15.43 | 36.377 | 2.707 |
| Repeat | 11.04 | 36.370 | 2.724 |
| Mean | 28.83 | 36.532 | 2.707 |
| Encoded blank | 11.26 | 36.618 | 2.730 |
| Dynamic W=5 | 0.57 | 33.676 | 0.425 |

The [timings](results/invariance/costs.csv) cover 100 feed preparations per case and 5,000 rotated calls with resident inputs. The one-time bind and upload measurements include cold setup. Fixed and dynamic outputs transferred 11,289,600 and 1,209,600 bytes per image respectively. The detector timer ends at output synchronization. Readback, selection and scoring are outside it. These are component measurements from the quality run. A deployment comparison still needs a paired end-to-end timer.

Run `python -m unittest test_invariance` to check the public tables against each other and the original signed events. The raw archive retains dense winners, labels and hashes. Rechecking every nonwinning active value requires recollection. For a fresh run use the [frozen instructions](V1_18_PROTOCOL.md#collection-and-sealed-replay) and original inputs. With both phases scored, use the reporting checkout and absolute paths for `INPUTS`, `ARCHIVE` (v1.16) and `RUN` (v1.18). Use a working copy of the run for supplemental tables.

```bash
CODE="$PWD"
export PYTHONPATH="$CODE/model:$CODE/model/native:$CODE/tools"
export PROMPTS=80 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
(cd "$INPUTS" && python "$CODE/tools/invariance_audit.py" "$RUN" "$ARCHIVE")
python tools/invariance_report.py "$RUN"
python tools/invariance_report.py "$RUN" "$OUT"
```

The audit verifies sealed payloads, swaps decoder inputs and recomputes all six 0.15 evaluations with NumPy NMS and one unsharded evaluation per setting. It shares coordinate restoration and COCOeval with the original scorer. Both GT location arrays and per-image FP arrays matched exactly. AP, AP50, AP75 and AR100 agreed within `1e−6` points. The [publisher](tools/invariance_report.py) checks the active hashes against comparison flags, extracts width flips and verifies the sealed CSVs before producing the compact tables. Seals refer to the original private identity. The public identity retains the model and driver and omits the device UUID. Publish outside the private run directory.
