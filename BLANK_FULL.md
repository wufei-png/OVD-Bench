# Block 12 explains most Empty losses, not exact predictions

**At score 0.15 and GT IoU 0.50, admitting blanks at block 12 alone reproduced all 5,233 endpoint losses on the remaining images. Masking only block 12 recovered 5,231 hits, but just 479 original predictions byte for byte.** The two rescue failures are real. A separate strict-IoU loss at the lower cutoff also disproves universal sufficiency across operating points.

We froze the [extension rules](BLANK_PROTOCOL.md) at `c888e4f` on December 27, 2026. We reused [D64](BLANK.md) and collected the remaining 4,936 images (R4936) once. The endpoints on these images were already known; the two intermediate masks were not. The endpoints, five active class embeddings and 75 encoded blank rows are the same as in D64. Each bit admits blanks at one attention maximum, in block order 12/15/18/21. No blank enters class selection. This identifies the effect of 12 versus the **group** 15/18/21, not a particular downstream block.

## Fixed operating points

For a GT hit under `0000` but missed under `1111`, the columns are (Y1000,Y0111), **not** four mask names. Sufficiency for losing it is 00 + 01; rescue by masking 12 is 01 + 11. An exception to either is any cell except 01. One valid exception rejects the corresponding universal claim. Each denominator is specific to a score and IoU; do not sum rows.

| Sample | Score | IoU | Losses | 00 | 01 | 10 | 11 | Exceptions (95% paired interval, %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D64 | .15 | .50 | 40 | 0 | 40 | 0 | 0 | 0 |
| D64 | .001 | .50 | 14 | 0 | 14 | 0 | 0 | 0 |
| D64 | .15 | .75 | 34 | 0 | 34 | 0 | 0 | 0 |
| D64 | .001 | .75 | 10 | 0 | 10 | 0 | 0 | 0 |
| R4936 | .15 | .50 | 5,233 | 2 | 5,231 | 0 | 0 | 0.0382 [0, 0.0970] |
| R4936 | .001 | .50 | 1,663 | 0 | 1,663 | 0 | 0 | 0 |
| R4936 | .15 | .75 | 4,268 | 4 | 4,264 | 0 | 0 | 0.0937 [0.0223, 0.1921] |
| R4936 | .001 | .75 | 1,913 | 4 | 1,908 | 0 | 1 | 0.2614 [0.0519, 0.5147] |
| All | .15 | .50 | 5,273 | 2 | 5,271 | 0 | 0 | 0.0379 [0, 0.0968] |
| All | .001 | .50 | 1,677 | 0 | 1,677 | 0 | 0 | 0 |
| All | .15 | .75 | 4,302 | 4 | 4,298 | 0 | 0 | 0.0930 [0.0225, 0.1929] |
| All | .001 | .75 | 1,923 | 4 | 1,918 | 0 | 1 | 0.2600 [0.0532, 0.5256] |

At .001 / .50 all 239 persistent and 1,424 new R4936 losses were 01. D64 contributed one persistent and 13 new. At .001 / .75 there were three 00 among 887 persistent losses and one 00 plus one 11 among 1,026 new losses in R4936. [Full results](results/blank-full/losses.csv) include image counts and both rates separately.

### Rescue is not equality

At the primary operating point, each successive column requires the preceding one. We compare `0111` against `0000`. Exact prediction requires the same raw index, winning label, FP32 winning score and four raw box values. Exact active also requires the other four class scores. This is not equality of the entire detector output.

| Sample | Endpoint losses | GT recovered | Same matched index | Exact prediction | Exact active |
|---|---:|---:|---:|---:|---:|
| D64 | 40 | 40 | 40 | 4 | 4 |
| R4936 | 5,233 | 5,231 | 5,198 | 479 | 478 |
| All | 5,273 | 5,271 | 5,238 | 483 | 482 |

In R4936 the rates per loss were 99.962% [99.903, 100] for hits, 99.33% [99.10, 99.54] for the same index and **9.15% [8.23, 10.15]** for exact predictions. Among 5,231 recovered hits, 33 used another location. In the reverse comparison, `1000` lost two *additional* reference hits that `1111` retained. Reproducing every endpoint loss does not imply reproducing the whole set of losses.

### Class differences

Primary R4936 results. Loss rates divide by reference hits in the same class, not by GT count or by all losses. The two person exceptions do not demonstrate a higher exception probability for people: most losses are people, and only 30 books were lost.

| Class | Reference hits | Endpoint losses | Loss % [95%] | Rescued | Same index | Exact prediction |
|---|---:|---:|---:|---:|---:|---:|
| Person | 7,393 | 4,443 | 60.10 [58.45, 61.59] | 4,441 | 4,411 | 341 |
| Chair | 652 | 262 | 40.18 [35.64, 44.80] | 262 | 259 | 14 |
| Book | 109 | 30 | 27.52 [17.47, 38.33] | 30 | 30 | 6 |
| Bottle | 603 | 247 | 40.96 [35.11, 46.19] | 247 | 247 | 59 |
| Cup | 601 | 251 | 41.76 [36.23, 46.94] | 251 | 251 | 59 |

D64 lost 39 people and one bottle; all 40 returned, with exact predictions for three people and the bottle. There is no D64 rescue denominator for the other classes. In R4936, book FP rose from 441 to 569 across endpoints despite the pooled decline.

## What the downstream group changed

The [edge comparisons](results/blank-full/edges.csv) use every eligible GT, not only endpoint losses. Each entry below is **lost / gained / switched location among common hits** on R4936. The last column counts downstream losses outside the endpoint-loss cohort, in the same edge order.

| Score / IoU | 12 masked: 0000 → 0111 | 12 admitted: 1000 → 1111 | Outside |
|---|---:|---:|---:|
| .15 / .50 | 2 / 1 / 66 | 0 / 3 / 18 | 0 / 0 |
| .001 / .50 | 2 / 4 / 93 | 0 / 5 / 60 | 2 / 0 |
| .15 / .75 | 4 / 5 / 51 | 1 / 4 / 14 | 0 / 1 |
| .001 / .75 | 6 / 11 / 63 | 2 / 6 / 44 | 2 / 1 |

D64 had no downstream hit changes, only one location switch on the admitted edge at .001 at both IoUs. In R4936, downstream admission with 12 masked independently lost 2 of 9,358 primary hits (0.0214% [0, 0.0539]). Net change was −1 [−4, +2]. With 12 already admitted it lost none of 4,187 and gained three. The absence of net degradation would not rule out individual losses.

**Post hoc localization of every downstream loss.** The [audit](tools/blank_exceptions.py) replayed the affected images with NumPy NMS and COCOeval, checking all GT locations for that cutoff against the breakpoints. The [17 fixed-point loss records](results/blank-full/exceptions.csv) span 11 images; the same GT can recur across IoUs or floors. The first failed stage concerns the source location, not every possible detection.

* **Primary 00, both people.** On image 304812, GT 1205302, location 14007 fell from .150262 to .147570 with IoU .6869 after the change. On 105923, GT 489215, location 28416 fell from .154471 to .145033 with IoU .7037. Both still won their class. Each was lost under either factor alone. At .001 both `0111` matches return at the original indices.
* **Strict 11, cup.** On 397354, GT 1886724 at .001 / .75, location 7301 retained score .00292230 and GT IoU .76588. Location 7300 rose from .00271642 to .00295168 when the downstream group was admitted after 12. The two exchanged suppression roles. The surviving box had GT IoU .72426: enough at .50, not .75. This is a genuine failure of sufficiency, not a cutoff crossing at the old location.
* **Hidden losses at .001 / .50.** On 222299 and 463842 two bottles matched at both endpoints but not in `0111`. Mutual IoU with the higher-ranked candidate crossed .45 (.449982 → .450506 and .449984 → .450043). On 463842 the original score and GT IoU did not change. Looking only at the original prediction misses changes to its competitors.
* **Other strict losses.** At .15 / .75 with 12 masked, two losses first failed at NMS and two at localization. For example, GT 1291464 on 523957 moved from .750022 to .749915 IoU. On 368900 the chair was detected at .75 only by `1000`; its loss on downstream admission is invisible in an endpoint-only comparison.

## Accuracy, interaction and uncertainty

[COCO AP](results/blank-full/metrics.csv) is in points over IoU .50:.95. Hit/FP counts use .50. Arm order is `0000 / 1000 / 0111 / 1111`.

| Sample / score | Hits | FP | AP |
|---|---|---|---|
| D64 / .15 | 85 / 45 / 85 / 45 | 51 / 28 / 51 / 28 | 56.353 / 50.842 / 56.353 / 50.842 |
| R4936 / .15 | 9358 / 4187 / 9357 / 4190 | 6354 / 2581 / 6351 / 2579 | 25.355 / 12.178 / 25.373 / 12.189 |
| All / .15 | 9443 / 4232 / 9442 / 4235 | 6405 / 2609 / 6402 / 2607 | 25.449 / 12.269 / 25.460 / 12.282 |
| D64 / .001 | 105 / 92 / 105 / 92 | 1774 / 1118 / 1774 / 1120 | 57.564 / 56.578 / 57.563 / 56.582 |
| R4936 / .001 | 13798 / 12402 / 13800 / 12407 | 224459 / 127990 / 224519 / 128038 | 28.834 / 19.918 / 28.844 / 19.922 |
| All / .001 | 13903 / 12494 / 13905 / 12499 | 226233 / 129108 / 226293 / 129158 | 28.883 / 19.969 / 28.893 / 19.975 |

In R4936 at .15 the endpoint AP change was −13.167 [−13.965, −12.223] vs −13.178 [−13.986, −12.221] for block 12 alone. Downstream changes with 12 masked and admitted were +.018 [−.011, +.029] and +.011 [−.010, +.030]. These small differences are not an equivalence test. FP changed by −3 [−13, +7] and −2 [−7, +3]. At .001 FP instead increased by 60 [21, 100] and 48 [24, 72].

The [signed hit interaction](results/blank-full/interactions.csv) is Y1111 − Y1000 − Y0111 + Y0000. D64 had none. R4936 had five +1 and one −1 primary interactions, no ±2, for +4 hits [0, 9]. Of endpoint ties, two common hits were lost and one common miss gained in at least one intermediate arm. The [AP interaction](results/blank-full/ap.csv) was −.007 [−.025, +.028]. At the 5,233 original loss indices, target score interaction was positive in 2,532 and negative in 2,247 (median absolute .000140); 4,784 had nonzero box interaction. Nonzero FP32 contrasts need not change decisions.

Intervals are paired image bootstrap percentiles, 2,000 draws for counts and rates and 400 for AP contrasts. Images without targets remain in the draw. Undefined ratios are omitted, with valid counts in the tables. D64 had only four eligible classes and 88 AP draws changed class support. A degenerate resampling interval at zero observed events is **not** a population bound. The pooled sample is not independent replication.

## Exploratory cutoff analysis

**Post hoc, not a revised protocol.** Raising the cutoff keeps a score prefix, including whole equal-score groups. Greedy NMS, top-100 truncation and COCO matching process that prefix first. An eligible GT hit at .001 thus remains at its matched location through its inclusive matching score, then disappears. This is the score of the actual match, not the largest score at an arbitrary reference index. For scores A/B/C/D in arm order, the endpoint-loss interval is (D,A] clipped to the domain [.001,1]. Split only at B and C. A miss at the floor has score −1. Use the FP32 cutoff and FP32 score, not rounded display values.

Direct CPU replay of image **384666** verified both supplied cases:

* GT 546837: at .50 confidence, only `0000` hits (cell 00). The interval is (.498276234, .505104661]. Person 27396 improves slightly from .894770 to .894776 GT IoU under `0111`, but no longer clears the cutoff.
* GT 487901: at .1155 only `1111` misses (cell 11). The interval is (.115415215, .115537584]. The lower boundary is the winning **replacement** 28379, not 28139's .11539954 in `1111`.

A third case emerged from the partition. On **271116**, chair 382162 at both IoUs enters cell **10** on (.171557009, .171888530]. Location 33043 matches in all arms at .001. At the upper breakpoint, block 12 alone preserves the hit but the downstream group alone removes it. Direct CPU replay at the interval boundaries confirmed the transition. None of these exploratory examples is counted as an exception at .15 / .50.

| IoU .50 | GT ever in endpoint loss | Ever 00 | Ever 01 | Ever 10 | Ever 11 | Ever any exception | Exception share of summed width |
|---|---:|---:|---:|---:|---:|---:|---:|
| D64 | 103 | 45 | 103 | 0 | 24 | 58 | 0.0783% |
| R4936 | 13,268 | 4,638 | 13,263 | 1 | 2,327 | 5,719 | 0.0643% |
| All | 13,371 | 4,683 | 13,366 | 1 | 2,351 | 5,777 | 0.0644% |

A GT can enter several cells. **43.10%** of R4936 GT with an endpoint-loss interval have an exception somewhere, but most such intervals are narrow: median widths .000116 for 00 and .000092 for 11, vs .26777 for 01. This explains the difference from the fixed operating point. [Widths](results/blank-full/widths.csv) give equal weight to linear cutoff distance, not a probability distribution over users' thresholds. The widest strict-IoU exceptions need not be narrow: on 412286, suppression removes a .82776 match even at .001.

The [post hoc closing review](V1_18_REVIEW.md) counts at most 11 exceptions at any single shared cutoff on R4936 for each IoU. It also compares threshold calibration with excluding blanks from block 12.

## Evidence and replay

One T4, ORT 1.20.2 FP32, TF32 off, HEURISTIC, 1280², B=1. [Collection](tools/blank_extend.py) used 19,744 ordinary calls and no new probes or shared calls. Collector time was 1,915 s (31 min 55 s), of which 764 s was synchronized bound inference. The sealed extension occupies 22.25 GiB. [CPU replay](tools/blank_score.py) took 268 s; the first paired [summary](tools/blank_summary.py) took 181 s on a separate host. All validity checks passed. Neither the old archives nor the frozen D64 protocol was rewritten.

[Breakpoints](results/blank-full/breakpoints.csv) contain both IoUs per GT. Read scores as FP32. For a common low-cutoff match the edge code is −1 for a changed or missing index, 0 for the same index with a changed winning prediction, 1 for an exact winning prediction only and 2 for all nine values identical. Apply the cutoff to **both** scores before interpreting a code. Continuous interactions are at the `0000` low-cutoff match. In [exceptions.csv](results/blank-full/exceptions.csv), `hits` is in arm order, not a mask; `parent_iou` compares the pair and `parent_gt_iou` compares the parent with the target.

Use the [original inputs](V1_18_PROTOCOL.md#collection-and-sealed-replay) and absolute paths: `ARCHIVE` (v1.16), `RUN` (v1.18), `PILOT` (D64), `COLLECTION` (R4936), and fresh `SCORE` and `OUT`. Keep archives read-only. [Evidence](results/blank-full/evidence.json) identifies the original seals. Public tests need neither private data nor a GPU.

```bash
CODE="$PWD"
export PYTHONPATH="$CODE/model:$CODE/model/native:$CODE/tools"
export PROMPTS=80 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
python -m unittest test_blank test_blank_full
(cd "$INPUTS" && python "$CODE/tools/blank_score.py" "$RUN" "$ARCHIVE" "$PILOT" "$COLLECTION" "$SCORE")
python tools/blank_summary.py "$SCORE" "$OUT"
(cd "$INPUTS" && python "$CODE/tools/blank_exceptions.py" "$ARCHIVE" "$PILOT" "$COLLECTION" "$SCORE" "$OUT/exceptions.csv")
diff -qr results/blank-full "$OUT"
```
