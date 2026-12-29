# Predicting the first World padding change on VOC2007

**December 29, 2026. Both checkpoints passed the three primary FP32 prediction gates. The secondary GT risk model failed the joint baseline comparison.** Across 1,024 image/model/direction paths the earliest block at the endpoint was always 12. At the independently bracketed onset only 191 paths started at 12. The first maximum change often affected boxes, sometimes left even the sigmoid unchanged, and produced zero GT assignment changes at the predicted upper sides.

[Protocol](BOUNDARY_PROTOCOL.md) · [Development](BOUNDARY_CPU.md) · [Sample](results/boundary/sample.csv) · [Evidence](results/boundary/voc/evidence.json)

We used 256 VOC2007 test images, YOLOv8s-worldv2 (s) and YOLOv8m-worldv2 (m), six held-out words, width 80, 1280², B=1 and one T4. Each Mask probe evaluated the empty-string and zero embeddings as excluded rows. Their logits and active logits determined every forecast before admission. The intervention moved 74 identical, output-ineligible spare rows from the unnormalized active mean to each endpoint. Masks excluded all spares in the reference. Repeat and Mean admitted them and matched the reference on every observed active tensor and decision in all 1,024 control pairs.

## H1 · Boundary resolution and error

The real-arithmetic result gives a closed safe segment under the audited coupling. A strict excess begins above its infimum. In FP32 we tested an empirical interpolation. Independent brackets came from Mean, six fixed points and 12 bisections of the first observed stable/changed interval. The predicted sides played no role in choosing that interval. All 512 pairs per checkpoint resolved across all 256 images. No zero, infinite, out-of-range, exactly tied minimum, duplicate input or sampled reversal occurred. No FP32 certificate was claimed.

| Quantity in units of 10⁻⁶ of the path | s | m |
|---|---:|---:|
| Median / P95 bracket width | 6.104 / 109.863 | 6.104 / 6.104 |
| Mean absolute error, possible range | 1.526–30.568 | 1.851–7.182 |
| Median absolute error, possible range | 0–7.640 | 0–5.489 |
| P95 absolute error, possible range | 9.185–102.902 | 9.407–15.524 |
| Bootstrap 95% interval on upper P95 | 99.136–104.947 | 13.452–18.639 |
| Largest upper error | 120.994 | 105.909 |

Both met the 110 width and 200 upper-error P95 limits above. The mean error advantage, using baseline lower error minus predictor upper error in original t units, was .04322 [.04257,.04390] and .06399 [.06276,.06521] against constant .10, and .02677 [.02609,.02747] and .04119 [.04000,.04238] against the direction-specific development medians.

**Resolution matters.** All predicted ±.0001 sides straddled a change, yet the estimate fell outside the tighter independent bracket in 149 s and 218 m cases. On m Empty image 006401, t̂=.052368419 fell below [.052429199,.052435303]. All error bounds condition on a single transition. The [rounding fixture](test_boundary.py) proves that sampling alone cannot exclude an earlier transient win. The wider intervals for s reflect the .10–.55 grid gap for many Empty paths. Comparing error ceilings across checkpoints conflates resolution with accuracy.

[All brackets, competitors, predicted and observed sites](results/boundary/voc/brackets.csv) · [Bootstrap metrics, including signed bounds](results/boundary/voc/summary/metrics.csv)

## H2 · Fixed points

At t ∈ {.025,.05,.075,.10,.55,1}, strict t>t̂ classified all 6,144 observations correctly. The 3,072 s observations had 2,024 changes and 1,048 stable outcomes. For m these counts were 2,622 and 450. All observed earliest blocks agreed with the per-point prediction. The complete set of strict wins at that block differed on 29 fixed points and two upper sides, each by one slot. Image 007116 s Zero at .10 gained a win at (18,3,67,65) absent from the forecast.

| Balanced accuracy | s | m |
|---|---:|---:|
| Mask | 1 | 1 |
| Constant .10 | .7530 | .6953 |
| Development medians | .8319 | .8404 |
| Always / never | .5 | .5 |

Lower paired 95% bounds on improvement were .2437/.3029 against .10 and .1605/.1559 against the medians. Both clear the .95 accuracy target and the improvement gates. Fixed points within an image are dependent. An interval collapsed at 1 under resampling does not establish a zero population failure rate.

[Classification by direction and t](results/boundary/voc/summary/fixed.csv) · [Every differing strict slot](results/boundary/voc/sites.csv)

## H3 · Earliest block and site at the independent upper limit U

| Model, direction | 12 | 15 | 18 | 21 | Correct block | Correct unique site |
|---|---:|---:|---:|---:|---:|---:|
| s Empty | 166 | 0 | 0 | 90 | 255 | 229 |
| s Zero | 0 | 0 | 104 | 152 | 254 | 250 |
| m Empty | 22 | 0 | 0 | 234 | 255 | 252 |
| m Zero | 3 | 3 | 64 | 186 | 253 | 249 |

Each row has 256 paths. With abstentions charged as failures, s achieved 509/512 blocks (99.41% [98.63,100]) and 479/512 sites (93.55% [91.41,95.51]). m achieved 508/512 (99.22% [98.44,100]) and 501/512 (97.85% [96.48,99.02]). Both exceeded 95% and 90% respectively. Constant 21 scored 47.27% and 82.03%, with paired lower improvement bounds 47.66 and 13.67 percentage points. Constant 12 scored 32.42% and 4.88%. The development site (21,1,35,1) scored zero.

There were 33 s and 11 m forecasts with competitors within .0001. Seven spanned blocks and triggered block abstention. Every non-abstaining block and unique site was correct. At U there were 20 multiple-site observations on s and zero on m. The raw minimizing site was absent from the observed set on s Empty 000568 (21 to 12), m Zero 006195 and m Zero 007081 (different coordinates at 21). All three were flagged ambiguous in advance. Exact raw set agreement was 491/512 and 510/512. These comparisons localize sampled onset, with possible additional wins between the infimum and U.

## H4 · Propagation and matching

| Predicted upper side | Maximum | Sigmoid and feature | Scores | Boxes | Ordered kept IDs | Kept FP32 records | GT .50 / .75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| s, 512 paths | 512 | 432 | 82 | 432 | 0 | 30 | 0 / 0 |
| m, 512 paths | 512 | 471 | 53 | 471 | 0 | 22 | 0 / 0 |

Counts measure any change from Mask. For m Zero 003716, the maximum moved by 7.0572 × 10⁻⁵ while the gate stayed identical. At .10 the maximum changed on 870/1,024 paths and no GT assignment changed. The additional .55 point exposed GT effects on both models. A refinement sample also caught a gain on s Empty 005619 at .325, GT 80 at location 32617. Adaptive observations are excluded from the fixed-point risk analysis.

| Model / fill | t | GT .50 losses / gains / switches | GT .75 losses / gains / switches | ΔFP .50 / .75 |
|---|---:|---:|---:|---:|
| s Empty | .55 | 5 / 5 / 63 | 5 / 8 / 28 | +4 / +1 |
| s Empty | 1 | 12 / 6 / 92 | 14 / 11 / 47 | −27 / −31 |
| m Empty | .55 | 2 / 1 / 30 | 3 / 1 / 21 | −16 / −16 |
| m Empty | 1 | 15 / 3 / 88 | 13 / 4 / 60 | −36 / −41 |
| s Zero | .55 | 0 / 0 / 3 | 0 / 0 / 3 | 0 / 0 |
| s Zero | 1 | 0 / 1 / 5 | 0 / 0 / 3 | +1 / +2 |
| m Zero | .55 | 0 / 0 / 1 | 0 / 0 / 1 | +1 / +1 |
| m Zero | 1 | 0 / 0 / 8 | 0 / 0 / 6 | 0 / 0 |

Mask matched 146/84 and 154/104 of 175 eligible annotations at .50/.75. At .50 Empty endpoint losses clustered on nine s and ten m images. Each .55 and endpoint arm had zero byte-identical matched reference records despite many common hits. All six labels competed by first argmax, inclusive FP32 .15, stable class-aware .45 NMS, restoration and clipping, with single-use difficult ignores and maxDets 100 per class.

Among 50 fixed-point .50 loss or gain events, swapping scores alone reproduced 46 exact transitions, boxes alone two, either swap one, and neither alone one. For s Empty 007944 at .55, GT 148 moved from 32809 to 32791 under the box swap and became a miss under joint change. For 005194 the box swap recovered GT 71 at 32901 at both .55 and 1. Such hybrids isolate decoder inputs. They cannot assign the event to one attention slot.

[All 21,504 treatments](results/boundary/voc/decisions.csv) · [Stage counts, GT and paired intervals](results/boundary/voc/summary/propagation.csv)

## Does the reference predict image risk?

The binary outcome is any .50 hit loss or gain. Switches alone are excluded. Pooled AP uses 3,072 fixed observations per model. s had 26 event observations on 17 images and m had 16 on 13 images.

| Ranking | s AP | m AP |
|---|---:|---:|
| Projected gate-shift proxy | .07585 | .07353 |
| Count of predicted wins | .02358 | .01499 |
| Maximum predicted excess | .08336 | .05116 |
| Decoder margin | .02113 | .02170 |
| Empty indicator | .01598 | .01042 |
| t | .02900 | .02356 |
| t then Empty | .04803 | .04517 |
| Eligible GT count (oracle) | .06043 | .07861 |
| Mask TP count (oracle) | .05629 | .08261 |

The proxy failed the joint gain criterion. Against excess its paired AP difference was −.00751 [−.05439,.04000] on s and +.02236 [−.03399,.14154] on m. Against t then Empty the differences were +.02782 [.00907,.08527] and +.02836 [−.00513,.15425]. The lower bound versus decoder margin also crossed zero on m.

| Fixed direction and strength | Events / 256 | Prevalence | Proxy AP | AP on 121 target images |
|---|---:|---:|---:|---:|
| s Empty .55 | 10 | .03906 | .07016 | .16468 |
| s Empty 1 | 15 | .05859 | .08888 | .21254 |
| s Zero 1 | 1 | .00391 | .02222 | .04545 |
| m Empty .55 | 3 | .01172 | .14272 | .38628 |
| m Empty 1 | 13 | .05078 | .08505 | .18327 |

The other 19 cells had zero events and undefined AP. Within an identical direction and t the simple intervention baselines tie at prevalence. The equal-cell AP gain over prevalence was .02656 [.01233,.09135] on s (6,357 valid draws) and .08263 [.00415,.43605] on m (9,500 valid draws). This exploratory within-cell signal is fragile. The s Zero cell has one event. Resamples missing an entire event class were excluded per protocol.

The 135 images without eligible targets account for 1,620 structural negatives per model. Their FP counts still changed on 52 s and 35 m observations. Restricting to eligible images raised pooled prevalence to .01791/.01102 and AP to .17517/.16157. Among images with one versus multiple eligible targets, event counts were 14/1,140 versus 12/312 on s and 6/1,140 versus 10/312 on m. Images with zero Mask TP contributed 12 s and three m event observations, all gains. The evidence supports some ranking within intervention cells, with insufficient evidence of an advantage over all simpler rules or of an effect independent of object support.

[All risk baselines, same-direction, same-t and joint cells, support strata](results/boundary/voc/summary/risk.csv). Groups gt_2 and tp50_2 collect two or more. Count strata are descriptive point estimates. All reported intervals use 10,000 paired image bootstrap draws, PCG64 seed 20261227, percentile 95%, retaining directions, points and models. Undefined ratios stay undefined.

## Post hoc checks

The fixed grid contains 24 model × direction × t cells. Fifteen have only one observed outcome. In the nine with both outcomes, the image-specific forecast still got **2,304/2,304** right. These are repeated observations on 256 images. Selecting mixed cells uses the outcomes.

A stronger baseline can use observed crossings on **other VOC images**. Assign zero-based sample position modulo five, keep images together, and take the median of (L+U)/2 on the other four folds separately for each model and direction. Predict change for t strictly above that median. Pool all six fixed points and both directions within each model.

| Model | TP | FN | TN | FP | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| s | 1,792 | 232 | 1,048 | 0 | 94.27% |
| m | 2,516 | 106 | 406 | 44 | 93.09% |

This comparison measures the remaining image-specific information after adapting to the new checkpoint and direction. H2 used the prespecified development medians. The VOC median has access to treatment data and serves as a descriptive control.

Of the 50 fixed-point .50 transitions, **34 losses** involved **14 images and 22 distinct GT** across checkpoints and strengths. Swapping scores alone reproduced 33 losses, including one also reproduced by the box swap. Only the joint change reproduced the remaining loss. The score swap reruns argmax, thresholding, ranking, suppression and assignment. It cannot identify threshold crossing alone as the cause. The small number of independent images limits inference about GT risk.

[Recompute from public ledgers](tools/study_review.py) · [Image order](results/boundary/sample.csv)

## Collection and verification

Scientific freeze `99f31cb`, pre-inference telemetry correction `9bd890d`. The first Pod spent 131 s including image staging and terminated at the driver query before graph initialization. voc02 succeeded with zero restarts. The collection host recorded the Mask seal, independent receipt and admission file creation at 04:42:25, 04:42:30 and 04:42:31 UTC. The independent host clock read about 19 s ahead. It recomputed the hash and confirmed the admission file was absent before sending its receipt. Every ordinary/tapped pair matched all 84 FP32 planes. CUDA placement counts were 249/249 and 295/295.

The 8-image projection was 5,896 s. The collector ran for 5,893.22 s, including 2.01 s initialization, 35.04/50.48 s ordinary/tapped Mask calls and 1,503.19/2,198.26 s ordinary/tapped admission calls. Session times include synchronous transfers. The residual includes preprocessing, checks, reductions, persistence and receipt time. Across 512 references one tapped Mask averaged 98.6 ms before forecast reductions. Ordinary Mask averaged 68.4 ms and Repeat 69.8 ms in this fixed order. The comparison carries order and model effects. Total Pod time including the unsuccessful launch was 6,027 s (1.67 T4 h). Sampled VRAM was 4,287 MiB, peak RSS 21.37 GiB, raw ledgers 394,917,180 bytes. The 44,032 calls include both reference paths and every control, side, fixed point and refinement.

[Replay](tools/boundary_replay.py) verified the adaptive schedule, NMS parity and assignments in 107 s including disk reads. [Independent checks](tools/boundary_verify.py) rebuilt every text input, compared all matches and FP counts with COCOeval at both IoUs, and enumerated site differences. [Statistics](tools/boundary_stats.py) took 53 s. Private inputs, logs, features and raw tensors remain outside Git.

Run from the repository root in the [study environment](REPRODUCE.md#padding-and-batch-study-environment). Suffixes 50/75 refer to IoU. Event strings use annotation:old_location>new_location with −1 for a miss. The four-block lists are ordered 12/15/18/21. In decisions.csv, parent and kept compare first suppressor maps and ordered surviving IDs. records compares kept FP32 bytes by location, restored compares surviving location sequences after clipping, tp counts Mask hits, and fp is the signed change from Mask. The archive retains dense Mask planes and the union of locations passing either threshold for admissions. Full-plane parity and upstream equalities rely on collection-time checks.

```bash
export PYTHONPATH=.:model:model/native:tools OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/boundary_stats.py results/boundary/voc "$NEW_SUMMARY"
diff -qr results/boundary/voc/summary "$NEW_SUMMARY"
```

With sealed private inputs and ledgers use a new replay directory.

```bash
g++ -shared -fPIC -O3 -ffp-contract=off -std=c++17 model/native/val_nms.cpp -o val_nms.so
python tools/boundary_replay.py "$INPUTS" "$RUN" "$REPLAY"
python tools/boundary_verify.py "$INPUTS" "$RUN" "$REPLAY/sites.csv"
for f in brackets decisions sites; do cmp "$REPLAY/$f.csv" "results/boundary/voc/$f.csv"; done
```
