# Why does encoded blank padding lose so many matches?

**The main failure at 0.15 is a drop in active scores. Lowering the cutoff recovers many objects through different candidates.** At 0.001 the remaining losses involve classification, suppression, ordering and box geometry as well. This CPU analysis uses the [v1.18 archive](INVARIANCE.md) and is post hoc. It identifies decoder effects. The [four-mask experiment](#proposed-four-mask-test) to identify the responsible attention block has not run.

## Follow the same object

For each of 15,585 eligible annotations we joined `(image, category, annotation, GT IoU)` across Mask and Empty at both cutoffs. We retained the raw location index or −1 for a miss. The winner is chosen among the same five active classes before class-aware NMS at 0.45. COCOeval uses the original image coordinates, all areas, ignore and crowd handling, and maxDets 100 per category. All existing matches within a configuration kept their locations when the cutoff fell. That nesting is a checked property of these [tracks](results/empty/tracks.csv).

| GT IoU | Lost at 0.15 | Recovered at same / different location | Still lost | Newly lost relative to Mask | Lost / gained at 0.001 |
|---|---:|---:|---:|---:|---:|
| 0.50 | 5,273 | 909 / 4,124 | 240 | 1,437 | 1,677 / 273 |
| 0.75 | 4,302 | 625 / 2,784 | 893 | 1,030 | 1,923 / 602 |

At 0.50, **5,033 of 5,273** losses recovered (95.45%). A new relative loss means both configurations originally missed, then only Mask detected the object. No high-cutoff Empty match disappeared. The denominator grew from 9,443 to 13,903 Mask hits. Among 12,226 hits common to both at 0.001, 9,473 used different locations. The [class breakdown](results/empty/flows.csv) shows that people contributed 4,482 original losses, 216 persistent losses and 1,040 new ones.

Lowering the cutoff has a cost. Empty FP at IoU 0.50 rose from 2,607 to 129,158 and Mask FP from 6,405 to 226,233. At 0.001 [AP](results/invariance/ap.csv) still differed by 8.91 points (Mask 28.883 and Empty 19.975). These are separate operating points. Neither the recovered count nor this low floor establishes equivalent accuracy.

## Where did the reference candidate fail?

For a lost GT we examined its matching Mask location under Empty. We checked the winning label first, then the inclusive FP32 cutoff, suppression parent, clipping, per-category cap, overlap with the target and GT assignment. These first-failure counts are exclusive. A class change can coexist with a score drop and a worse box.

| IoU / cutoff | Wrong label | Below cutoff | Suppressed | Cap | Localization | GT competition |
|---|---:|---:|---:|---:|---:|---:|
| 0.50 / 0.15 | 30 | 5,214 | 25 | 0 | 4 | 0 |
| 0.50 / 0.001 | 195 | 1,070 | 337 | 4 | 70 | 1 |
| 0.75 / 0.15 | 27 | 4,138 | 111 | 0 | 26 | 0 |
| 0.75 / 0.001 | 109 | 548 | 1,010 | 3 | 253 | 0 |

No location first failed at clipping. At 0.50 / 0.15 the [original locations](results/empty/losses.csv) had median winning scores 0.45269 under Mask and 0.02128 under Empty. **4,880** retained the right label and sufficient overlap but scored below 0.15. Across all 5,273, including those that failed earlier, 346 boxes fell below 0.50 IoU. At 0.001, 810 of 1,677 had insufficient overlap, far more than the 70 reaching the localization check. Only winning scores and labels were archived. A flip tells us which class won, without revealing the previous class's new score or the runner-up gap.

### Why did the location change?

Of the 4,124 [recoveries at a different location](results/empty/recovery.csv) at IoU 0.50, the original location under Empty at 0.001 was suppressed in 3,791 cases. In **3,655**, the suppressor itself matched that very GT. The other first failures were 296 below cutoff, 23 wrong labels, 12 insufficient overlaps and two surviving duplicates without the match. This is why a changed NMS parent need not mean a lost object.

Two people on image `508917` illustrate the distinction.

- Annotation `209133` matched location `29124` with Mask score 0.7651. Empty lowered it to 0.1015 at IoU 0.9183. At 0.001, location `29205` scored 0.1401, suppressed the old location and matched the person at IoU 0.9275.
- Annotation `255285` stayed lost. Location `29138` fell from 0.1633 to 0.01165 but still had IoU 0.5317. Location `29218` scored 0.01345 and suppressed it. Bypassing NMS restored the original location. Substituting Mask ranking alone restored the person at a third location, `14115`.

## Which decoder inputs can reproduce a loss?

The [replay](tools/empty_replay.py) swaps one input across **all locations of the image**, reruns the downstream decoder and checks the same annotation. In [losses.csv](results/empty/losses.csv), a `loc_` bit of 0 selects Mask, 1 selects Empty. Bit order is cutoff membership, winning label, ranking score, box used for NMS and box used for restoration and matching. Order affects both NMS and COCO evaluation. Identity follows location even when its label changes. Score swaps use the maximum across active classes, potentially paired with a label from the other execution. These synthetic inputs test decoder sufficiency, not realizable network outputs.

Each cell gives **loss reproduced / match restored**. The first starts at Mask and swaps in the listed Empty input. The second starts at Empty and swaps in the corresponding Mask input. A restoration can use a different location. Rows overlap and cannot be added.

| Swapped input | 0.50 / 0.15 (5,273) | 0.50 / 0.001 (1,677) | 0.75 / 0.001 (1,923) |
|---|---:|---:|---:|
| Cutoff membership | 5,228 / 5,004 | 1,054 / 820 | 485 / 170 |
| Winning class | 18 / 6 | 138 / 109 | 88 / 56 |
| Ranking score | 61 / 24 | 152 / 193 | 525 / 425 |
| NMS geometry | 55 / 1 | 224 / 126 | 151 / 105 |
| Final geometry | 346 / 16 | 684 / 295 | 1,297 / 965 |
| Membership and ranking together | 5,250 / 5,018 | 1,114 / 970 | 857 / 570 |

Both directions of the joint score swap worked for **5,004** of the 5,273 high-cutoff losses, but for only 707 of the 1,677 low-cutoff losses. At strict IoU and low cutoff, final geometry alone restored 965 matches. For the [240 persistent primary losses](results/empty/swaps.csv), 138 first failed at NMS at 0.001. Disabling NMS while retaining order and maxDets restored 115 of the 240. Across all 1,677 low-cutoff losses it restored 283, only 180 of which had first failed at NMS. A different candidate can be responsible for a recovery. This targeted replay says nothing about net FP or AP after disabling NMS.

## What might the blank do upstream?

The [YOLO-World authors' V2.1 note](https://github.com/AILab-CVC/YOLO-World/blob/master/docs/update_20250123.md) describes training with spaces to reach 80 rows. They propose a background representation in text-to-image fusion and describe masking padded entries in the **classification loss** in V2.1. That training change differs from masking inference-time attention maxima. [Ultralytics' background-class example](https://docs.ultralytics.com/models/yolo-world/#usage-examples) appends a class and describes scenario-dependent results. This study uses an exported YOLOv8s-worldv2 checkpoint, 75 identical unused rows, and excludes all spare classes before argmax. It cannot establish the training history of this checkpoint or test a background label competing at inference.

Our encoder mapped a space and empty text to the same nonzero row. For visual vector `v`, projection `A x + b` and blank `e`, the local margin is `v·A e − max_j v·A x_j` because the common bias cancels. The blank need not lie in the active hull. Repeating one projected row 75 times does not multiply a maximum. A win can change the sigmoid gate and the features seen by the next block. This mechanism can change active class scores even when the blank cannot receive a detection. It does not predict the direction of a particular score change.

| D64, Block 12 | Strict wins per image | Peak spare margin | Largest absolute gate change |
|---|---:|---:|---:|
| Zero | 641–6,552 | 0.243–1.358 | 0.0072–0.0269 |
| Empty | 6,797–11,068 | 12.285–14.549 | 0.3487–0.4077 |

Both wins and peak margin separate these fills perfectly. No between-fill comparison can identify an independent margin effect here. On [D64](results/invariance/probes.csv) the active logits at block 12 agreed. At block 18, the median Empty peak local margin was 0.160, yet the median maximum absolute active-logit change from Mask was 70.87. They measure different things. Downstream comparisons include inherited changes. The present endpoints cannot tell how much block 12 alone caused.

### Risk within Empty

The [exposure table](results/empty/exposure.csv) includes all 64 images, 113 eligible GT and 85 Mask hits at 0.15 / 0.50. Empty lost 40 hits across 15 images. Zero lost none. Twenty-two images had no eligible GT, and four more had no reference hits. We left their conditional risk undefined. Among the other 38, we used image loss count divided by reference TP and centered both outcome and predictor within exact `(eligible GT, reference TP)` strata. Only 31 images had a comparable peer. Each image has equal weight.

The within-stratum correlations were 0.325 for wins and 0.435 for peak margin. After additionally removing the other predictor's linear association from both variables they were 0.158 and 0.342 respectively. Omitting one image and refitting gave ranges −0.030 to 0.273 and 0.178 to 0.508. These [descriptive sensitivity checks](results/empty/risk.csv) are not confidence intervals. Few images, class mix, object difficulty and selection of the block after viewing outcomes preclude an independent or predictive claim. Zero has no outcome variation for this analysis.

## Two corrections to the original reading

**Width.** Of the [128 flips](results/invariance/width.csv), one crossed into the candidate set when the cutoff was lowered. On [image 456559](results/empty/width.csv), location `32385` scored 0.001183033 for person under Mask and 0.0011831522 for cup under dynamic W=5. Both qualified at 0.001, neither at 0.15. Each run had 100 candidates and 18 survivors. Mask suppressed this candidate under person `32499`, dynamic width under cup `32457`. The candidate identities and parents differed even though the final ordered survivor IDs agreed. This image exceeded the numerical envelope. It is separate from the six within-tolerance flips and from the fixed-width hull prediction.

**Timing.** Rotating the starting configuration balanced positions but preserved cyclic adjacency within each image. [Mask ran immediately after Exact](results/empty/timing.csv) 4,166 times (median 42.498 ms) and first after image upload 834 times (35.996 ms). It never followed a different within-image predecessor. Repeat ran after Zero or first. The pooled 42.242 versus 36.370 ms cannot estimate a causal cost of masking. Image, position, predecessor and switching from a different graph are confounded. A separate timed test should balance all directed predecessors and first positions on matched images with warm-ups, repeated rounds and identical synchronization. This replay does not attribute the gap to a kernel.

## Proposed four-mask test

**Approved December 27, 2026 for D64 only.** Keep the exact B text tensor (five active embeddings followed by 75 encoded blanks), image, width, class filter and independent graph fixed. Only four `keep` inputs vary. Bit order is 12, 15, 18, 21. This is a two-factor experiment, block 12 versus the other three as a group. It cannot distinguish 15 from 18 or 21.

| Mask | Question |
|---|---|
| `0000` | Does masking every blank reproduce archived Mask active bytes with a different spare embedding? |
| `1000` | Is admitting blanks at block 12 alone sufficient for the loss? |
| `0111` | Does masking only block 12 recover the match despite admission downstream? |
| `1111` | Does full admission reproduce archived Empty? |

1. Freeze code and criteria before collection. Use the same T4 configuration and B manifest. Start with D64 including empty images. Reuse the archived blank tensor and verify source, input, text, provider and payload digests. Log a private device identity. Use a fresh output directory.
2. Run both endpoints on the shared graph with **the same blank tensor**. Require full 84-plane byte parity with the independent graph for each corresponding feed and with archived Empty at `1111`. For `0000` compare the nine active planes with archived masked zeros, since spare class scores may differ. Compare ordered candidates, parents, survivors, restored detections, GT locations and per-image FP at both cutoffs and IoUs. Require D64's 40 primary losses, 39 recovered and 13 new relative losses. Run the four ordinary settings and all four parity-checked probes. Balance ordinary order over `ABDC, BCAD, CDBA, DACB` with A–D in table order. This is a mechanism test, not a latency test.
3. For each annotation store all four locations and hit indicators `Y`. For endpoint losses (`Y0000=1, Y1111=0`) test two separate claims. Block 12 alone suffices for loss iff `Y1000=0`. Masking only block 12 rescues the hit iff `Y0111=1`. Report each fraction and all four joint counts below. One valid exception rejects the corresponding universal claim. Also count gains, intermediate-only changes, location substitutions, FP and AP over all images. Analyze persistent and new low-cutoff losses separately.
4. Report the signed interaction `Y1111 − Y1000 − Y0111 + Y0000` per GT, including both signs. Test continuous contrasts at the same Mask location for all active scores and box coordinates before decoding. Repeat the decoder swaps for changing edges. Check block 12 logits on matched toggles and downstream propagation at fixed masks. Preserve strict byte, tolerance and decision checks separately under the [original limits](V1_18_PROTOCOL.md#prediction-and-failure-rules). A binary contrast alone can arise from a threshold.
5. Stop expansion on the first mismatch and rerun twice with parity-checked probes. A broken same-feed bridge, missing data or unexplained nondeterminism blocks attribution. A reproducible changed active output under a different masked fill is a scientific finding. Localize it and report its discrepancy from the historical baseline before interpreting any four-arm contrasts. Do not drop counterexamples or change the denominator.

| Y1000 | Y0111 | Block 12 sufficient | Masking 12 rescues | Loss pattern | Interaction |
|---:|---:|---|---|---|---:|
| 0 | 0 | Yes | No | Either factor alone | +1 |
| 0 | 1 | Yes | Yes | Block 12 only | 0 |
| 1 | 0 | No | No | Other three together suffice without 12 | 0 |
| 1 | 1 | No | Yes | Joint admission required | −1 |

**Tracking.** Archive all nine active FP32 planes before compression for every location, image and arm. At each IoU follow the original Mask match and the low-cutoff Empty replacement under each arm at both cutoffs. Verify the historical 35 primary replacements, including 34 where the replacement suppressed the original. Preserve the exception. Report class scores in channel order, winner, raw box, GT IoU, stable ranks, NMS parent and assigned GT. Check GT recovery, return to the original location, exact winning class/score/box bytes there and full nine-plane equality separately. Track the score gap and overlap between the two candidates even when one fails the cutoff. Parent takeover requires both suppression by that location and its match to the target. No extra detector conditions.

**Budget.** D64 uses 256 ordinary calls, 128 shared checks and 256 probes, 640 calls in total. The [previous D64 and full-run measurements](INVARIANCE.md#cost-and-replay) suggest **2–5 minutes on the T4 host, 1–4 minutes CPU and under 1 GiB of new compact records** with streamed probes. This is the minimum proposed collection. It tests mechanism on known inputs and has only one persistent primary loss. A separately approved extension to 5,000 would add 19,744 ordinary calls, checking both archived endpoints per image and keeping probes on D64. At 36–42 ms the extra bound detector time alone is 12–14 minutes. Allow 30–50 additional host minutes, 5–15 CPU minutes for standard scoring and 14–18 GiB total scratch. Extra decoder swaps, queueing, setup and discrepancy investigation are separate. Re-estimate after D64.

## Reproduce without a GPU

The CPU replay on December 27, 2026 verified the B seal, private identity, all 5,000 payload digests, the original manifest and decoder. It recomputed all four Mask/Empty endpoint ledgers from dense winners and compared GT locations and per-image FP exactly at both IoUs. The first pass took 255 s. A second pass (51 s) checked NumPy NMS against the compiled implementation on low-cutoff Empty recovery images. Both share restoration and COCOeval with v1.18. This independently checks the joins and decoder effects, not the detector or COCOeval implementation.

Use the original [v1.18 environment](V1_18_PROTOCOL.md#collection-and-sealed-replay), with absolute paths to the input directory, v1.16 archive and v1.18 run. Mount them read-only. Use fresh separate directories for supplemental CPU results and published tables. No model inference is needed.

```bash
CODE="$PWD"
export PYTHONPATH="$CODE/model:$CODE/model/native:$CODE/tools"
export PROMPTS=80 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
EVIDENCE="$CODE/results/invariance/evidence.json"
(cd "$INPUTS" && python "$CODE/tools/empty_replay.py" "$RUN" "$ARCHIVE" "$REPLAY" "$EVIDENCE")
(cd "$INPUTS" && python "$CODE/tools/empty_recovery.py" "$RUN" "$ARCHIVE" "$REPLAY" "$EVIDENCE")
python tools/empty_report.py "$RUN" "$REPLAY" "$OUT"
diff -qr results/empty "$OUT"
python -m unittest test_empty
```
