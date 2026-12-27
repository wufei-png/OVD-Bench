# v1.17 · Why two 26s scores drifted

**The dominant difference is already present at the visual input to the
stride-16 classification branch.** Replacing only that input in the native
projection explains the sign and most of the logit change for all 240
location/class pairs examined. The evidence is consistent with FP32
execution differences, not a class mapping, text fusion or sigmoid error.
It does not identify a particular upstream kernel or prove equivalence.

This closes the numerical investigation. Both [D64](V1_17_D64.md) and the
[independent holdout](V1_17_HOLDOUT.md) remain rejected under their original
rules. There was no new gate, parameter search, timing or full collection.

## Three fixed locations

Use K=80, one-to-one head. These are the two failing images and the largest
passing K=80 score difference in the holdout, not a prevalence sample.
All peaks lie in [25600,32000), the 80 × 80 map. Indices are zero-based;
ranks below are one-based. Differences are CUDA minus native.

| Image | Class / anchor | Row, column | Native → CUDA | Score change | Channels > 1e-4 and direction |
|---|---|---|---|---:|---|
| 323496 | tennis racket / 26751 | 14, 31 | .54354858 → .54382920 | +.000280619 | 14 up |
| 301421 | keyboard / 29384 | 47, 24 | .31518838 → .31506383 | −.000124544 | 3 down |
| 211674 | person / 27872 | 28, 32 | .13159376 → .13150162 | −.000092149 | 4 down |

The last column uses **probabilities** above 1e-4 on either side, not
differences above 1e-4. Only one channel at each failing location exceeds
the error limit. At the three locations respectively, all 80 pre-sigmoid
logits rose, fell and fell. This is a shared shift, not a constant offset.

## Where the change enters

The pinned BN contrastive head uses a BN-transformed visual vector, not
an L2-normalized image embedding. The probe's last classification Conv
already incorporates that BN. We read both inputs of its stride-16 Einsum,
the neck tensor feeding the five classification convolutions, the RepRTA
residual output and the actual input to sigmoid. Both paths use the same
pre-RepRTA rows. The exported scale parameter and bias match the checkpoint.

For a normalized text matrix T and visual vector V, reconstruct logits as
`exp(0.98193359375) * T @ V - 15.34375` in FP64. Start with native V and T.
Use the following ordered substitutions, **not** independent percentages:

1. Feed the CUDA neck map through native one-to-one cv3 and cv4.norm. This
   keeps native projection, BN and text while replacing the visual input.
2. Substitute the captured CUDA visual vector at the same location. The
   residual includes projection execution and its BN folding.
3. Substitute the actual normalized CUDA text matrix after RepRTA and the
   contrastive head's normalization. This includes the interaction term.
4. Add the difference of the two observed-minus-reconstructed logit residuals
   (dot, scale, bias and rounding). The four signed terms sum to the observed
   logit delta. Reapply sigmoid independently to each observed logit.

| Image | Visual input | Projection | Text | Arithmetic | Observed Δlogit | Native sigmoid slope |
|---|---:|---:|---:|---:|---:|---:|
| 323496 | +1138.81 | −8.18 | −3.49 | +3.91 | +1131.06 | .2481 |
| 301421 | −578.63 | +2.36 | +1.81 | −2.50 | −576.97 | .2158 |
| 211674 | −808.87 | +0.68 | +0.17 | +1.21 | −806.81 | .1143 |

Logit columns are in millionths. Across all 240 pairs the absolute input
term is at least 425 millionths; projection, text and arithmetic terms stay
below 15, 8 and 6 millionths respectively. The actual RepRTA and normalized
text element differences are at most 8.95e-8 and 1.38e-7. FP64 logit and
sigmoid reconstructions differ from their respective observations by at most
4.29e-6 and 7.58e-8. The passing control has **larger** absolute logit drift
than the keyboard but lower sigmoid sensitivity. The racket is close to
the maximum slope of .25. Sigmoid attenuates rather than amplifies the
absolute logit error.

[Peaks and tensor hashes](results/score_trace/peaks.csv) ·
[All 240 channels](results/score_trace/channels.csv) ·
[Head parameters](results/score_trace/head.json)

## Detection impact

[COCOeval records](results/score_trace/matches.json) use restored and clipped
boxes, sorted category IDs, all-area maxDets=100 per category, and the actual
ranked order at both floors. The owner arrays follow .50:.05:.95. For these
detections the rank and TP/FP outcome agree between paths:

* Racket, rank 6: GT 660040, IoU .85036040 vs .85036003. Rank 3 takes that
  GT through .80; rank 6 is a **true positive at .85 only** on both paths.
  The .50/.75 checks alone would miss this distinction.
* Keyboard, rank 10: IoU about .80835 with GT 1117164. Rank 2 takes the GT
  through .80; rank 10 remains unmatched at every evaluated IoU.
* Person, rank 20: below .15, present at .001, best IoU .32443, unmatched.

Unchanged statuses here do not establish unchanged global score order, AP
or behavior at other cutoffs. The [endpoint proposal](V1_17_ENDPOINTS.md)
does not use this diagnostic to relax a native parity claim.

## Reproduction

2026-12-27, same exclusive L4, CPU PyTorch 2.10.0 with four threads, ORT
1.20.2 CUDA HEURISTIC, TF32 disabled by process and provider. Fourteen
monitor samples, largest gap 1.454 s, no observed overlap or restart.
The device was released. Original seal and model/input digests were
cross-checked. The diagnostic seal SHA-256 was
`0b73eef7524ac0a63e56d0ed65fe181743e1f1855141b9da26706f8adf246049`.
The staged trace script SHA-256 was
`87680bd0dce86240b08b2671b1586191aeee127ec138fa501c39643efe83289d`.

Only 323496 had archived dense arrays; the other two had case summaries
and rank hashes. Per image: one native forward, one unmodified probe and
one tapped probe, plus native head-only replay. Original probe rankings
matched the archived production hashes and native-vs-probe peak indices
and errors reproduced exactly. Adding taps changed neither dense nor
ranked values. Both paths reproduced the saved 323496 arrays exactly.
For the other images these checks do not certify every historical dense
value. No new production-graph run was needed.

Use the original study paths with the three images, checkpoint, probe,
K=80 features, manifest, annotations, deployment cases.csv and private
first-yoloe26-score.npz. The second command is offline and requires only
the trace directory, manifest, cases and annotations.

    python model/native/score_trace.py
    python model/native/score_review.py trace results/score_trace

## Revision map

Only the unpublished study branch was rewritten. Original identifiers
below are provenance, **not** revisions required for checkout. The first
two trees differ only by a host label in V1_17_DRIFT.md. The last two
trees are identical to the originals. Frozen code, inputs, result tables
and private SHA-256 manifests are unchanged. The original commits are
retained in a private bundle outside the published history.

| Original identifier | Public revision |
|---|---|
| d53fe4bdbe296d103065fd0be0003a26aa5e5917 | 4f871167a8787a09d7ca93348fd17a83d825ea04 |
| 61e1c9516c675144f1c1ae69fbcafd89a65c03b0 | d8ddb2c8da375869c48008e8baea99699574a2a3 |
| be32a9e7aa7c7b90accea381c34f472bd5e9f52a | dc14fd5e8a77e8faa6f0032fab47996f5f2c423d |
| 4108c8d6bc705b121247dc6304a363b0b3fe4797 | 126a52d0a583b4cfb1efcd32fb8d9af5cee57257 |
