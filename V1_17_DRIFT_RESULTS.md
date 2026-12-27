# v1.17 · v8s drift on L4

**The [dense parity failure](V1_17_D64.md) stands.** Neither a wrong adapter
nor CUDA alone explains it. Folding and execution both matter. In this
failure-enriched diagnostic, decisions survived at both floors, not every
ordering. This is not a full-set AP, latency or equivalence result.

## Native CPU vs production CUDA

[Per-image contrasts](results/generations/drift/contrasts.csv), K=80, padded
xywh maximum absolute differences in px. Count a location once per image if
either side's maximum probability reaches the floor. Final counts are before
restoration. The same dense outputs are reused at both floors.

| Sample | Floor | Dense max | Union count | Union max | Final count | Final max |
|---|---:|---:|---:|---:|---:|---:|
| 21 rejected | .001 | .111359 | 11,466 | .006409 | 2,104 | .004166 |
| 5 controls | .001 | .047485 | 2,833 | .005615 | 498 | .001953 |
| 21 rejected | .15 | .111359 | 767 | .001099 | 105 | .000671 |
| 5 controls | .15 | .047485 | 136 | .000488 | 26 | .000427 |

Across 873,600 locations, 30 exceeded .05 px; none entered either union.
Maximum absolute class probability error was 3.034e-5 (rounded up), including
all planes in the union. Matched final score errors were below 7.86e-6 at
.001 and 4.18e-6 at .15. Union membership, winner classes and final
(location, class) sets were identical. The worst dense, .001 union and .001
final errors occurred on **different** images: 207306, 546626 and 356428.

* 41488, archived **K=1 person**: .063720703125 dense, .000671386719 for
  21 union locations and .000122070313 for 3 final detections at .001.
  No person GT; all three were FP. Empty at .15. **K=80**: same dense
  maximum, .00146484375 for 376 locations and .0010986328125 for 79 finals
  at .001. The K=1 union maximum is not the K=80 maximum.
* At .001 image 138550 changed order at ranks 115–116 (anchors 27680 and
  9481); image 356428 at 231–232 and 292–293 (one-based). Each pair had
  different classes and slightly unequal native scores but tied CUDA scores.
  Stable sorting then preferred the lower anchor. No reorder at .15.
* Across 142 nonignored GT (111 rejected-group, 31 control-group), no loss,
  gain, reassignment or change in FP identity at either IoU. At .001,
  TP/FP were 107/2477 at .50 and 64/2520 at .75; at .15, 74/57 and 52/79.
  COCOeval excludes ignored detections and applies maxDets=100 per image
  and category after clipping, so totals need not equal raw NMS counts.
  Global score ordering and AP across other IoUs are not established.

## What changed

[Parameter audit](results/generations/drift/parameters.csv): the production
graph already contains **zero BatchNormalization nodes**. A separate opset
17 export without constant folding exposes 60, all traced by tensor edge to
Conv, including three cv3 outputs feeding cv4 norms. The 64 Conv nodes match
by name and attributes. Unfolded Conv and BN initializer values match the
loaded checkpoint and BN epsilons match at FP32 precision. Four unpaired
Conv layers match exactly, including bias-free DFL.

For all 60 folded layers, both weight and bias differ between PyTorch
`fuse_conv_bn_eval` and the actual ONNX initializers: 2,612,480 weight values
(max 9.537e-7) and 2,925 biases (max 1.908e-6). Against the independent FP64
formula with scale = gamma / sqrt(variance + eps), weight × scale and
(bias − mean) × scale + beta, both weight maxima are below 2.255e-6 and
both bias maxima below 1.174e-6. This is consistent with rounding, not
proof of a particular instruction. No text embeddings were fused.

| K=80 contrast | Dense max px | Images > .05 | .001 union max px |
|---|---:|---:|---:|
| Native → mask-free adapter | 0 | 0 | 0 |
| Adapter → Torch folded | .161896 | 11 | .007324 |
| Torch folded → same modules with exported parameters (bridge) | .042542 | 0 | .005798 |
| Adapter → bridge | .204437 | 11 | .006531 |
| Adapter → unfolded ORT CPU, optimizations off | .250336 | 12 | .008148 |
| Unfolded → production graph, ORT CPU optimizations off | .179825 | 10 | .004944 |
| Bridge → production ORT CPU optimizations off | .046570 | 0 | .006470 |
| Production ORT CPU optimizations off → default | .121201 | 2 | .003952 |
| Native → production ORT CPU default | .136139 | 12 | .005615 |
| Production ORT CPU default → CUDA | .101929 | 4 | .008606 |
| Bridge → CUDA | .133545 | 12 | .007416 |
| Native → CUDA | .111359 | 21 | .006409 |

The adapter alone reproduces native outputs. Folding alone in Torch can
exceed the limit. Transplanting the production parameters changes that
result again, without changing the execution engine. An unfolded export
can also drift: moving from Torch to ORT changes graph representation
**and** kernels. Disabling ORT graph optimization does not undo export-time
folding. Provider differences include provider-specific optimization.
These maxima cannot be added or used to assign percentages of blame.

At the original failing heights, the same stages have different effects:

| Image / anchor | Native | Torch folded | Bridge | Unfolded CPU off | Folded CPU off | CPU default | CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 41488 / 30786 | 71.920654 | 71.896057 | 71.888733 | 71.936035 | 71.898132 | 71.855347 | 71.856934 |
| 207306 / 26562 | 96.150650 | 96.226395 | 96.261826 | 96.179199 | 96.236084 | 96.253540 | 96.262009 |

At 207306 the bridge nearly reproduces CUDA, while at 41488 a substantial
residual remains. Together with the earlier feature and DFL replay this
supports accumulated upstream drift, not a universal single-stage fix.
All 13 contrasts preserve candidate and final sets and the audited GT/FP
identities. Do not choose a kernel, optimizer or reference to minimize error
on these cases.

## Reproduction and next decision

Run 2026-12-27, [design](V1_17_DRIFT.md) and code
`4f871167a8787a09d7ca93348fd17a83d825ea04` in the [redacted history](V1_17_SCORE_TRACE.md#revision-map).
Only a host label in the design document differs from the original revision. Private freeze SHA-256
`e7d541ae3384d29c3bd097392c1f3f4820a72a7bf6d7cec3703d3af4050950a8`
verified before and after. Same L4 UUID as D64, 23,034 MiB, driver 570.133.07,
same CUDA 12.1, cuDNN 9.1.0.70, ORT 1.20.2, Torch 2.10.0+cpu, four threads.
TF32 disabled by environment and CUDA EP, HEURISTIC search. CUDA executed
64 Conv nodes; seven CPU nodes emitted only small int64 tensors. 124 samples
over 144.5 s, largest gap 1.501 s, no observed overlap or restart. Sampling
cannot exclude shorter transients. Allocation released.

Use the original study environment with the v8s files, selected images,
`cases.csv`, `instances_val2017.json` and `first-yoloe-numeric.npz` in the
working directory. Run `python model/native/generation_drift.py` under the
original device guard and external monitor, not the formal collector.
All 27 CUDA [hashes](results/generations/drift/hashes.csv) and native-vs-CUDA
maxima reproduced D64; both archived K=1 arrays reproduced exactly. Offline
`python model/native/drift_review.py` with private raw arrays, hashes, manifest,
cases and GT regenerated the same 702 rows byte for byte.

Recommend the [separate deployment protocol](V1_17_DEPLOYMENT.md) only
if the goal is comparing deployed endpoints. For dense interchangeability,
stop here. The rules were committed before this GPU run. No holdout or
collection has run. After approval, seal the separate implementation before
testing manifest [64,128). Allow 0.25–0.75 L4 h for setup and holdout
(768 native + 768 production + 384 probe + 128 bound, plus placement;
original D64 allocation about 10 minutes). Stop on failure. If accepted,
budget 0.5–1.25 additional L4 h for 10,000 quality, 20,000 timed and 1,500
warm-up calls, plus 0.25–1 CPU h for scoring and 10–16 GiB scratch beyond
staged inputs and dependencies. Keep 10 GiB free. These are planning
allowances, not measured L4 throughput; exclude implementation, transfers,
queueing and retries.
