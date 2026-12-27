# v1.17 · Independent deployment holdout rejected

**Do not launch paired collection.** The [deployment gate](V1_17_DEPLOYMENT.md)
failed on two K=80 26s score differences **in the returned detections**.
This is distinct from the [original D64 rejection](V1_17_D64.md), which
remains unchanged. No provider, graph, tolerance, image or decoder was replaced.
There was no quality, warm-up or timed pass, and no AP or latency comparison.

## Decision evidence

Run `deploy01`, 2026-12-27, manifest indices [64,128), six conditions per
model per image. [All 768 cases](results/deployment/cases.csv) and
[128 bound checks](results/deployment/binding.csv) completed. All bound
outputs reproduced their ordinary-session hashes. Host rows matched replay
in order, including v8s GPU winner filtering and 26s ranked conversion.

| Native CPU vs CUDA | v8s | 26s |
|---|---:|---:|
| Dense box max, padded px | 0.111603 | 0.014160 |
| Absolute score max | 0.0000406504 | 0.000280619 |
| Dense rejected calls / images | 108 / 18 | 2 / 2 |
| .001 candidate-union box max, px | 0.012939 | 0.003799 |
| .001 matched final box max, px | 0.010254 | 0.003830 |
| .15 matched final box max, px | 0.002991 | 0.001404 |
| Deployment rejected calls / images | 0 / 0 | 2 / 2 |

The [verdict counters](results/deployment/holdout.json) overlap. Each of the
two 26s calls exceeded the frozen 0.0001 probability limit on the dense
planes and on matched finals at **both** floors. The same two calls account
for all three deployment failure types. These are not three independent
sets of failures.

| Image | Class (zero-based channel) | Dense location | Absolute score error | Retained .15 / .001 |
|---|---|---:|---:|---:|
| 323496 | tennis racket (38) | 26751 | 0.000280619 | 13 / 223 |
| 301421 | keyboard (66) | 29384 | 0.000124544 | 16 / 300 |

The first saved pair is rank 6 on both sides, 0.543548584 native versus
0.543829203 CUDA. Only that one dense probability exceeds the limit in this
pair. Its identity is unchanged; this is not a near-cap membership swap.
The second call also has equal dense and final maximum score errors. The
[exception index](results/deployment/first.json) identifies the private
arrays saved for the first case per failure type, not every failed case.
The first v8s dense exception is image 145620, K=1, width at anchor 32202.
It did not fail the deployment protocol.

All candidate identities and final sets matched at both floors. On K=80,
450 eligible GT per endpoint had no loss, gain or reassignment at IoU .50
or .75, and FP identities matched. Final order changed on 0 / 9 v8s images
and 1 / 19 26s images at .15 / .001. The 26s production rank 300 cleared
the inclusive cutoff on 0 / 30 K=80 images respectively; the low-floor
results are capped. These checks compare each endpoint to its own reference,
not one generation's accuracy to the other's.

## Smaller output, larger estimated return

[Accounting rules](V1_17_COLLECTION.md). These are **untimed** K=80 bound
checks at .15, paired on 64 images. Bytes per image:

| Quantity | v8s | 26s |
|---|---:|---:|
| Device model output, FP32 array size | 11,289,600 | 7,200 |
| Estimated useful return, mean | 1,486.69 | 7,200 |
| Estimated useful return, median | 1,110 | 7,200 |
| Estimated useful return, range | 32–6,668 | 7,200 |
| Final host array, mean measured nbytes | 214.38 | 272.13 |
| Actual PCIe traffic | not measured | not measured |

v8s produced 3,389 pre-NMS candidates (1–238 per image, median 39.5)
and 490 final detections. The mapped host writes plus count cost an
estimated 4 + 28C useful bytes, where C is the candidate count. The
26s endpoint reads all 300 ranked rows before filtering on the host,
returning 622 final rows across the sample. Its 7,200-byte payload does
not depend on how many rows survive. It exceeds v8s on **64/64** images:
460,800 vs 95,148 bytes total, ratio 4.84. Equality would require 257 v8s
candidates. This is not a universal ranking or a PCIe traffic ratio.

The extra full readbacks used to verify bindings are not timed endpoint
transfers. Mapped writes are not free and explicit copy volumes alone do
not capture them. Neither bus transactions nor transfer time were profiled.
Without a timed pass there is no candidate/latency relationship to estimate.
The frozen analyzer implements that analysis without changing the clock
boundary, schedule or matrix.

## Audit trail

Frozen code `dc14fd5e8a77e8faa6f0032fab47996f5f2c423d` in the [redacted history](V1_17_SCORE_TRACE.md#revision-map)
(identical tree); private seal SHA-256
`9daa32d7362c7377bf0434dc61e94ee016d795603c950ab1dc79a224382789b6`.
All 5,000 JPEG hashes matched before opening the holdout. Seal verification
passed before and after validation. Same full L4 as D64, 23,034 MiB, driver
570.133.07, CUDA 12.1, cuDNN 9.1.0.70, ORT 1.20.2, PyTorch 2.10.0+cpu,
four threads, HEURISTIC, TF32 disabled. [Profiles](results/deployment/placement.json)
place the 64 and 102 convolutions and both TopK stages on CUDA; CPU outputs
were small int64 shape/index tensors. Across 529 samples over 620 seconds,
largest gap 1.521 s, no observed foreign compute process or restart. This
does not exclude shorter transients. The allocation has been released.

To reproduce the public tables offline, put the private seal beside the run
directory and use the original manifest, annotations and Python paths:

    python tools/deployment_review.py deploy01 results/deployment

The review checks the verdict, binding coverage, absence of formal artifacts
and recomputes dense errors, decisions, unions and GT checks from the saved
first exceptions. Other cases rely on sealed-run logs, not archived dense
arrays. No holdout rerun or threshold search was performed.
