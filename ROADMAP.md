# OVD-Bench roadmap

**December 27, 2026.** Prioritize a prospective test of the first padding-induced change and trace YOLOE candidates before truncation. The [CPU upgrade study](UPGRADE.md) closed the returned-row experiment. The [retention analysis](REVIEW.md) bounds threshold-only recovery.

[Experiment index](EXPERIMENTS.md) · [Deployment guide](DECISIONS.md) · [Frozen archive replay](REPRODUCE.md#frozen-archive-replay)

## Long-term questions

**Research.** With image, weights and ordered active text fixed, when does a change in vocabulary representation preserve the detector's decisions? Predict the first violation before observing the changed output, propagate numerical uncertainty and test where the prediction transfers.

**Engineering.** Which executable path meets limits on FP, missed old objects, accuracy, latency and memory for a given request stream? Count late and dropped requests against offered load. Calibrated confidence, a chosen operating point, identity-level continuity and service capacity each need their own measurements.

## Completed evidence

| Study | Decision | Revisit only if |
|---|---|---|
| [v1.16 paired](PAIRED.md) · [review](V1_16_REVIEW.md) | One unused zero fill changed 96 GT decisions at .15 / .50 with K=1. All three TensorRT batch sizes preserved final records within each tested plan. | A proposed optimization changes an input, plan or decision, or a workload makes a different batch size useful. |
| [v1.17 native comparison](V1_17_PROTOCOL.md) | [v8s D64](V1_17_D64.md) and the [26s deployment holdout](V1_17_HOLDOUT.md) rejected interchangeability. The [drift](V1_17_DRIFT_RESULTS.md) and [score diagnostics](V1_17_SCORE_TRACE.md) explain selected failures. | A new implementation has a new frozen test on independent inputs. Preserve both verdicts. |
| [v1.17 independent endpoints](V1_17_RESULTS.md) · [FP/TP budgets](V1_17_BUDGET.md) | 26s gained AP and raised P95 on L4. Matching pooled FP by five-fold threshold selection lost 3,146 old hits. | A different policy can meet a stated continuity and resource target. |
| [v1.18 padding](INVARIANCE.md) · [Empty](EMPTY.md) · [D64](BLANK.md) · [four masks](BLANK_FULL.md) · [review](V1_18_REVIEW.md) | Repeat and unnormalized mean matched all active FP32 bytes in the fixed-width K=5 test. Excluding the blank at 12 recovered 5,271/5,273 primary losses and 483 exact winners. | A prespecified boundary, implementation, domain or additional coupling challenges this result. |
| [Joint review](REVIEW.md) · [oracle](results/retention/summary.csv) | At .50, even separately optimized class cutoffs preserve at most 87.63% of v8s hits with 26s and 84.59% of Mask hits with Empty at the respective FP limits. | A different decision rule, candidate set or budget changes the feasible region. |

The original plans and numbering remain in the [integrated snapshot](https://github.com/wufei-png/OVD-Bench/blob/c1fbb1877c83cb1390c114bc6d836d158cdc4d89/ROADMAP.md). The priorities below supersede that sequence. Each study needs a separate frozen protocol and a named revision before testing. The numeric gates are proposed research targets. A reproducible negative result closes a study.

<a id="next-two-studies"></a>

## P0 studies

### P0 research · Predict the first change before running the treatment

**Question.** Does the image-specific [maximum boundary](REVIEW.md#a-falsifiable-boundary-for-spare-rows) predict the first affected block on a new prompt set and checkpoint? Can a finite-precision test safely certify any nontrivial changes outside the input hull? The observed D64 win counts already fail to rank the harm of Zero and Empty.

1. **Start on CPU.** Verify the actual graph uses affine row projection and value-only max coupling. Build small analytic fixtures for tied maxima, rounding, bias, a normalized mean beyond the hull and a softmax counterexample. On 32 development images verify uninstrumented and tapped active outputs and test the boundary implementation. Freeze probe precision, rounding/error model, tie rule, graph order, fallback, test vocabulary, directions, image IDs and annotation map. Keep this development set out of evaluation.
2. **Predict on unseen inputs.** Use a disjoint non-COCO image set with mapped labels, e.g. VOC, and a new ordered six-class vocabulary at W=80. Pair two World checkpoints with the same coupling, B=1, fixed resolution and FP32. Within each checkpoint hold active rows byte-identical and exclude inactive labels before selection. From Mask compute the first positive crossing from the mean toward the encoded blank and one prespecified nonsemantic direction. Seal predictions before treatments. Bracket each crossing on both sides outside the numerical uncertainty interval. Report zero, infinite, ambiguous and out-of-range crossings. Include Mask, repeat and unnormalized mean controls. Hash all active scores and boxes. Probe the predicted block and upstream inputs. Keep every discrepancy.
3. **Decision test.** Trace direct excess, inherited changes, sigmoid and gated-feature shifts, winner, membership, rank, suppressor, clipping and GT assignment at .15 and both .50/.75. Compare with local win count, largest excess and decoder margins alone. Report false certificates, abstention, first-block accuracy, actual GT losses and gains, exact record recovery and time. Reference-dependent diagnostics have an extra pass cost. Compare any deployable intervention to repeat and a full mask.
4. **Advance only on informative coverage.** Require exact ordinary/probe parity for linked observations. Target ≥100 distinct images with resolved brackets per checkpoint, ≥95% correct first-block predictions on resolved images and zero violations of a claimed sufficient bound. For a selective method require ≥25% of held-out image/direction pairs certified beyond the hull on each checkpoint. Report image-clustered 95% intervals and every abstention. One certified failure refutes that certificate. Without justified numerical bounds report empirical predictions only. If the bracket works yet no decision changes occur, close at feature level. Test mixed precision only after FP32 transfer or to isolate a reproduced precision failure.

The repeat control remains the deployment default when unused slots can simply be duplicated. A new runtime policy must show a quality or measured cost advantage over it. An additional intervention changing meaningful context requires its own accuracy objective.

### P0 engineering · Protect old hits under a fixed FP limit

**Closed on CPU.** Regularized class cutoffs saved 707 old hits over global at 41 fewer FP. Context lost 21 versus class (paired 95% interval −67 to +21). Every fitted arm exceeded the .75 FP limit. Proceed to P1 attribution only. [Frozen design](UPGRADE_PROTOCOL.md) · [Results and reproduction](UPGRADE.md)

**Question.** Can a small contextual policy acting on the existing 26s return improve legacy retention at matched FP? The 5,000-image [fixed-prefix ceiling](REVIEW.md#a-limit-on-threshold-adjustment) leaves a gap of 423 hits to 90% retention at .50. Of the 480 persistent misses, 452 have no eligible box among any returned ranks. A higher global cap alone has no opportunity at .15.

1. **Reconstruct on CPU.** Use the [v1.17 replay tree](REPRODUCE.md#frozen-archive-replay), the sealed 26s Top-300, v8s .15 reference, GT and manifest. Reproduce both floors, ties, clipping, per-class maxDets and [support counts](results/retention/support.csv). The public .15 ledger suffices for a high-cutoff baseline. Lower floors, geometry and competition require the private return or new collection. Freeze the input contract and handling of duplicates, ignored rows and zero-support classes.
2. **Budget and probability baselines.** Keep the five outer image folds. Fit and choose policies on inner splits only. Compare the archived global rule, regularized class cutoffs and monotone per-class probability calibration with pooling for rare classes. Score nonignored detection correctness at .50 and .75 on a common returned population, then on accepted rows. Publish reliability curves, Brier score, coverage, localization error and alert volume. Scores, per-class thresholds and pooled FP answer different questions.
3. **One challenger.** Use returned class, score, box size, rank, same-box class gap and local overlap/density. Predict correctness and preservation of a previously hit GT using training matches only. At inference charge for all inputs and execution. Keep the original rank for a filtering arm. If reordering is needed, freeze it as a separate arm. Re-run restoration and COCO assignment from selected rows. Compare losses and gains, common GT, switches, FP, TP, AP and per-class results. Include the cost of any reference fallback. A fold-specific policy has different degrees of freedom from a single cutoff vector.
4. **Decision gate.** As a concrete stress test require pooled held-out FP ≤19,034, TP ≥17,831 and ≥16,048 common hits at .50. At .75 require FP ≤23,292 and retention at least the unadjusted 26s level (10,933 common). Report every fold and predeclare priority classes, including person and dining table, with a matched-FP loss comparison. Reject a pooled win that violates a required class or fold constraint. For advancement require a positive lower paired 95% bound on the retention gain over the implementable class baseline with refitting, and publish uncertainty on all constraints. If infeasible, report the closest trade-offs and identify the missed objects.
5. **Before deployment.** The existing images have informed these choices. Lock a single policy and thresholds, then validate once on fresh target data with adequate class support, prespecified FP/image, recall, legacy loss and tail limits. Use independent images or stream blocks. For simultaneous claims specify a finite policy family and multiplicity control, e.g. [Learn then Test](https://arxiv.org/abs/2110.01052), including the sampling assumptions. Re-time the chosen threshold and actual decoder. A hard 20 ms L4 endpoint P95 already excludes the archived .15 26s run.

## Later milestones

### P1 · Separate candidate loss, suppression and implementation cost

**Returned-row CPU contrasts complete.** The [archive replay](CANDIDATES.md) found no capacity opportunity at .10 or .15. The [proposed L4 protocol](CANDIDATE_PROTOCOL.md) covers 213 filled diagnostic images and a separate 512-image probability sample after 64 parity checks. There are 752 unique inputs after accounting for overlap. GPU collection awaits confirmation.

**Trigger.** Escalate when the CPU study identifies a required object outside returned support, a systematic conflict between classes or a policy with a plausible endpoint budget. Use intact 26s outputs on 64 calibration images to establish parity before expanding to 512 prespecified images. Include the bus case as a separate diagnostic. Estimate prevalence only on an independently selected sample.

- **Mechanism.** Capture uncapped scores and boxes from the same one-to-one head. Reproduce production Top-300 values, ranks, labels and restored rows including cutoff ties. Test direct global pair ranking against the two-stage implementation. Compare all-pairs and single-winner selection, with and without the cap, then stable class-aware NMS at .45 on identical inputs. Keep global capacity, per-category maxDets and ignore handling explicit. Trace the first discarded pair for each missed GT. Report recovered and newly lost GT, FP, duplicates, AP and score calibration at a common budget. A genuine one-to-many head plus NMS is a separate deployment arm if supported.
- **Implementation.** Only benchmark a decoder that clears the quality gate. Compare CPU readback with device selection and compact output on the same tensors. Include sparse and crowded cases, ties, empty inputs, scattered active labels, buffer overflow and a lossless fallback. Require identical ordered rows, boxes, labels and GT for an exact acceleration. Reject or reclassify changed rows as a new algorithm.
- **Endpoint.** Pair at least two counterbalanced rounds on a dedicated device. Balance first positions and all directed predecessors, include equal warm-ups and preserve per-block samples. Report P50/P95, throughput, peak memory, CPU time, payload, synchronization, transfer counters where available and uncertainty on paired block differences. Inspect provider placement and profile copies outside primary timing. Report resident-input to host-ready output and a separate caller timer including text/cache, preprocessing, upload and queuing. Require the predeclared P95 limit and a positive lower 95% bound on P95 savings for a speed claim.

### P2 · Workload-driven transfer

Repeat builds or transfer to another device only if a measured choice sits near a decision boundary. Measure build variation before attributing a reversal to hardware. For serving, freeze an offered trace with prompt changes, queueing limits, drops and memory budgets. Report the highest sustained passing rate and next failure with per-stream quality and deadline misses. Broad vocabulary grids, another full FP32 five-word repeat, unconditional cap sweeps and synthetic kernel rankings have lower priority.

### Planning costs

Estimates assume staged inputs and an idle host. GPU hours are reserved wall time. CPU hours below are elapsed time on a separate small worker, subject to refitting and I/O. Reforecast on the pilot before expansion. Implementation, dataset preparation, queueing, exports and retries are separate.

| Stage | Work | GPU | CPU | New scratch |
|---|---|---:|---:|---:|
| P0 research pilot | Fixtures, 32 images × 7 arms × ordinary/probe on one checkpoint | 0 | 0.5–2 h | 1–3 GiB |
| P0 research transfer | Up to 256 images × 2 checkpoints × 7 arms × 2 paths = 7,168 calls. Stream probes and keep summaries and failures. | 0.4–1.2 T4 h | 0.5–2 h | 6–15 GiB |
| P0 engineering | 5,000 × 300 ranks, five outer folds, one contextual challenger, paired refits | 0 | 1–4 h | 2–6 GiB |
| P1 mechanism | 64 → 512 images, paired production and uncapped calls, offline decoder variants | 0.15–0.5 L4 h | 0.5–2 h | 8–16 GiB |
| P1 endpoint | Two paths × 5,000 images × 2 rounds plus warm-ups, profiles and checks | 0.5–1.25 L4 h | 0.25–1 h | 3–8 GiB |

The [v1.18 diagnostic](INVARIANCE.md#cost-and-replay) took 832 s for 6,664 calls. The [v1.17 L4 run](V1_17_RESULTS.md#audit-and-reproduction) used 0.56 h for 31,500 calls and checks. One 512-image FP32 dump of 84 × 33,600 values per image costs 5.38 GiB. Time 100 refits before committing to the planned uncertainty analysis and report unresolved precision if the budget runs out.

## When to work in parallel

Start research and engineering on separate branches from the same integrated revision. Share a versioned evaluator contract for inclusive FP32 thresholds, ties, coordinate restoration, matching, ignore handling and identity. Use separate run IDs, output directories and immutable archive mounts. Let one owner reconcile shared scoring changes before either freeze.

The engineering CPU replay can overlap research graph inspection and an isolated T4 run. Run P1 only on its trigger. Serialize builds, tracing and timed runs on each GPU and exclude competing CPU, storage and bus load during timing. Rejoin at a paired evidence review before adopting a policy. Publish code, protocols, input sources, digests and compact ledgers. Keep raw inputs, text features, model binaries, plans, device identifiers and operational logs private.
