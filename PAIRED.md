# Which objects change when unused text rows enter attention?

**World lost 51 previously matched people and gained 45 on COCO val2017.** The net change of six hides two different sets of people. AP shifted by −0.021 points. Thirteen losses still had a score above the cutoff at the original winning location. Checking only that location against the cutoff would miss them.

The [independent review and exploratory CPU replay](V1_16_REVIEW.md) examine cross-backend recurrence and swap scores and coordinates over the full set. This page reports the frozen study.

This is the v1.16 [frozen experiment](V1_16_PROTOCOL.md), revision `8dd185a0d3e79868ef4cac059f9fdc8fdfc2c0df`, run `full-01`. The [identity](results/paired/identity.json) pins the binaries, plans, graphs, embeddings, manifest and code. All 50 settings used the same [5,000 images](results/paired/images.csv), including images without relevant labels. The earlier [COCO128 cases](GT_MATCHES.md) informed the design. This project has also used val2017 before.

## One fixed graph

In YOLOv8s-worldv2, an inactive row can affect the maximum over projected text in four attention blocks even when it cannot be predicted. With one active `person` embedding, the image and all 80 text rows stayed byte-identical. We changed only which rows entered the maxima at blocks 12, 15, 18 and 21. `mask` excludes the 79 zero rows and `zero_control` admits them. Both use the same ORT FP32 graph at B=1. The five-label comparison adds bicycle, car, motorcycle and airplane and leaves 75 zero rows.

The decoder takes one winning active label per location at 1280 × 1280, filters at score ≥ 0.15 and uses class-aware NMS at IoU 0.45. Match status comes from COCOeval by image, category and annotation ID at GT IoU ≥ 0.50, excluding ignored objects and detections. The primary denominator includes all 10,777 eligible people. A replacement detection still counts as retained.

| Active labels | Retained | Lost | Gained | Missed both | FP before → after | AP before → after |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 7,221 | 51 | 45 | 3,460 | 2,660 → 2,704 | 41.861 → 41.839 |
| 5 | 8,990 | 24 | 22 | 4,483 | 3,258 → 3,297 | 32.381 → 32.343 |

The sole primary estimate was **4.73 losses per 1,000 people** (95% interval 3.43–6.14), above the prespecified reporting landmark of one. Among the 7,272 reference matches, 0.701% were lost. Gains were 4.18 per 1,000 (2.96–5.44). Recall changed by −0.056 percentage points (−0.240 to +0.129) and AP by −0.021 points (−0.228 to +0.046). The intervention falsifies preservation. The signed differences leave the direction of a population-level accuracy change uncertain.

Losses occurred on 48 images, gains on 43 and both on two. No image contributed more than two losses. Leaving out each loss image in turn gave 4.55–4.65 losses per 1,000. Of the retained matches, 611 changed winning location. The 44 extra FP correspond to +0.0088 per image (0.0016–0.0160). At K=5 the class-specific loss/gain counts were 19/19, 1/0, 3/2, 1/1 and 0/0 in prompt order. The pooled AP change was −0.037 (−0.112 to +0.048). Changing K also changes the words and number of spare slots.

[Counts](results/paired/counts.csv) give the full 454 cells including category 0 for pooled results. [AP](results/paired/ap.csv) is on a 0–100 scale. Intervals use paired percentiles over 10,000 draws for counts and 2,000 for selected [AP differences](results/paired/ap_delta.csv), resampling images or intact groups of four for batch graphs. These describe similar images conditional on the artifacts. Secondary comparisons are descriptive. Treat fewer than ten affected units as fragile and fewer than 95% defined draws as unresolved.

## Where matches changed

Trace the matched location forward for losses and backward for gains. The first failed decoder check partitions events. Several underlying quantities can move at once. These counts do not decompose AP or identify a responsible attention block.

| Contrast at 0.15 / 0.50 | Score cutoff | Suppressed | Below GT IoU | Total |
|---|---:|---:|---:|---:|
| K=1 lost | 38 | 12 | 1 | 51 |
| K=1 gained | 34 | 11 | 0 | 45 |
| K=5 lost | 17 | 6 | 1 | 24 |
| K=5 gained | 18 | 2 | 2 | 22 |

Of the 23 primary events first failing at NMS, the suppressor was itself suppressed on the opposite side in 22 cases. The [96 primary events](results/paired/primary_events.csv) illustrate three distinct failure modes.

- Image `259690`, person `1265601`. The score at location `27606` fell from 0.15300 to 0.14688. Both boxes had GT IoU above 0.84.
- Image `57672`. Locations `28784` and `28707` reversed order from 0.40068 vs 0.39960 to 0.39511 vs 0.40253. Each suppressed the other in one execution. Person `1324501` lost a match and `1326460` gained one. On `171190` a similar exchange changed two matches even though all final boxes paired at IoU 0.50.
- Image `100428`, person `510346`. The score rose from 0.37242 to 0.37735. The two predictions overlapped at IoU 0.9801 and the final ID set stayed fixed. GT IoU fell from 0.50539 to 0.49736.

For K=1, 3,143 images changed ordered final records, 995 changed final `(location, class)` sets and 326 had an unmatched final box (6.52%, 5.86–7.22%). Greedy same-class matching paired 10,474 boxes and left 179 reference and 201 variant boxes unmatched. Of the 89 images with a loss or gain, 77 changed both IDs and box agreement, 11 changed IDs alone and one changed neither. A box disagreement screen would miss 12 affected images.

For K=5, 505,742 of 168 million locations changed winning class. Just five switches occurred at locations passing the score cutoff on both sides and **zero** survived on both sides of NMS. No K=5 primary-threshold loss or gain began with a class switch. A dense switch count alone says little about the number of affected objects.

### Sensitivity and counterexamples

![Lost and gained matches by cutoff and GT overlap](results/paired/changes.png)

Across the ten cells per intervention, K=1 had 45–60 losses and K=5 had 12–24. At K=5 and GT IoU 0.50 the net change went from −2 at score 0.15 to +13 at 0.25. Four K=1 annotations reversed direction across the grid, none at K=5. On image `345027`, person `255411`, GT IoU rose from 0.74546 to 0.76582 as the score fell from 0.17434 to 0.15855. That produces a gain at 0.15 / 0.75 and a loss at 0.16 / 0.50.

The [strata](results/paired/strata.csv), [first examples](results/paired/examples.csv) and [first reversals](results/paired/reversals.csv) use manifest order and outcome selection. `stable` means changed ordered predictions with no loss or gain at 0.15 / 0.50. The reversal count is per contrast and repeats across strata. [All traces](results/paired/traces.csv) contain 6,666 transitions across overlapping comparisons and thresholds, including class changes and reassignments. Every transition reconciled with the GT ledger. See [stage totals](results/paired/stages.csv) and [suppression chains](results/paired/suppressors.csv). Suffixes 0 and 1 denote reference and variant. Chains alternate sides while the suppressor is itself suppressed, stopping on a repeated link or return to the original location. Missing runner-up information outside D64 is unknown.

At the lower score floor of 0.001, K=1 AP was 47.943 → 47.868. On D256 lowering the floor again to 0.0001 added matches in every setting at GT IoUs 0.50 through 0.75. At 0.95 no setting added a match. AP rose by 0.025–0.057 points and AR100 by 0.477–2.943. The [floor check](results/paired/floor.csv) reports changes and additional matches by IoU. Detection counts and clipped boxes appear under `scope=floor` in the AP table. Both full-set floors remain truncated.

## Repeating a row

At fixed width, repeating row zero and admitting all rows reproduced the masked winners, scores and boxes at every location for K=1 and K=5. All ordered detections and GT outcomes agreed. For an unchanged incoming visual vector, duplicating an active row cannot raise the maximum in exact arithmetic. A projected zero row can exceed all active logits.

| D16 strict zero wins | Block 12 | Block 15 | Block 18 | Block 21 |
|---|---:|---:|---:|---:|
| Slots | 409,600 | 819,200 | 409,600 | 204,800 |
| K=1 | 259,576 | 576 | 137,268 | 149,335 |
| K=5 | 154,570 | 0 | 90,033 | 116,910 |

At K=5 block 15 had no strict wins, yet maximum absolute gate and feature shifts reached 0.05585 and 0.9586. Earlier blocks can change its input. Repeat had zero measured gate and feature shifts. All 96 [instrumented runs](results/paired/probe.csv) reproduced the original outputs. On D64 the only K=1 baseline-to-zero GT change at IoU 0.50 was a gain reproduced by swapping scores alone. No such K=5 changes occurred on D64. The [hybrids](results/paired/hybrids.csv) encode reference, variant scores only, variant boxes only and variant in that order. D64 alone cannot attribute the remaining full-set changes.

**Changing width is a separate intervention.** When W grows from K to 80, runtime choices can also change. The following entries show images with changed final IDs and counts of lost / gained annotations relative to exact width at 0.15 / 0.50.

| Model | K | Execution | Zero IDs | Zero L/G | Repeat IDs | Repeat L/G |
|---|---:|---|---:|---:|---:|---:|
| World | 1 | ORT FP32 | 995 | 51/45 | 0 | 0/0 |
| World | 1 | ORT mixed | 1,028 | 56/48 | 22 | 1/0 |
| World | 1 | TensorRT | 1,074 | 51/43 | 0 | 0/0 |
| World | 5 | ORT FP32 | 531 | 24/22 | 1 | 0/0 |
| World | 5 | ORT mixed | 601 | 16/16 | 191 | 2/5 |
| YOLOE | 1 | ORT FP32 or TensorRT | 0 | 0/0 | 0 | 0/0 |
| YOLOE | 1 | ORT mixed | 85 | 2/0 | 85 | 2/0 |
| YOLOE | 5 | ORT FP32 | 0 | 0/0 | 0 | 0/0 |
| YOLOE | 5 | ORT mixed | 102 | 1/0 | 102 | 1/0 |

World FP32 K=5 repeat changed one final ID set. On `338625`, car locations `12649` and `12809` tied at exact width. The first then trailed by 1.19 × 10⁻⁷. The exchanged boxes overlapped at 0.95575 and all GT match statuses survived both IoUs. The [exchanges](results/paired/exchanges.csv), [examples](results/paired/exchange_examples.csv) and [D64 gaps](results/paired/gaps.csv) use zero-based label indices. GT tables use original COCO IDs.

Prefer exact width where available. For a fixed World graph, exclusion gives an explicit reference. Repeat merits comparison when exclusion is unavailable. Its exact agreement here does not guarantee invariance after changing width or precision. The results do not establish a universal padding method, an architecture effect or a benefit from training a selective predictor.

## T4 batching

**B=4 had the highest offline throughput. B=1 had the lowest P95 and sampled memory.** B=2 traded some throughput for a substantially shorter call than B=4. All three sizes are non-dominated within each model on the measured [budget axes](results/paired/budgets.csv). If no size fits all constraints, there is no feasible choice here.

![T4 throughput and whole-call latency at three batch sizes](results/paired/tradeoff.png)

| Plan | B | Images/s | Round range | P50 ms | P95 ms | Peak MiB | Above idle MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| World | 1 | 92.06 | 92.01–92.09 | 10.74 | 11.82 | 1531.19 | 1084.88 |
| World | 2 | 98.69 | 98.65–98.71 | 20.09 | 22.20 | 1595.19 | 1148.88 |
| World | 4 | 106.03 | 105.94–106.09 | 37.53 | 40.04 | 1723.19 | 1276.88 |
| YOLOE | 1 | 104.15 | 104.13–104.17 | 9.51 | 10.32 | 1353.19 | 906.88 |
| YOLOE | 2 | 113.32 | 113.29–113.35 | 17.56 | 19.14 | 1417.19 | 970.88 |
| YOLOE | 4 | 120.69 | 120.61–120.77 | 32.92 | 35.22 | 1545.19 | 1098.88 |

Each plan used 80 shared prompts, a 1/4/8 profile, one caller and one execution context. Timing starts after synchronized upload and ends after inference, mapped selection, restoration of location order and serialized CPU NMS. The earlier `ordered` boundary is nested. Decode, preprocessing, upload, binding, warm-up, validation, queueing and scoring are excluded. Percentiles describe the whole call. The results cannot establish service capacity or deadline compliance.

All six comparisons favored the larger batch on 125/125 matched blocks. B=4 vs B=1 throughput rose by 15.19% (95% interval 15.07–15.33%) for World and 15.88% (15.77–16.04%) for YOLOE. The P95 increases were 28.22 ms (28.01–28.40) and 24.90 ms (24.80–25.02). Moving from B=2 to B=4 added 7.44% and 6.51% throughput respectively. The intervals for that increment also excluded zero. Grouping five adjacent blocks preserved the direction. See [10,000 paired block draws summarized by contrast](results/paired/timing_delta.csv), [round, order and block trends](results/paired/trends.csv), [stage summaries](results/paired/timing.csv) and [calls in nanoseconds](results/paired/calls.csv). Each block keeps its three rotations of the same 40 images. Repeats do not measure device or build variability.

**Quality at B=1/2/4.** Within each TensorRT plan all 168 million winning labels, scores and boxes agreed across sizes, including locations below threshold. No final records changed. Each comparison had zero losses, gains, FP change and box disagreements. AP at 0.15 was 26.6635 for World and 21.4356 for YOLOE, with 19,160 and 19,112 FP respectively at IoU 0.50. AP deltas were zero in all draws, including two draws per comparison with changed category support. Zero-event intervals are fragile. Even assuming independent groups, zero affected groups in 1,250 gives a one-sided 95% upper bound of 0.239% per group. This cannot certify a per-GT loss budget.

The [agreement table](results/paired/agreement.csv) also covers ORT. At B=1 → 4, FP32 changed ordered records on 4,941 World and 4,949 YOLOE images without changing final IDs or match status at 0.50. Mixed ORT lost/gained 16/13 and 11/17 matches. Switching from FP32 to TensorRT at B=1 lost/gained 64/50 and 62/86. A same-plan batch comparison cannot predict the impact of replacing a backend. In `gt50_xy` and `gt75_xy`, `x` flags a changed final ID set and `y` an unmatched box. The value counts images with any GT transition in that cell.

**Measurement checks.** The same physical T4 and driver 570.133.07 served both passes. The timing allocation had eight CPU equivalents, 64 GiB host memory, unchanged CPU affinity and quota, zero CPU throttling and zero restarts. Each model retained 125 of 125 attempted blocks without trimming. All 52,500 timed calls (90,000 image evaluations) reproduced the direct candidates and final detections. There were 6,750 separate warm-ups. The [device summaries](results/paired/telemetry.csv) include process startup and teardown. Between first and last call, all 816 World and 757 YOLOE samples saw a single compute process per model, no thermal slowdown, PCIe Gen3 ×16 and a 70 W power limit. Temperature reached 72 °C. Host load and GPU clocks varied. Sampling cannot exclude brief interference.

Each [memory measurement](results/paired/memory.csv) used a fresh process with just one plan and size, three warm-ups and D64. Device idle was 446.3125 MiB. The three sampled peaks agreed at each size. Process peaks were 1082/1146/1274 MiB for World and 904/968/1096 MiB for YOLOE. The device figures include context and device allocations and exclude pinned host storage. Median sampling intervals were 10.20–10.24 ms, with gaps up to 67.88 ms. A close hard limit remains unresolved. Neither the sampled maximum nor the build workspace limit guarantees a memory ceiling.

## Reproduction

Follow the [execution sequence](V1_16_PROTOCOL.md#execution-record-and-replay) with the [study dependencies](REPRODUCE.md#padding-and-batch-study-environment) at the frozen revision. Use the same input directory, pilot and full-run paths for the analysis below. The results commit adds the `tools` scripts and leaves the frozen files unchanged. From that checkout use absolute paths for `INPUTS`, `PILOT` and `RUN`. Set `TOOLS` before changing directory.

```bash
TOOLS="$PWD/tools"
OUT="$PWD/results/paired"
export PYTHONPATH="$PWD:$PWD/model:$PWD/model/native:$TOOLS"
export PROMPTS=80 OPENBLAS_NUM_THREADS=1
cd "$INPUTS"
python "$TOOLS/paired_audit.py" "$RUN" "$PILOT"
python "$TOOLS/paired_details.py" "$RUN"
python "$TOOLS/paired_floor.py" "$RUN"
python "$TOOLS/paired_report.py" "$RUN" "$PILOT" "$OUT"
```

`paired_report.py` expects the frozen `images.csv` in the output directory. Optional `--telemetry DIR` reads external `world.telemetry` and `yoloe.telemetry` logs. Each sample has an epoch nanosecond line, load average, CPU counters, a comma-separated GPU row (timestamp, bus, limit, graphics and memory clocks, PCIe generation and width, temperature, hardware and software thermal flags, watts, MiB, utilization) and a row per compute process beginning with PID. Raw logs, datasets, plans and dense arrays stay outside Git. The public tables support rechecking the reported arithmetic and plots. Rebuilding a plan creates a new identity.

From the repository root, the figures only require NumPy and Matplotlib (tested with 1.26.4 and 3.10.7).

```bash
python -m unittest test_paired_results
MPLBACKEND=Agg python tools/paired_plot.py results/paired
```

**Checks and recovery.** The accepted pilot repeated all 50 settings on D64. No changes appeared in 448 no-op, 256 slot or 256 neighbor checks. [ORT placement](results/paired/placement.csv) showed 249 CUDA nodes and no CPU assignments on the mask graph. Other graphs had CPU assignments. The first pilot stopped at an environment mismatch with a historical TensorRT plan. Leaving `NVIDIA_TF32_OVERRIDE` unset and explicitly verifying ORT `use_tf32=0` preserved the existing plans. Formal D64 raw hashes matched the accepted pilot.

Quality collection ran on December 25, 2026 from 12:59:24 to 18:13:22 UTC. Scoring overlapped it and finished at 18:30:37. The 177 GiB archive includes 450 sealed shards, 250,000 image evaluations and 222,500 forwards. Replay checked ordered candidates and final detections against direct selection throughout. A separate [unsharded COCOeval pass](results/paired/audit.csv) checked all 50 settings at 0.15, including AP, AP50, AP75, AR100, matched annotation IDs and FP at both GT IoUs. A scheduler API timeout interrupted the audit before timing. The last four groups resumed from sealed data in a replacement allocation. Count and AP draws were computed offline. No quality shards were recollected.

Timing ran on December 26 from 09:31:13 to 10:04:44 UTC after CPU analysis stopped. The first memory worker failed before recording a sample. The shell launcher inherited the extracted runtime's library path and also failed on a Python version check. Clearing `LD_LIBRARY_PATH` in the monitor after Python startup let each launcher set the original path itself. The unchanged memory sweep then completed from 10:07:55 to 10:11:13. The elapsed calendar gap includes recovery and idle time.
