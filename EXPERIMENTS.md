# Experiment index

Use the linked tag for historical code, and the [latest workflow](REPRODUCE.md) for a new run. Each row points to its own timing boundary. Raw CSVs are per call where available. Dataset AP tables are evaluation summaries. Times from different rows do not form a cumulative speedup.

## Fixed vocabulary and filtering

| Version and question | Evidence | Reproduction and outcome |
|---|---|---|
| [First replay](https://github.com/wufei-png/OVD-Bench/tree/a78f288) · Can path B avoid full readback? | [GTX 1060, 72 active, separate encoder](GTX1060.md) · [1,280 pairs](coco.csv) · [density](density.csv) · [input digests](outputs.sha256) | [Replay instructions](HISTORICAL_REPLAY.md) · [CUDA](replay.cu). Identical ordered candidates. Excludes inference and NMS. |
| [v1.0.0](https://github.com/wufei-png/OVD-Bench/releases/tag/v1.0.0) · Why did the small graph output still copy scores? | [Prototype placement](results/history/prototype.csv) · [priority placement](results/history/priority.csv) · [paired filter](model/results/old.csv) | [Graph variants](model/native/export_variants.py). Replacing CPU ArgMax with GPU tie resolution removed the score copy in this trace. |
| [v1.1.0](https://github.com/wufei-png/OVD-Bench/releases/tag/v1.1.0) · Is pooling faster? | [Squeeze](model/results/squeeze.csv) · [filter](model/results/filter.csv) · [with detector](model/results/detector.csv) · [CPU pooling](model/results/cpu-pool.csv) · [CPU reduction](model/results/cpu.csv) | [Paired commands](model/results/README.md). MaxPool helped CUDA and slowed CPU. The filter and detector runs used different text sources. |
| [v1.2.0](https://github.com/wufei-png/OVD-Bench/releases/tag/v1.2.0) · What helps on T4 ×16? | [Filter modes](model/native/filter.csv) · [nine paths](model/native/detector.csv) · [repeat](model/native/repeat.csv) | [Comparison code](model/native/compare.py) · [72-class analysis](HISTORY.md). Mapped beat two-pass and four-way reductions. Native and combined ONNX exchanged first place. |
| [v1.3.0](https://github.com/wufei-png/OVD-Bench/releases/tag/v1.3.0) · Convolutions or replay? | [Four settings](model/native/runtime4.csv) · [repeat with lazy allocation](model/native/final2.csv) | [Runtime script](model/native/compare_runtime.py). HEURISTIC accounted for most of the gain. Graph replay required stable buffers. Order mattered. |
| [v1.4.0](https://github.com/wufei-png/OVD-Bench/releases/tag/v1.4.0) · Precision and CPU overlap | [Latency](model/native/latency.csv) · [quality](model/native/quality.csv) · [ID differences](results/history/precision72.csv) · [initial pipeline](model/native/initial-throughput.csv) · [repeat](model/native/throughput.csv) | [Manual commands](model/native/PRECISION.md). Lower precision changed detections. Host timing varied. The two pipeline runs cannot isolate buffer reuse. |
| [v1.5.0](https://github.com/wufei-png/OVD-Bench/releases/tag/v1.5.0) · Can a public checkout reproduce it? | [Fresh run](results/80/) · [public cache](results/cached/) · [72-class regression](results/72/) · [verification](VERIFICATION.md) | `make reproduce` and `make regression PROMPTS=72`. Compare [filter](results/80/stages.csv), [integrated](results/80/integrated.csv), [precision](results/80/latency.csv) and [JPEG pipeline](results/80/throughput.csv) separately. |
| v1.5.0 · Do more active rows justify GPU selection? | [Prefix lists](results/80/prefixes.json) · [raw](results/80/study.csv) · [summary](results/80/scan-summary.csv) | `make study` · [code](model/native/study.py). Fixed 80 embeddings and full CPU transfer. Later challenged by the prefix test. |

## Runtime vocabulary and follow-ups

| Version and question | Evidence | Reproduction and outcome |
|---|---|---|
| [v1.9.0](https://github.com/wufei-png/OVD-Bench/releases/tag/v1.9.0) · Can words and K change at runtime? | [Exporter](model/native/vocab_export.py) · [text cache](results/open/cache.csv) · [YOLOE detection check](results/open/mask-check.csv) · [precision tables](results/open/precision-summary.csv) | `make open-check`, `make open-bench`. K = 1, 5, 20, 40, 80. The K=40 slowdown in separate blocks was inconclusive. |
| v1.9.0 · Which model runs faster? | [Paired inputs](results/open/paired.csv) · [summary](results/open/paired-summary.csv) | `make open-pair` · [code](model/native/head_to_head.py). Alternating models on 32 images favored YOLOE in 958/960 timings. |
| v1.9.0 · Does static shape or folding help? | [World](results/open/world-deployment.csv) · [YOLOE](results/open/yoloe-deployment.csv) · [changes](results/open/deployment-changes.csv) | `make open-deploy`. Little latency gain from static K. Folding helped stable lists. [Deployment details](RUNTIME.md) |
| v1.9.0 · Route by profile? | [World](results/open/world-profiles.csv) · [YOLOE](results/open/yoloe-profiles.csv) · [changes](results/open/profiles-changes.csv) | `make open-profiles`. Optimum 80 helped at K=80, but build variability remains a confounder. |
| v1.9.0 · Does prompt composition matter? | [World](results/open/world-sensitivity.csv) · [YOLOE](results/open/yoloe-sensitivity.csv) · [person AP](results/open/person.csv) | `make open-sensitivity`. Replacing neighbors changed IDs, reversing and remapping the same labels did not. |
| v1.9.0 · Do model rankings transfer? | [COCO and LVIS evaluation tables and methods](EVALUATION.md) · [LVIS words](results/open/lvis-prompts.json) | `make open-eval BACKEND=trt16` · [evaluator](model/native/vocab_eval.py). Ranking reversed on the selected overlap. Full LVIS and other prompt sets remain open. |
| v1.9.0 · Can I pad to 80? | [World](results/open/world-padding.csv) · [YOLOE](results/open/yoloe-padding.csv) | `make open-padding` · [script](model/native/padding.py). Zero padding changed World IDs, repeating an active row preserved them in FP32. |
| [v1.10.0](https://github.com/wufei-png/OVD-Bench/releases/tag/v1.10.0) · [Smaller CPU copy](https://github.com/orgs/ultralytics/discussions/27773#discussioncomment-20455652) | [Real through NMS](results/rows/real.csv) · [synthetic filter only](results/rows/density.csv) · [paired intervals](ROWS.md) | `make rows`. A pinned prefix closed most of the K=1 gap. Scatter/gather and a universal crossover remain untested. |
| [v1.11.0](https://github.com/wufei-png/OVD-Bench/releases/tag/v1.11.0) · [Why can padding win?](https://github.com/orgs/ultralytics/discussions/27781#discussioncomment-20469558) | [Nine cases](results/attention/attention.csv) · [independent comparison](results/attention/boxes.csv) · [image 42](results/attention/control.json) | [CPU setup and commands](ATTENTION.md). Masking all four maxima restored IDs. Zero logits made disagreement more frequent. Mixed precision remains untested here. |
| v1.12.0 · Which scores changed? | [Image 42](results/spatial/case-42.json) · [image 165](results/spatial/case-165.json) | [Recreate the panels](SPATIAL.md). Rank exchange and threshold crossing, eight new illustrated cases across two existing images. |
| Main · Can images share a filter launch? | [Batch fixtures and replay](model/native/batch_check.py) · [contract and verification](BATCH.md) | `make batch-check` and `make verify`. Per-image ordering and NMS matched the reference for batches up to eight. |
| Main · Does repeat padding work at lower precision? | [Attention control](PADDING.md) · [per-image comparisons](results/padding/images.csv) · [summary](results/padding/agreement.csv) | `make open-padding-precision`. Repeat preserved every candidate record in this TensorRT build. Mixed ONNX changed some final IDs. |
| Main · How many images per call? | [Study](BATCH_INFERENCE.md) · [5,760 calls](results/batch/calls.csv) · [agreement](results/batch/agreement.csv) · [AP](results/batch/ap.csv) | `make open-batch`. TensorRT B=4 improved throughput by about 15% on both models. B=1 had the lowest P95. |
| Main · v1.15 · Does a rebuild change detections? | [Study](REBUILDS.md) · [18 builds](results/rebuilds/builds.csv) · [111 pair comparisons](results/rebuilds/agreement.csv) · [latency](results/rebuilds/latency.csv) · [AP](results/rebuilds/ap.csv) | `make open-rebuilds`. Rebuilds can change final IDs at fixed settings. At K=80, opt80 won all nine build pairs per model on latency. |
| Main · v1.16 · Which matches change on val2017? | [Paired study](PAIRED.md) · [GT](results/paired/counts.csv) · [AP](results/paired/ap.csv) · [T4](results/paired/budgets.csv) | [Protocol](V1_16_PROTOCOL.md). Admitting zero rows lost 51 person matches and gained 45. All three batch sizes preserved final records within each TensorRT plan. |
| Post hoc · [Which changes recur?](V1_16_REVIEW.md) | [Overlap](results/review/overlap.csv) · [Decoder](results/review/decoder.csv) · [Responses](results/review/responses.csv) | CPU replay of v1.16. At K=1 and 0.15 / 0.50, 60 of 96 changes recurred across three executions at fixed width. Swapping scores alone reproduced 93. |
| v1.17 · Can native and exported predictions be interchanged? | [D64](V1_17_D64.md) · [v8s drift](V1_17_DRIFT_RESULTS.md) · [Holdout](V1_17_HOLDOUT.md) · [Score trace](V1_17_SCORE_TRACE.md) | [Dense gate](V1_17_PROTOCOL.md) rejected v8s box drift on 21/64 images. The [separate holdout](V1_17_DEPLOYMENT.md) rejected two retained 26s scores. |
| v1.17 · [Switch to YOLOE-26s?](V1_17_RESULTS.md) | [AP](results/endpoints/ap_delta.csv) · [GT](results/endpoints/counts.csv) · [L4](results/endpoints/latency.json) | [Independent ORT endpoints](V1_17_ENDPOINTS.md). +2.489 AP points and +3.053 ms P95 at .15. Native equivalence rejected. |
| Post hoc · [Match FP or TP?](V1_17_BUDGET.md) | [Folds](results/endpoints/budget/folds.csv) · [Classes and intervals](results/endpoints/budget/summary.csv) | CPU replay, IoU .50. Five-fold FP targeting gained 1,125 net hits but lost 3,146 previous hits. |
| Main · v1.18 · Which spare rows preserve detections? | [Study](INVARIANCE.md) · [Blocks](results/invariance/blocks.csv) · [Dense outputs](results/invariance/disagreements.csv) · [GT](results/invariance/counts.csv) | [Protocol](V1_18_PROTOCOL.md). Block 12 alone reproduced 79 of 96 primary changes. Repeat and unnormalized mean preserved every active bit on the new five-prompt test at fixed width. |
| Post hoc · [Why does an encoded blank lose matches?](EMPTY.md) | [GT trajectories](results/empty/flows.csv) · [Decoder swaps](results/empty/swaps.csv) · [Recovery](results/empty/recovery.csv) | CPU replay of v1.18. At GT IoU 0.50, lowering the cutoff recovered 5,033 of 5,273 lost annotations. In 3,655 cases the new match suppressed the original location. |
| Follow-up · [Which block causes Empty losses?](BLANK.md) | [Four masks](EMPTY.md#proposed-four-mask-test) · [GT](results/blank/objects.csv) · [Position pairs](results/blank/pairs.csv) · [Active scores](results/blank/candidates.csv) | D64 only. Block 12 alone reproduced 40/40 primary losses. Masking only 12 rescued 40/40 hits but restored just four predictions byte for byte. |
| Extension · [Does block 12 suffice beyond D64?](BLANK_FULL.md) | [Protocol](BLANK_PROTOCOL.md) · [Rates](results/blank-full/losses.csv) · [Exceptions](results/blank-full/exceptions.csv) · [Breakpoints](results/blank-full/breakpoints.csv) | Remaining 4,936 images. Block 12 alone reproduced all 5,233 primary losses; masking it rescued 5,231. At .001 / .75 one loss required joint admission. |
| Post hoc · [Can a cutoff compensate for Empty?](V1_18_REVIEW.md) | [Simultaneous exceptions](results/closure/peaks.csv) · [FP budgets](results/closure/budgets.csv) · [Held-out GT](results/closure/paired.csv) | At most 11 concurrent exceptions per IoU on R4936. Five-fold threshold selection across all images yielded 5,893 TP / 6,390 FP versus Mask's 9,443 / 6,405. |

## Joint review

The [v1.16–v1.18 review](REVIEW.md) holds the reference at .15 and computes the best possible GT retention under its FP budget. See [per-class and global optima](results/retention/summary.csv) and [geometric support for persistent misses](results/retention/support.csv). This post hoc CPU analysis uses the [historical replay checkouts](REPRODUCE.md#frozen-archive-replay).

## December 29 studies

| Question | Evidence | Decision |
|---|---|---|
| Where does unused padding first change World? | [CPU pilot](BOUNDARY_CPU.md) · [Freeze](BOUNDARY_PROTOCOL.md) · [VOC transfer](BOUNDARY_RESULTS.md) | H1–H3 passed on both checkpoints. The secondary risk proxy failed its joint comparison. |
| Can competition forecast which old hits disappear when adding person? | [CPU and prior work](EXPANSION_CPU.md) · [Freeze](EXPANSION_PROTOCOL.md) · [World-s T4](EXPANSION_RESULTS.md) | Zero positive forecasts on 266 .50 hits. Fusion lost three and gained four. [Public verification](EXPANSION_RESULTS.md#public-verification-and-private-replay). |
| Can 26s keep old hits at the v8s FP budget? | [CPU freeze](UPGRADE_PROTOCOL.md) · [Nested refits](UPGRADE.md) · [Returned rows and class budgets](CANDIDATES.md) | No joint pass. Cutoff selection and category spending both affect retention. |
| Which losses can extra candidates reverse? | [L4 freeze](CANDIDATE_PROTOCOL.md) · [Attribution](ATTRIBUTION.md) | 25/480 at .001 by append. Deletion plus NMS lost to locked class on the 512 draw and failed .75 protections. |
| Does losing a label winner bound downstream damage? | [Prefix and deletion replay](EXPANSION_PREFIX.md) · [Development design](EXPANSION_NEXT.md) · [Freeze](EXPANSION_SCREEN.md) · [Screen](EXPANSION_SCREEN_RESULTS.md) | At most two predicted-loss images versus 35 required. No admission. |
| What does strict retention cost? | [Post hoc F=0 replay](EXPANSION_GROUPS.md) · [Counts](results/expansion/groups.json) | Free adds one sheep hit at .50 over Join, none at .75. |
| Which costs can be removed at exact B=1 parity? | [Freeze](ENDPOINT_PATH.md) · [01](ENDPOINT_PATH_RESULTS.md) · [02 amendment](PATH02_PROTOCOL.md) · [02](PATH02_RESULTS.md) · [03 amendment](PATH03_PROTOCOL.md) · [03](PATH03_RESULTS.md) · [CPU review](PATH_REVIEW.md) | Power stop, CPU preflight failure, sustained occupancy stop. No production trace or candidate. |
| How many exact responses arrive on time? | [Open-loop design](GOODPUT.md) | Pending workload and deadlines. No service results. |

[January integration](REPRODUCE.md#january-1-integration) · [December replay](REPRODUCE.md#december-29-verification) · [Post hoc calculations](tools/study_review.py)

## Open experiments

The [World study](EXPANSION_RESULTS.md) closed at 512 images. The [development screen](EXPANSION_SCREEN_RESULTS.md) stopped before fusion. Both endpoint references stand after [path01](ENDPOINT_PATH_RESULTS.md), [path02](PATH02_RESULTS.md) and [path03](PATH03_RESULTS.md). See the [roadmap](ROADMAP.md).

## Evidence recovered in v1.12.0

The [extraction script](tools/history_evidence.py) keeps provider, operator and shapes from two original ORT 1.17.1 standalone profiles. Steps 11–13 of the prototype show the 72-row transfer, CPU ArgMax and index return. The second profile is the v1.0 priority graph. These are single execution traces. The [placement check](model/native/check.py) shows how to profile the current variants. The paired CSVs establish timing. To inspect a different runtime, enable profiling on a session for the corresponding standalone graph, run one input and pass the file returned by `end_profiling()` to the script.

The 72-class per-image differences were regenerated from the saved v1.4 candidates and checked against the archived CSV and [aggregate](model/native/quality.csv). Lost and added IDs compare each backend with FP32. Near-cutoff counts use retained scores below 0.16. For a new run, use your own profile and the candidates from `make benchmark PROMPTS=72`.

```sh
export PYTHONPATH=model:model/native
python3 tools/history_evidence.py placement profile.json > placement.csv
python3 tools/history_evidence.py differences .work/72/candidates.npz > differences.csv
```

The repository distributes the measurements and code. Profiles with host metadata, input tensors, detector weights, converted models and engine plans stay local. The early deployment motivated the public experiments. Only results tied to the documented public workloads appear here. See [the version history](https://github.com/wufei-png/OVD-Bench/releases) for release notes.
