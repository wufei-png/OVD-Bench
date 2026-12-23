# How stable is a rebuilt TensorRT detector?

**Validate the serialized plan you will deploy.** On one T4, repeating a plan reproduced all 23,040 timed candidate arrays. Rebuilding the same World graph with the same 1/5/80 profile changed final detection IDs on 27–34 of 128 images at K=80. Switching the optimum to 80 saved time in all nine build pairs for each model at K=80, with changes to detections.

![Pairwise counts of images with different post-NMS IDs at K=80](results/rebuilds/rebuilds.png)

Each numbered row or column is one independent build. Read a diagonal block to compare rebuilds of the same configuration. Each off-diagonal block compares two configurations. A blank diagonal pairs a plan with itself. A printed zero means two distinct builds agreed on all final IDs.

## What changed at K=80?

Each cell gives the minimum and maximum **number of images out of 128** across the indicated pairs. A changed count means the number of boxes changed on that image. A new winning location can change an ID even when it describes the same object.

| Model | Comparison | Pairs | Candidate IDs changed | Final IDs changed | Count changed |
|---|---|---:|---:|---:|---:|
| World | Rebuild opt5 | 3 | 23–46 | 27–34 | 4–7 |
| World | Rebuild opt80 | 3 | 28–41 | 28–43 | 4–9 |
| World | opt5 vs opt80 | 9 | 22–48 | 33–46 | 2–9 |
| World | Rebuild static | 3 | 0–52 | 0–37 | 0–8 |
| World | Rebuild mask | 3 | 22–32 | 26–39 | 4–9 |
| World | opt5 vs static | 9 | 26–49 | 25–40 | 1–8 |
| World | static vs mask | 9 | 50–64 | 37–53 | 6–14 |
| World | opt5 vs mask | 9 | 46–61 | 40–52 | 5–14 |
| YOLOE | Rebuild opt5 | 3 | 10–44 | 8–27 | 1–3 |
| YOLOE | Rebuild opt80 | 3 | 0 | 0 | 0 |
| YOLOE | opt5 vs opt80 | 9 | 39–45 | 38–41 | 9–10 |

- **World.** Within-profile and cross-profile ranges overlap. For example, `world-opt5-1` and `world-opt5-2` each produced 831 boxes. Seven images changed counts and 31 changed final IDs. Still, 827 boxes matched one-to-one by class at IoU ≥ 0.50. Even identical total counts can hide changes on individual images.
- **YOLOE.** All three opt80 builds agreed on every retained record at both K values. At K=80, each cross-profile pair changed more final ID sets than any within-profile pair. This clean separation held for the three builds tested per group.
- **The earlier 58 images.** Replaying the original World opt5, World mask and YOLOE opt5 plans on this T4 reproduced all 384 archived K=80 candidate arrays. The nine new World opt5 vs mask pairs changed 40–52 final ID sets. Even at the same static width, switching to the mask graph changed 37–53. Rebuilding alone also caused differences. There is no way to assign the original 58 to individual causes by subtracting these counts.

The [earlier profile test](RUNTIME.md#should-i-keep-a-separate-tensorrt-plan-for-large-vocabularies) used every fourth image in filename order and compared ordered **pre-NMS** IDs. On those 32 images, the new cross-profile pairs retained the same IDs on 19–27 images for World and 21–22 for YOLOE. The earlier single pairs gave 19 and 26 respectively.

## When did opt80 help?

The first two timing columns give the range of per-plan P50 values in milliseconds through ordered CPU candidates. The difference column gives the median of nine paired medians, with their range in parentheses. Each pair compares 768 calls. Negative differences favor opt80.

| Model | K | opt5 P50 | opt80 P50 | opt80 minus opt5, ms | Pairs favoring opt80 | Images with changed final IDs |
|---|---:|---:|---:|---:|---:|---:|
| World | 5 | 10.706–10.849 | 10.790–10.960 | +0.084 (−0.068 to +0.256) | 2/9 | 9–16 |
| World | 80 | 12.185–12.311 | 11.392–11.556 | −0.795 (−0.927 to −0.628) | 9/9 | 33–46 |
| YOLOE | 5 | 9.800–9.915 | 9.987–10.010 | +0.125 (+0.069 to +0.209) | 0/9 | 14–16 |
| YOLOE | 80 | 10.673–10.827 | 10.302–10.334 | −0.447 (−0.519 to −0.337) | 9/9 | 38–41 |

At K=80 the slowest opt80 P95 beat the fastest opt5 P95 for both models. World opt80 reached at most 11.775 ms versus at least 12.426 ms for opt5. YOLOE reached at most 10.576 ms versus at least 10.930 ms. For World, adding the all-active mask to the static graph increased the paired median by 0.365–0.435 ms.

For a workload dominated by 80 labels, benchmark opt80 first and recheck quality on the target data. The confidence-limited K=80 box AP ranges were 25.006–25.066 for World opt5 and 24.976–25.103 for opt80. YOLOE scored 23.388–23.424 for opt5 and 23.313 for opt80. This small evaluation cannot establish a general accuracy ranking. Neither the crossover at intermediate K nor the cost of switching plans was measured. The demo still uses opt5.

## What can the inspector explain?

[Named tactics](results/rebuilds/tactics.csv) cover 68 World layers and 64 YOLOE layers per plan and K. The comparison joins exact layer names with nonempty `TacticName` and counts changes in `(TacticName, TacticValue)`. The inspector also reports layers without a named tactic. Those are outside this comparison. Three examples show why output checks matter.

| K=80 pair | Named tactics changed | Observation |
|---|---:|---|
| World opt5 build 2 vs opt80 build 2 | 0/68 | 36 images changed final IDs. Matching these fields leaves other execution details unobserved. |
| YOLOE opt80 builds 1 vs 2 | 5/64 | All 6,460 candidates, including scores and coordinates, matched exactly. |
| World static builds 1 vs 2 | 7/68 | Candidate coordinates changed on 84 images by at most 0.25 input pixels. Scores and IDs agreed, including all 832 final IDs. |

All 18 serialized plans had different hashes. Neither a hash nor the count of changed named tactics quantifies the detection difference. These comparisons cannot identify a particular kernel as the cause.

## Controls

The [padding study](PADDING.md#what-the-attention-control-shows) found 58 changed final ID sets and 12 changed box counts on 128 images at K=80. Every label was active. That comparison changed the graph, the text shape declaration and the engine build together.

| Group | Image input | Text input | Runs at K |
|---|---|---|---|
| World and YOLOE `opt5` | One 1280 × 1280 image | Dynamic, min/opt/max 1/5/80 | 5, 80 |
| World and YOLOE `opt80` | Same | Dynamic, min/opt/max 1/80/80 | 5, 80 |
| World `static` | Same | Fix only the text input width to 80 in the World graph | 80 |
| World `mask` | Same | Same static input plus four `Where` nodes with an all-true mask | 80 |

Both optima use the same ONNX bytes for a given model. The [static control](model/native/mask_export.py) keeps the text input and every original node. Comparing static with mask holds the width fixed. These two plans have no dynamic K profile. No run uses padded embeddings.

As a separate graph check, ONNX Runtime 1.20.2 on CPU returned identical FP32 predictions for all three World graphs at K=80 on all 128 images. Maximum absolute differences for both box coordinates and class scores were zero, including locations below the cutoff.

The [builder](model/native/vocab_trt.py) enables FP16 on FP32 graphs, with optimization level 1 and 1 GiB of workspace. This study requests detailed inspector metadata for every plan. Each build starts a fresh Python process on one T4. No timing cache passes between processes. The [build order](results/rebuilds/builds.csv) rotates by two configurations each round. File hashes identify the artifacts. A different hash alone cannot identify a tactic change.

The run used the [padding study environment](REPRODUCE.md#padding-and-batch-study-environment) with a different physical T4 on the same host, the same driver and TensorRT 8.6.3. The original [graphs and embeddings](results/study.sha256) were reused. Replayed historical plans are excluded from the new comparisons. Building took about 63 minutes. The builder reported FP16 weight conversions and ignored the tactic heuristic on this T4. The host reported disk pressure during builds 13 and 14. It cleared about 15 minutes before collection, with no container restart. GPU clocks were not locked. CPU preparation and scoring ran separately from the GPU steps.

## Measurement

Use the first K of each model's 80 text embeddings and all 128 COCO128 images in filename order. The [collector](model/native/rebuilds.py) binds one context per plan for a model and K. It checks one untimed pass against NumPy using each inference's raw output. After five more warm-ups per plan, each image goes to the GPU once per pass and all plans run serially on that buffer. Three rotations of the starting plan each have a reverse pass. Every pair runs equally often in both orders. Each plan occupies every position equally often.

The host timer starts after upload and binding. It ends after synchronized inference, mapped CUDA selection, transfer and restoration of location order. CPU NMS, validation and image preprocessing fall outside the timer. Each timed call must reproduce the complete ordered candidate array from the untimed pass. This checks retained records, including scores and coordinates. It cannot detect variation below the cutoff.

The [image comparisons](results/rebuilds/images.csv) use the [padding metrics](PADDING.md#how-to-read-the-data). The filter keeps the highest-scoring class per location at score ≥ 0.15. Class-aware NMS uses IoU 0.45. IDs are `(location, class)` pairs. Since the filter returns at most one row per location in ascending location order, matching pre-NMS ID sets also match in order. The [AP table](results/rebuilds/ap.csv) uses K=80, the same cutoff and the 126 labeled images, with 929 boxes across 71 represented classes.

For each model and K, compare every unordered pair of eligible plans. Each group has three within-group pairs. Each pair of groups has nine cross-group comparisons. These pairs reuse builds and images. Their ranges describe this sample. The paired timing difference in [agreement.csv](results/rebuilds/agreement.csv) is the median of variant minus reference on the same image and pass. Negative values favor the variant. [Latency percentiles](results/rebuilds/latency.csv) use all 768 [calls](results/rebuilds/calls.csv) per plan and K.

## Reproduce

Follow the [GPU setup](REPRODUCE.md) and run `make open-rebuilds` with the default `PROMPTS=80`. The workflow uses a new directory under `.work/open` for each run. Keep plans, engine dumps and candidate archives local. With the exported graphs, embeddings, CUDA filter and COCO128 already prepared, the individual steps from `.work/open` are

```sh
export PYTHONPATH=../../model:../../model/native
python3 ../../model/native/rebuilds.py build rebuilds
python3 ../../model/native/rebuilds.py collect rebuilds
python3 ../../model/native/rebuild_report.py rebuilds
```

For the separate CPU graph check, run `python3 ../../model/native/rebuilds.py check rebuilds` from the same directory after the build.

To regenerate the agreement and latency tables from the public CSVs on CPU, run from the repository root

```sh
PYTHONPATH=model:model/native python3 model/native/rebuild_report.py results/rebuilds --summarize
python3 tools/rebuild_plot.py results/rebuilds
```
