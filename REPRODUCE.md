# Reproduce the OVD-Bench experiments

For public CPU verification, use a full clone and the pinned dependencies and commands in [CPU checks](.github/workflows/check.yml). Run `python tools/check_replay.py` at the repository root to check ancestry, public identities and frozen sources. Run `python tools/retention.py` to recompute the [cross-version review](REVIEW.md) from compact ledgers. The [Docker workflow](#docker) below covers the original T4 benchmarks.

## Frozen archive replay

Use the **collection commit** for the original experiment and the **replay checkout** for later analysis scripts. These are Git commits. Run the historical scripts from their own trees. The v1.16 [assignment check](model/native/paired.py) compares the original manifest, `val_nms.so` and 23 source digests. v1.18 consumes that identity. The merged runtime changes `open_runtime.py`, `path_b.py` and `val_score.py` for v1.17 and correctly rejects the old archive with `Run identity changed`. Preserve the original hashes, binary and identity file.

| Record | Collection commit | Replay checkout and instructions |
|---|---|---|
| v1.16 [paired](V1_16_PROTOCOL.md#execution-record-and-replay) | `8dd185a0d3e79868ef4cac059f9fdc8fdfc2c0df` | `f4fa2c5` includes the [primary reports](PAIRED.md#reproduction) and [A1 decoder replay](V1_16_REVIEW.md#reproduction). |
| v1.17 rejected gates and trace | `fb78a38` D64, `4f87116` drift, `dc14fd5` holdout, `541809c` trace report | [D64](V1_17_D64.md), [drift](V1_17_DRIFT_RESULTS.md), [holdout](V1_17_HOLDOUT.md) and [trace with public revision map](V1_17_SCORE_TRACE.md#revision-map). Check the staged trace script digest. The original private IDs in that map are provenance. |
| v1.17 [independent L4 endpoints](V1_17_ENDPOINTS.md) | `10cb6545d4efb105943897353a1a3429dc64c3ac` | `2b18e31` includes [endpoint results](V1_17_RESULTS.md#audit-and-reproduction) and [budget replay](V1_17_BUDGET.md#reproduction). |
| v1.18 [four-block and vocabulary runs](V1_18_PROTOCOL.md#collection-and-sealed-replay) | `e810ea9e8c3875ef4e7dad9c393d29d5924977ef` | `6c0e309` includes [phases A/B](INVARIANCE.md#cost-and-replay), [Empty](EMPTY.md) and both extensions. |
| v1.18 [D64](BLANK.md#verification-and-replay) and [R4936](BLANK_FULL.md#evidence-and-replay) | `efa648828a7031d51312720e978f72cf60bb3174` and `c888e4f7948e6b184d0c2ddb89828938edc5206c` | `6c0e309` also includes [closure](V1_18_REVIEW.md#cpu-verification). `EMPTY.md` is a hashed pre-run input. Later reports record completion. |

Start in the integrated repository with the [study Python environment](#padding-and-batch-study-environment). The following Bash commands use fresh detached worktrees. Set absolute paths for `INPUT16` and `INPUT17` (original staged inputs), `ARCHIVE` (v1.16), `ENDPOINT` (sealed endpoint01), `RUN18` (v1.18 A/B), `PILOT` (D64) and `EXTENSION` (R4936). Use read-only originals. For commands writing into a run, use a writable scratch copy with independent output files. Keep the attached checkouts and private evidence outside the tracked results.

```bash
REPORT="$PWD"
FRESH=$(mktemp -d)
C16="$FRESH/paired"
C17="$FRESH/endpoint"
C18="$FRESH/padding"
git worktree add --detach "$C16" f4fa2c5ba5c9136c759f8ae40ddcd4d3e5cccc13
git worktree add --detach "$C17" 2b18e3192bfcc177479e978408d1e996e9656aa7
git worktree add --detach "$C18" 6c0e309505b01e9b3e47bcb1911641a5f2f29d3c
replay() (
    code=$1
    cd "$2" || exit 1
    shift 2
    export PYTHONPATH="$code:$code/model:$code/model/native:$code/tools"
    export PROMPTS=80 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
    python "$@"
)
```

For the full reports follow the linked instructions at the listed checkouts. The A1 review and four-mask score pass below write fresh outputs. `EP_COPY` and `AB_COPY` denote scratch copies of the sealed endpoint and A/B runs. Retain the original seals and payloads. Verify `complete.json` and `timing.jsonl` against [endpoint provenance](results/endpoints/provenance.json) and staged inputs against [inputs.sha256](results/endpoints/inputs.sha256) first.

```bash
replay "$C16" "$INPUT16" "$C16/tools/paired_cross.py" "$ARCHIVE" "$FRESH/review"
replay "$C16" "$INPUT16" "$C16/tools/paired_overlap.py" "$FRESH/review" --run "$ARCHIVE"
replay "$C16" "$INPUT16" "$C16/tools/paired_response.py" "$FRESH/review"
diff -qr "$C16/results/review" "$FRESH/review"

for step in deployment_quality deployment_timing endpoint_stats endpoint_labels endpoint_replay
do
    replay "$C17" "$INPUT17" "$C17/model/native/$step.py" "$EP_COPY" || exit 1
done
replay "$C17" "$C17" "$C17/tools/endpoint_budget.py"
git -C "$C17" diff --exit-code -- results/endpoints/budget

replay "$C18" "$INPUT16" "$C18/tools/padding_analysis.py" "$AB_COPY" "$ARCHIVE" A
replay "$C18" "$INPUT16" "$C18/tools/padding_analysis.py" "$AB_COPY" "$ARCHIVE" B
SCORE="$FRESH/score"
replay "$C18" "$INPUT16" "$C18/tools/blank_score.py" "$RUN18" "$ARCHIVE" "$PILOT" "$EXTENSION" "$SCORE"
replay "$C18" "$C18" "$C18/tools/blank_close.py" "$SCORE" "$FRESH/closure"
diff -qr "$C18/results/closure" "$FRESH/closure"
```

For the new [retention tables](REVIEW.md#reproduction), run the integrated extractor against each historical decoder. The last command also works with the original sealed four-mask score directory. For Zero use the full A1 Zero shards and the Mask/Zero score ledgers. The support audit needs the unfiltered 300 ranks in the endpoint quality archive.

```bash
EXTRACT="$REPORT/tools/retention_inputs.py"
replay "$C16" "$INPUT16" "$EXTRACT" zero "$ARCHIVE" "$FRESH/zero.csv"
replay "$C17" "$INPUT17" "$EXTRACT" upgrade "$ENDPOINT" "$FRESH/upgrade.csv"
replay "$C17" "$INPUT17" "$EXTRACT" support "$ENDPOINT" "$FRESH/support.csv"
replay "$C18" "$INPUT16" "$EXTRACT" empty "$SCORE" "$FRESH/empty.csv"
for name in zero upgrade support empty
do
    cmp "$REPORT/results/retention/$name.csv" "$FRESH/$name.csv" || exit 1
done
```

**Integration verification, December 27, 2026.** CPU checks covered v1.16's 450 sealed shards and 50 score manifests, the A1 review, v1.17 gate evidence and endpoint quality, timing and budgets, v1.18 A/B, Empty, D64, R4936 and closure. Matched identities, counts, verdicts and score seals reproduced. Across hosts the three-image FP64 trace decomposition differed in the `arithmetic` residual by at most 1.07 × 10⁻¹⁴, within the existing 10⁻¹¹ check. Two `omit_one_max` correlations in `results/empty/risk.csv` differed by about 1.11 × 10⁻¹⁶. The original reporting environment reproduced the published tables. Keep published values and check numerical diagnostics separately from exact identity, rank, decision and seal comparisons. GPU timings and detector observations come from the original runs.

## January 1 integration

Use this integrated checkout for the post hoc scripts. Preserve the original collection commits and their stops.

| Study | Freeze → report | Offline checks |
|---|---|---|
| World person | 3a26fdb → b7eae03, 9b71eae | [Public estimates and private four-cell replay](EXPANSION_RESULTS.md#public-verification-and-private-replay) · [Prefix and deletions](EXPANSION_PREFIX.md#reproduction) |
| Three-word development | 6d50216 → 7cb0e4c | [Screen verification](EXPANSION_SCREEN_RESULTS.md#evidence-and-replay) · [Post hoc grouped replay of both archives](EXPANSION_GROUPS.md#reproduction) |
| Endpoint discovery | a0e1e2e + bd223f4 → 4f74270, fed48d9 → 8fb3772, dfd8ce0 → 2285bf1 | [Receipts and path03 counter replay](PATH_REVIEW.md) |

Public files include input digests, image identifiers, derived VOC boxes and difficult flags in the [development manifest](results/expansion/screen_dev.json), detection summaries and sanitized resource counters. Keep source images, XML, model artifacts, dense arrays, host and scheduler identities, deployment configuration and raw traces private. Public statistics can be verified without a device. The sealed tensor and CPU accounting checks require their respective private archives.

## December 29 verification

Use a full clone. Public ledger checks need the [CPU dependencies](.github/workflows/check.yml). Run from the integrated root. Set NEW_SUMMARY to a fresh directory name. The statistics command creates it.

```bash
export PYTHONPATH=.:model:model/native:tools OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/check_replay.py
python tools/study_review.py
python tools/boundary_stats.py results/boundary/voc "$NEW_SUMMARY"
diff -qr results/boundary/voc/summary "$NEW_SUMMARY"
python -m unittest test_boundary test_boundary_transfer test_upgrade test_candidates test_attribution
```

| Record | Freeze → report | Private CPU replay during integration |
|---|---|---|
| [World](BOUNDARY_RESULTS.md#collection-and-verification) | `99f31cb` → `9bd890d` → `c813978` | Regenerated both masked and tapped graphs, the prompt bank and the VOC manifest including COCO deduplication. Verified both log hashes and receipt, replayed 22,016 paired inputs and checked GT/FP at both IoUs with COCOeval. The [pilot](BOUNDARY_CPU.md#reproduce) CSV, VOC brackets, decisions, 31 slot discrepancies and all four summary tables matched byte for byte. |
| [CPU filters](UPGRADE.md#reproduction) and [returned rows](CANDIDATES.md#reproduction) | `d8c753a` → `60fe143` → `d6c94ef` | Rebuilt the 5,000-image endpoint01 cache with the v1.17 replay tree. The cache, four returned-row arrays, policy fits, 1,000-draw intervals and category budget decomposition reproduced exactly. Recomputed host percentiles from the original 50,000 observations. |
| [Dense head](ATTRIBUTION.md#replay-and-ledger-keys) | `894c779` → `c2b84ca` | Regenerated the probe graph and reference. Verified the draw and capture order, 752 sealed files, placement, monitor receipt, ranked gathers and bus fixture. Rebuilt the dense decoder arrays, effects, 2,000-draw intervals and six independent COCOeval checks. All deterministic engineering reports matched byte for byte. |

The World amendment changed the driver utility environment and remaining deadline after a failed launch before inference. The scientific gates stayed fixed. The collection checks link ordinary and tapped outputs. The retained data allow independent replay of decisions, with only summaries of intermediate tensors. The empirical H1–H3 gates passed. The joint H4 risk comparison failed.

The engineering studies support the negative joint verdict and the bounded capacity finding. The L4 pilot continued after parity and disk checks without separately recording CPU time before expansion. Treat this as a resource-reporting deviation. Host timings also had competing work. All timing, GPU execution, device isolation and repeatability evidence comes from the original collections. Integration used CPU replay only.

For private engineering replay use a disposable integrated report checkout for `REPORT` and the historical `C17` in the [shell above](#frozen-archive-replay). Run the CPU filters first, then returned rows and dense attribution in that order. The report commands write into `REPORT/results`. The optional host timing command replaces `host.csv` with machine-specific samples. Skip it for byte comparisons. Keep the original acquisition, endpoint01 and VOC directories read-only.

## Docker

Use Linux x86-64, GNU Make, Git, Docker and NVIDIA Container Toolkit. The image is pinned to NVIDIA's public TensorRT 24.02 release. Accept NVIDIA's applicable container terms before pulling it. The tested card was a T4 with driver 570.133.07. Expose a single GPU and keep it idle during timing. Allow several GB for downloads and intermediates, plus Docker's image storage. A first run includes engine building and can take tens of minutes.

```sh
git clone https://github.com/wufei-png/OVD-Bench.git
cd OVD-Bench
make doctor
make demo
make reproduce
make regression PROMPTS=72
```

The Dockerfile supplies the GPU toolchain. The first container invocation installs uv 0.13.16 and the [Python dependencies](requirements.txt) into an isolated target under .work. Changing the dependency files changes that target. The scripts use a CPU build of PyTorch for export and the CUDA provider for inference. The [exclude file](excludes.txt) replaces the GUI OpenCV dependency with its headless build. Docker mounts the checkout at /work and writes outputs as the caller. Use GPU=1 or a GPU UUID to select another card. Use paths inside the checkout. If Docker's default DNS cannot reach PyPI or GitHub on a trusted Linux host, add `RUN_FLAGS="--network host"` to the make commands.

```sh
make demo BACKEND=ort16 ARGS="--images samples"
make demo BACKEND=trt16 ARGS="--images samples/a.jpg samples/b.jpg"
make demo PROMPTS="dog,cat,person"
```

Use JPEGs for a directory batch. The first example expects a samples directory you create. Outputs in .work/80/demo include annotated JPEGs and JSON with class names, zero-based COCO indices, scores and clipped xyxy coordinates on the source image. The default demo uses the first example image from COCO128 and the optimized FP32 detector. The precision options change decisions near the score cutoff.

## Native setup

Use CPython 3.10 on Linux x86-64 with CUDA 12.3, cuDNN 9, TensorRT 8.6.3 headers and libraries, g++, curl, nvcc and nvidia-smi. Put shared libraries on the loader path. Set CUDA_HOME and TRT_ROOT to SDK prefixes when using nonstandard locations. The container is the reference environment.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install uv==0.13.16
uv pip install --excludes excludes.txt -r requirements.txt
make doctor NATIVE=1
make demo NATIVE=1
make reproduce NATIVE=1
```

The native launcher expects nvidia-smi to list one GPU. Use Docker for isolation on a multi-GPU machine.

## Stages and restart

| Target | Work |
|---|---|
| doctor | Check the CUDA device, Python imports and build commands |
| fetch | Download and SHA-256 check the [official checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt) and [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip), join labels by filename and write dataset.json |
| export / compile | Export FP32 graphs or compile the class-specific kernel |
| batch-check | On the main branch, compile and [check batched CUDA filtering](BATCH.md) on synthetic inputs |
| open-padding-precision | [Compare exact and padded vocabularies](PADDING.md) with FP32, mixed ONNX and TensorRT |
| open-batch | [Benchmark image batches](BATCH_INFERENCE.md) of 1, 2, 4 and 8 with all 80 text embeddings |
| open-rebuilds | [Rebuild six TensorRT configurations](REBUILDS.md) three times each. Compare detections, AP and paired latency at batch one. |
| build | Prepare mixed FP16 ONNX and build a TensorRT plan locally |
| verify | Check thresholds, ties, provider placement and CPU vs CUDA selection, then time the baseline paths. The main branch also replays grouped COCO128 outputs |
| benchmark / evaluate | Compare three detectors and evaluate predictions, or repeat evaluation from candidates.npz |
| pipeline | Time cached JPEG files through CPU NMS at 0, 2 and 4 workers |
| study | Compare six active prefixes of the same 80-class output, including controlled candidate densities |
| report | Regenerate plots, side-by-side images and Markdown from the measured files |
| reproduce | Run the complete 80-class workflow |
| rows | [Pinned prefix vs full readback vs mapped filtering](ROWS.md) through CPU NMS, plus a filter-only density sweep |
| regression PROMPTS=72 | Run the 72-class benchmark and compare to the public v1.4.0 source |

Results, converted models and binaries live in .work under a separate directory for each ordered vocabulary. Supply a count for the first K classes, or a comma-separated list of exact [COCO names](model/vocabulary.py). The exporter places their corresponding checkpoint embeddings in the requested order and zeroes unused rows. The decoder reads only those rows. The graph still has 80 slots. Both `study` and `rows` keep all 80 embeddings fixed and vary the downstream scan. They require the default vocabulary. Run `make rows` separately from `make reproduce`.

Repeat the same command after a failure. Downloads retry and verify hashes. Export, compilation, engine and tensor stages reuse files only when their configuration, source and output digests match. Use `ARGS=--force` to rebuild. Benchmark stages rerun so cached timings cannot pass as new measurements. Discard stale results after an interrupted run. Do not share .work across simultaneous writers. Rebuild engines on a new machine or after changing SDKs. Load only trusted plans.

Report generation needs latency.csv, stages.csv, quality.csv, throughput.csv, candidates.npz and the matching images. The prompt chart additionally needs study.csv. Agreement means the same location/class pairs after NMS. A difference example has a changed class histogram. The renderer considers only images with [source credits](model/native/credits.json) and omits a panel if no example qualifies.

The older [GTX 1060 instructions](HISTORICAL_REPLAY.md) use a separate encoder. They are not prerequisites for any release target.

## Padding and batch study environment

The [padding](PADDING.md) and [batch](BATCH_INFERENCE.md) studies used the individual scripts behind the Make targets, with CPU preparation and scoring on a separate host. Both studies used the same public checkpoints, text vectors and COCO128 files. [Input and plan digests](results/study.sha256) identify this run. TensorRT plans are local build outputs. Different builds can select different tactics.

| Step | Environment |
|---|---|
| CPU export | Python 3.12.11, PyTorch 2.10.0+cu128 on CPU, Ultralytics 8.4.23, ONNX 1.23.0, opset 17. Fresh CPU encodings matched both cached text files byte for byte. |
| Mask insertion and mixed precision conversion | Python 3.10, ONNX 1.16.0 and ONNX Runtime GPU 1.20.2. FP32 image, text and prediction buffers throughout. |
| Inference | One 15,360 MiB Tesla T4, PCIe Gen3 ×16, driver 570.133.07, Xeon Silver 4216, container limit 8 CPUs. CUDA 12.3.2, cuDNN 9.0.0.306, Python 3.10.12, NumPy 1.26.4, Pillow 11.3.0. |
| `ort32` and `ort16` | ONNX Runtime GPU 1.20.2, CUDA provider, HEURISTIC convolution search and bound device buffers. `ort16` uses [mixed precision conversion](model/native/fp16.py). |
| `trt16` | TensorRT 8.6.3, [FP16 enabled](model/native/vocab_trt.py) on FP32 graphs, builder optimization level 1 and 1 GiB workspace. Dynamic K uses min/opt/max 1/5/80. The mask graph has a static 80 slots. Dynamic B uses 1/4/8. |
| Scoring | NumPy 1.26.4, Pillow 11.3.0, pycocotools 2.0.7. |

Mixed precision permits individual operations to retain higher precision. The builder reported conversions of small weights and values outside the finite FP16 range. The measurements include those conversions. The default Docker workflow uses the [pinned CPU export dependencies](requirements.txt), so compare outputs and record local hashes when repeating these tests.

## Environment provenance

The Docker build pins the public NVIDIA container digest. It contains the CUDA compiler, cuDNN and TensorRT SDK. Python packages install on the first run inside the container rather than during image construction. The checkout, including its hidden .work directory, is mounted read-write. Do not mount untrusted model plans or caches. The native route uses the same commands with NATIVE=1 and your own toolchain. GPU tests are not part of the GitHub CPU check.

The standalone versioned ONNX filter downloads from v1.1.0 use 72 classes. Do not apply them to the 80-class results. The new exporter writes v11.onnx for the selected class count in each run directory. Nothing under .work is uploaded by the scripts.
