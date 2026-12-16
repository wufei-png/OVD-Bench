# Reproduction record

The fresh-clone checks below cover v1.5.0. The [v1.10.0 readback experiment](ROWS.md) ran separately on another T4 with a Xeon Silver 4216. I ran its two benchmark scripts directly and regenerated the summaries and plot from the CSV files. I did not repeat the entire Docker bootstrap for this follow-up.

## Original fixed-model run

The test host had a Tesla T4 on a Gen3 ×16 link and an Intel Xeon Gold 6252. I selected one GPU with 16 GB of memory, checked that its existing worker was idle and ran in a separate Docker container. I did not lock clocks or change the service. The worker continued to occupy some GPU memory. The CPU affinity allowed logical CPUs 0–23. Docker mounted only the fresh checkout. I kept the devices and inference settings the same for each paired comparison.

## Environment

| Component | Tested version |
|---|---|
| Public base | nvcr.io/nvidia/tensorrt:24.02-py3, pinned digest in Dockerfile |
| NVIDIA driver | 570.133.07 |
| Python | 3.10.12 |
| CUDA / cuDNN / TensorRT | 12.3.2 / 9.0.0 / 8.6.3.1 |
| ONNX / ONNX Runtime GPU | 1.16.0 / 1.20.2 |
| CPU export | PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, Ultralytics 8.4.23 |
| Data and rendering | NumPy 1.26.4, Pillow 11.3.0, pycocotools 2.0.7, Matplotlib 3.10.7 |

The pinned checkpoint and COCO128 SHA-256 checks in [run.py](run.py) passed. The CLI creates a local TensorRT plan with a 1 GiB workspace limit and optimization level 3. The builder reported conversion limits for some FP16 weights. ONNX Runtime emitted convolution fallback warnings with DEFAULT. A separate profile of the raw detector assigned all 68 convolution nodes to CUDA with both DEFAULT and HEURISTIC. A provider assignment does not identify a specific convolution algorithm.

## What ran

1. I cloned the public validation branch over HTTPS. In the [first 80-class pass](results/cached), I used a fresh cache of public Python packages downloaded for this release. The official assets were fetched directly and checked. I ran doctor, demo and reproduce, then a two-image TensorRT demo. The second demo hit all four build caches. No earlier models or engines were used.
2. In another fresh clone I installed the public dependencies online with no preloaded Python cache. I ran the [72-class regression](results/72) against the public source at v1.4.0. The test verified the old source archive digest, re-exported the detector, checked graph equality, compiled both kernels and compared all 384 candidate arrays. Both runners used the same locally generated inputs, ONNX files and TensorRT plan. Their timing runs were sequential. The pairings and order reversals apply to the three backends within each run.
3. I cloned the public candidate at [6b5a99d](https://github.com/wufei-png/yolo-world-candidate-filter/commit/6b5a99de6879952fd1ab3ac99cc960c9bdb7b448) into another empty directory. The bootstrap fetched uv, Python packages, the checkpoint and COCO128 from public sources. I ran make doctor, make demo and make reproduce, then reused the generated models to annotate two images with TensorRT. The [80-class release data](results/80) come from this pass. No prior package directory, ONNX file or engine was supplied. The final documentation and measured outputs were added after the test.

The original container network failed to resolve PyPI. I retried with Linux host networking. The public NVIDIA base was downloaded once and reused by Docker. No private images, private libraries, pre-existing detector files or prebuilt TensorRT plans were mounted. The native installation instructions are an alternative. The full acceptance tests ran in Docker.

## What repeated

The first and final 80-class passes produced identical SHA-256 digests for the FP32 graph, mixed-precision graph and native filter. The ONNX Runtime predictions matched exactly across both passes on 128/128 images for each precision. TensorRT plans had different hashes. Each plan repeated its own results exactly across the two timed rounds. Rebuilding the plan gave the following differences.

| TensorRT, FP16 enabled | Public package cache | Fresh online install |
|---|---:|---:|
| Median detector + filter (ms) | 10.51 | 10.35 |
| Box AP on the labeled subset | 25.128 | 25.080 |
| Boxes after NMS, all images | 829 | 828 |

The two TensorRT builds returned the same set of post-NMS location and class IDs on 87 of 128 images. Of the 828 detections from the fresh build, 825 matched boxes from the first build using one-to-one class-aware IoU ≥ 0.50. These are cross-build comparisons. The [quality CSV](results/80/quality.csv) instead compares each backend with FP32 within the same run.

## Reading the files

Each directory contains only measurements or generated reports. Every detector latency sample starts after GPU upload and ends with ordered host candidates. JPEG throughput includes upload and NMS. The prompt experiment uses the same 80-class embeddings for every K. The historical 72-class regression zeros eight embeddings. Those two 72-class rows answer different questions.

Run `python3 ../../tools/summarize.py latency stages integrated study` inside results/80 to check the comparison sizes and rebuild scan-summary.csv. In results/72 run `python3 ../../tools/summarize.py latency legacy`. Measurements are in microseconds in the CSVs. The summary prints milliseconds for detector and filter latency, and reports nearest-rank P95. Use normal Python with assertions enabled.

## Additional checks

The TensorRT batch demo reused export, CUDA compilation, FP16 conversion and engine caches. A separate `make demo PROMPTS="bowl,broccoli"` run wrote its own cache directory and mapped the local predictions back to COCO indices 45 and 50. The GitHub workflow covers CPU checks. It does not certify an NVIDIA environment.
