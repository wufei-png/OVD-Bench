# Compare FP32, mixed precision and pipelined image batches on a T4

These are manual instructions. The release workflow uses `make fetch` to place images and labels under .work/80 and coco128.zip under .work. For a manual run, copy or link these paths into the working directory as needed. See [the automated workflow](../../REPRODUCE.md).

Start with the [native guide](README.md). In model/native you need raw.onnx from the official checkpoint, libfilter.so built for your GPU, and the COCO128 JPEGs in images. Use one visible GPU. Run all commands below in model/native with PYTHONPATH set to its parent. If you unpacked the images in model/images, create a symlink with `ln -s ../images images` once. Keep the original images in filename order when comparing runs.

## Build locally

I ran the ONNX conversion with Python 3.10, onnx 1.16.0 and onnxruntime-gpu 1.20.2. For the runtime tests I used NumPy 1.26.4 and Pillow 11.3.0. The ONNX FP16 converter keeps the image and detector output tensors in FP32 and inserts casts. Some operators retain FP32.

```sh
export PYTHONPATH=..
python fp16.py
```

I used TensorRT 8.6.3 with CUDA 12 on Linux x86-64. The example uses that release's C++ API. Set TRT_ROOT to the SDK directory containing include and lib, and adjust CUDA_HOME for your system. Use headers and libraries from the same SDK. Build the engine on the target GPU. Only load plans you built or trust.

```sh
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$TRT_ROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
g++ -std=c++17 -O3 -shared -fPIC -I"$CUDA_HOME/include" -I"$TRT_ROOT/include" \
  trt.cpp -L"$TRT_ROOT/lib" -L"$CUDA_HOME/lib64" -lnvinfer -lnvinfer_plugin \
  -lnvonnxparser -lcudart -o libbackend.so
python build.py
```

The builder reads raw.onnx and writes detector.plan with FP16 enabled, optimization level 3 and a 1 GiB workspace limit. TensorRT selects the precision of individual operations. Both ONNX and TensorRT use a fixed batch of one and FP32 input and output buffers. The same mapped CUDA filter selects one class from the active scores at each location, including scores equal to 0.15.

## Process an image batch

```sh
python batch_detect.py --backend trt16 --workers 2 images/*.jpg > detections.jsonl
```

Choose ort32 for the previous FP32 reference or ort16 for the mixed-precision ONNX file. The two ONNX paths use HEURISTIC and CUDA Graph replay. They do not need the TensorRT build. All paths require CUDA and libfilter.so.

Set --workers 0 for serial processing. A positive number sets the size of the JPEG and preprocessing pool. One thread owns GPU execution, and a separate CPU thread runs class-aware NMS with IoU 0.45. A bounded queue keeps later images moving while the GPU works on the current image. Results follow input order. The filter returns a borrowed view, so each result is copied before reuse. Boxes use the same [padded input coordinates](../README.md) as the other examples.

## Reproduce the measurements

```sh
python precision.py > local-latency.csv
python summary.py local-latency.csv 2 --per-variant-counts
python pipeline.py > local-throughput.csv
```

For ONNX alone pass --backends ort32 ort16 to both benchmark scripts. Run them separately on an idle GPU. Multiple simultaneous sessions in the latency comparison require more device memory than one detector.

The latency run rotates the first backend by image and reverses the order in the second round. Each backend gets 12 warm-ups. The clock starts after input upload and synchronization and stops at ordered host candidates. It includes the mapped filter and excludes NMS, engine building, graph capture, JPEG decoding and preprocessing. Each warm-up compares the native result to a NumPy scan of the same detector tensor. The second round checks repeatability against each backend's own first round. Cross-backend differences are expected.

The throughput run times all 128 JPEGs as one batch of sequential GPU invocations, including file reads, letterboxing, upload, inference, filtering, copies, CPU NMS, thread pool setup and draining. Each backend warms up on 12 images first. Worker counts run in forward then reverse order. The timers exclude JSON serialization and checks. Every output must match the serial output of the same backend, including order. This is a warm file-cache test. There is no video capture or decoding.

The pipeline reuses a bounded set of host FP32 tensors and writes the resized image directly into the padded CHW input. The serial version uses one slot. The threaded path uses at most one more slot than preprocessing workers. I checked all 128 input tensors against the previous letterbox routine. The [preliminary run](initial-throughput.csv) used a fresh input allocation for each image and had large host-side timing swings. I did not use it to estimate the effect of buffer reuse.

## Check the predictions

The latency script writes candidates.npz. The evaluation uses the [COCO128 archive](../../REPRODUCE.md) and pycocotools 2.0.7. Run the following in model/native with coco128.zip in model.

```sh
unzip -jo ../coco128.zip '*/labels/train2017/*.txt' -d labels
python quality.py > local-quality.csv
```

The candidate and post-NMS counts cover 128 images. The ID columns count images with exactly the same set of (location, class) pairs as ort32. The lost and added columns count candidate ID changes before NMS. Near-cutoff counts changes with a retained score at least 0.15 and below 0.16. For matched_iou50, walk post-NMS boxes in descending score order. Pair each with the highest-IoU unused FP32 box of the same class if IoU is at least 0.50, using the padded coordinates. This measures agreement with FP32. AP separately evaluates predictions against ground truth. The evaluation maps boxes back to the original image, clips to image boundaries and excludes degenerate boxes. It uses the 126 images with matching YOLO label files. Images 250 and 508 lack a matching file. Of the 80 COCO categories, 71 have ground truth here, with 929 boxes in total. The label files contain no crowd flags. All labels are treated as non-crowd.

AP uses COCOeval box IoU thresholds from 0.50 through 0.95 and a maximum of 100 detections per image per category. Scores below 0.15 have already been discarded. The subset and threshold limit what these results tell us about general accuracy.
