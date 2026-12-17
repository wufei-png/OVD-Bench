# Run the native CUDA path on a T4

For mixed precision, TensorRT and the image pipeline including NMS, see [the precision guide](PRECISION.md).

The FP32 detector below runs in ONNX Runtime. Its full FP32 output stays in a preallocated GPU buffer. The CUDA kernel in [filter.cu](filter.cu) scans the active score rows, returns qualifying records and restores their original order on the host. The examples stop before NMS.

For the [paired comparison through CPU NMS](../../ROWS.md), run `make rows` from the repository root. In `Filter.run`, `selected` copies the four coordinate rows and the first K score rows in a single transfer into a reusable pinned buffer. It uses the same CPU scan as `contiguous`, which copies all 84 rows. K comes from the compiled filter. Neither mode gathers scattered class IDs.

## Build and run

Start with the [model setup](../README.md). If you used make fetch, copy .work/yolov8s-worldv2.pt to model/ and link .work/80/images to model/images before running the manual commands. Use the current checkout for the selected-row mode. The original fixed benchmark is also available at v1.5.0. For local export, use the CPU environment described there and the official yolov8s-worldv2.pt file. From the model directory run the following commands.

```sh
cd native
export PYTHONPATH=..
python export_variants.py ../yolov8s-worldv2.pt
```

This builds all eight graphs for the comparisons. If you only want the native path, run the standard converter with --raw and copy yolov8s-worldv2-coco80-1280-raw.onnx to raw.onnx in this directory instead. No weights are included.

For inference use an environment with NumPy, Pillow and ONNX Runtime GPU matched to your CUDA and cuDNN libraries. I used Python 3.10, NumPy 1.26.4, Pillow 11.3.0, ONNX Runtime 1.20.2 CUDA, nvcc 12.3 and driver 570.133.07. The example build targets a T4 and a Haswell-capable x86 CPU. Change both architecture flags as needed. Use one visible CUDA device. The default workspace requires mapped host memory.

```sh
export PYTHONPATH=..
nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler=-fPIC,-march=haswell --shared filter.cu -o libfilter.so
python detect.py ../images/000000000009.jpg
```

Each JSON line contains a file name and rows of [location, class, score, center x, center y, width, height]. The [model guide](../README.md) describes the input coordinates and preprocessing. In Python, keep the input and output OrtValues alive until the synchronized call finishes. Filter.run returns a borrowed NumPy view. Copy it before the next call or closing the workspace. Use one caller per workspace. The workspace allocates each buffer on first use and retains it until close. A mapped-only run skips the full host copy buffer, CPU scan arrays and device-side candidate array.

For the mapped path alone, the workspace now requests 940,800 bytes of pinned host memory and a four-byte device counter. The old workspace requested 12,230,400 pinned bytes and 940,804 device bytes even for that mode. These are allocation sizes for the filter only. They exclude the detector, CUDA context, allocator overhead and other host allocations. The four-way runtime test used the original workspace. The two-way repeat used on-demand allocation.

## Choose a detector configuration

The default uses cuDNN DEFAULT, fixed input and output addresses and the mapped CUDA filter. The following command opts into the fastest combination I measured on a T4. Use the raw detector output with this path. The dynamic-size combined ONNX output is a separate option.

```sh
python detect.py --conv-search HEURISTIC --cuda-graph ../images/*.jpg
```

To try the convolution change alone, omit --cuda-graph. To keep DEFAULT and try graph replay, omit --conv-search HEURISTIC. Graph capture applies to the detector only and costs extra on the first run. Use one caller per session and a compatible CUDA provider. The program checks the provider settings and raises an error if the requested configuration is unavailable.

HEURISTIC produced small FP32 differences. If scores near 0.15 affect your application, test your own images before switching. Neither option changes the checkpoint, vocabulary or filter rule.

## Compare runtime settings

With the JPEGs in ../images, run these commands from model/native. They need raw.onnx and libfilter.so. The four-session comparison uses more GPU memory than a single detector.

```sh
export PYTHONPATH=..
python compare_runtime.py --images ../images > local-runtime4.csv
python compare_runtime.py --images ../images --variants default,heuristic > local-final2.csv
python summary.py local-runtime4.csv 2
python summary.py local-final2.csv 2
```

Each variant sees the same GPU image. The order rotates by image and reverses in the second round. Each run warms up 12 times per variant. The clock covers the detector and mapped filter through ordered host candidates. Image upload, capture, preprocessing, output validation and NMS are outside the timer.

In the [four-way CSV](runtime4.csv) and [two-way repeat](final2.csv), same_ids checks candidate count and ordered location/class pairs against DEFAULT for the same image and round. The exact column compares all seven fields. Maximum score and coordinate differences are reported only when the ordered IDs match. Check those columns separately from the timing summary. The comparison records differences so they remain visible.

## Repeat the original filtering measurements

Unpack COCO128 as in the [image example](../README.md), with 128 JPEGs in model/images. Start with an empty raw directory. Allow about 1.4 GiB for the reference outputs. Run in model/native in the GPU environment.

```sh
ln -s ../images images
python tensors.py
python check.py
python compare.py --warmup 24 --rounds 6 --modes copy,strided,contiguous,allocate,reuse,pinned,mapped,two_pass,mapped_two_pass,four_way,four_way_128,orig,v1,squeeze,v11 > local-filter.csv
python compare.py --images images --warmup 6 --rounds 2 --modes copy,strided,contiguous,allocate,reuse,mapped,full-orig,full-v1,full-v11 > local-detector.csv
python compare.py --images images --warmup 12 --rounds 4 --modes contiguous,mapped,full-v11 > local-repeat.csv
python summary.py local-filter.csv 6
python summary.py local-detector.csv 2
python summary.py local-repeat.csv 4
```

For each image the scripts rotate the first variant, then reverse the order on the next round. Every measured run must match a NumPy scan of the saved output before the row is written. Discard partial CSVs if a run fails. Exact FP32 equality across detector runs can depend on the runtime, hardware and convolution algorithm. The verifier uses DEFAULT cuDNN algorithm search.

The filter sweep starts with the raw tensor already on the GPU. The other runs start with a preprocessed GPU image and include detector inference. Each timer stops with ordered CPU candidates, including any synchronization needed for readback. Binding setup, upload, image decoding, correctness checks, NMS and video I/O are outside the timer. In native modes the preallocated detector output is shared across calls. The allocate mode allocates the candidate buffer and count per call. It does not reallocate the detector output.

For the first nine-way detector comparison, the Python wrapper built a NumPy view per call. The final wrapper caches the view and slices it to the returned count. The isolated filter sweep and the three-way repeat used this final wrapper. The graphs, candidate rules and original kernel modes are unchanged. The historical nine-way run used six warm-up passes per path. All CSV files retain every timed sample.

[Results and interpretation](../../FIXED.md) · [Filter sweep](filter.csv) · [Nine-way detector run](detector.csv) · [Three-way repeat](repeat.csv)
