# YOLO-World on a T4

Use the official 80 embedded COCO classes by default. The detector always has 80 slots. The 72-class preset is for comparison with [v1.4.0](https://github.com/wufei-png/yolo-world-candidate-filter/tree/v1.4.0).

## Quick start

Linux x86-64, Docker with NVIDIA Container Toolkit, make and one NVIDIA GPU. Use GPU=1 or a GPU UUID to select another device. Leave at least 25 GB free for image layers, packages, engine building and outputs.

```sh
git clone https://github.com/wufei-png/yolo-world-candidate-filter.git
cd yolo-world-candidate-filter
make doctor
make demo
make reproduce
make regression PROMPTS=72
```

Use `make demo BACKEND=ort16` or `make demo BACKEND=trt16` for mixed precision. Place images under the checkout and use `make demo ARGS="--images samples"` or specify individual files. Results go to .work/80/demo and .work/80/report. Use `make study` to run only the prompt study and its prerequisites. Converted models and engines stay local. Use `ARGS=--force` to rebuild cached stages.

The native alternative needs Python 3.10, NVIDIA TensorRT 8.6, CUDA 12 with nvcc, cuDNN 8, curl and g++. Install the packages with `python3 -m pip install -r requirements.txt`, expose the SDK library directories through LD_LIBRARY_PATH and set CUDA_HOME and TRT_ROOT to the respective SDK prefixes. Run `make demo NATIVE=1` and `make reproduce NATIVE=1` with one visible GPU.

Use the project under [AGPL-3.0](LICENSE). See [Ultralytics licensing](https://www.ultralytics.com/license) for the upstream model. Dataset images retain their individual licenses. No model weights are redistributed.
