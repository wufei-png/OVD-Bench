"""One reusable detector per model. Prompt staging is outside timed inference."""

import ctypes as c
from pathlib import Path
import numpy as np
import onnxruntime as ort


def ranked_rows(raw, count, cutoff=0.15):
    """Convert ranked xyxy to benchmark xywh. Column zero stores rank."""
    if (
        raw.shape != (1, 300, 6)
        or raw.dtype != np.float32
        or not np.isfinite(raw).all()
        or not 1 <= count <= 80
        or not 0 <= cutoff <= 1
    ):
        raise ValueError("Invalid ranked output")
    boxes = raw[0, :, :4]
    scores, labels = raw[0, :, 4:].T
    if (
        np.any(scores[1:] > scores[:-1])
        or scores[0] > 1
        or scores[-1] < 0
        or np.any(labels != np.floor(labels))
        or labels.min() < 0
        or labels.max() >= count
        or np.any(boxes[:, 2:] < boxes[:, :2])
    ):
        raise ValueError("Invalid TopK scores or class IDs")
    ranks = np.flatnonzero(scores >= np.float32(cutoff))
    rows = np.empty((len(ranks), 7), np.float32)
    rows[:, 0], rows[:, 1], rows[:, 2] = ranks, labels[ranks], scores[ranks]
    left, right = boxes[ranks, :2], boxes[ranks, 2:]
    rows[:, 3:5], rows[:, 5:] = (left + right) * 0.5, right - left
    return rows


class Runtime:
    def __init__(self, path, image, *, provider_options=None, profile=None):
        self.image = image
        self.path = Path(path)
        self.trt = self.path.suffix == ".plan"
        self.ranked = False
        if self.trt:
            import tensorrt as trt

            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(self.path.read_bytes())
            if self.engine is None:
                raise RuntimeError("Failed to deserialize engine")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("Failed to create TensorRT execution context")
            self.has_text = self.engine.num_io_tensors >= 3
            self.has_mask = self.engine.num_io_tensors == 4
            self.cuda = c.CDLL("libcudart.so.12")
            self.stream = c.c_void_p()
            if self.cuda.cudaStreamCreate(c.byref(self.stream)):
                raise RuntimeError("Cannot create stream")
        else:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            if profile:
                opts.enable_profiling = True
                opts.profile_file_prefix = str(profile)
            self.session = ort.InferenceSession(
                str(path),
                opts,
                providers=[
                    (
                        "CUDAExecutionProvider",
                        {
                            "cudnn_conv_algo_search": "HEURISTIC",
                            **(provider_options or {}),
                        },
                    )
                ],
            )
            if self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA required")
            outputs = self.session.get_outputs()
            if len(outputs) != 1:
                raise ValueError("Expected one production detector output")
            self.ranked = outputs[0].shape == [1, 300, 6]
            if self.ranked and [
                (item.name, item.shape) for item in self.session.get_inputs()
            ] != [("images", [1, 3, 1280, 1280]), ("text", [1, "classes", 512])]:
                raise ValueError("Ranked runtime requires a dynamic text graph")
            self.has_text = len(self.session.get_inputs()) >= 2
            self.has_mask = len(self.session.get_inputs()) == 3
        self.count = 0
        self.repeat = False
        self.mask = False
        self.last = None

    def bind(self, text, capacity=None, repeat=False, *, mask=False, image=None):
        if image is not None and image is not self.image:
            self.image = image
            self.count = 0
        batch = self.image.shape()[0]
        count = text.shape[1]
        capacity = count if capacity is None else capacity
        if (
            text.shape != (1, count, 512)
            or not 1 <= count <= capacity <= 80
            or text.dtype != np.float32
            or (mask and not self.has_mask)
            or (self.has_mask and capacity != 80)
            or (self.ranked and (batch != 1 or capacity != count or repeat))
        ):
            raise ValueError("Invalid text shape, capacity or attention mask")
        if (
            capacity == self.count
            and repeat == self.repeat
            and mask == self.mask
            and np.array_equal(self.last, text)
        ):
            return
        self.active = count
        shape = (1, 300, 6) if self.ranked else (batch, 4 + capacity, 33600)
        if self.count != capacity:
            self.output = ort.OrtValue.ortvalue_from_shape_and_type(
                shape, np.float32, "cuda", 0
            )
            if self.has_text:
                self.features = ort.OrtValue.ortvalue_from_shape_and_type(
                    (1, capacity, 512), np.float32, "cuda", 0
                )
        if self.has_text:
            from backends import upload

            host = np.zeros((1, capacity, 512), np.float32)
            host[:, :count] = text
            if repeat:
                host[:, count:] = text[:, :1]
            upload(self.features, host)
        if self.has_mask:
            keep = np.arange(80) < (count if mask else 80)
            self.keep = ort.OrtValue.ortvalue_from_numpy(
                keep.reshape(1, 1, 1, 1, 80), "cuda", 0
            )
        if self.trt:
            if not self.context.set_input_shape("images", tuple(self.image.shape())):
                raise ValueError("Unsupported image shape")
            if self.has_text:
                if not self.context.set_input_shape("text", (1, capacity, 512)):
                    raise ValueError("Unsupported text shape")
                self.context.set_tensor_address("text", self.features.data_ptr())
            if self.has_mask:
                self.context.set_tensor_address("keep", self.keep.data_ptr())
            missing = self.context.infer_shapes()
            if missing:
                raise ValueError(f"Unbound TensorRT shape inputs: {missing}")
            if tuple(self.context.get_tensor_shape("output0")) != shape:
                raise ValueError("Unexpected engine output")
            self.context.set_tensor_address("images", self.image.data_ptr())
            self.context.set_tensor_address("output0", self.output.data_ptr())
        else:
            self.io = self.session.io_binding()
            self.io.bind_ortvalue_input("images", self.image)
            if self.has_text:
                self.io.bind_ortvalue_input("text", self.features)
            if self.has_mask:
                self.io.bind_ortvalue_input("keep", self.keep)
            self.io.bind_ortvalue_output("output0", self.output)
        self.repeat = repeat
        self.mask = mask
        self.count = capacity
        self.last = text.copy()

    def run(self, workspace, *, batched=False):
        if self.trt:
            if not self.context.execute_async_v3(
                self.stream.value
            ) or self.cuda.cudaStreamSynchronize(self.stream):
                raise RuntimeError("TensorRT execution failed")
        else:
            self.session.run_with_iobinding(self.io)
            self.io.synchronize_outputs()
        if self.ranked:
            if batched:
                raise ValueError("Ranked runtime requires B=1")
            return ranked_rows(self.output.numpy(), self.active)
        if batched:
            return workspace.select_batch(self.output, self.active)
        return workspace.select(self.output, self.active)

    def close(self):
        if self.trt and self.stream:
            self.cuda.cudaStreamDestroy(self.stream)
            self.stream = None

    def final(self, workspace):
        from postprocess import nms

        rows = self.run(workspace)
        return rows if self.ranked else nms(rows)


def candidates(raw, count):
    if (
        raw.shape[0] != 1
        or raw.shape[2] != 33600
        or raw.shape[1] < count + 4
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Unexpected raw detector output")
    score = raw[0, 4 : 4 + count]
    cls = score.argmax(axis=0)
    best = score.max(axis=0)
    idx = np.flatnonzero(best >= np.float32(0.15))
    return np.column_stack((idx, cls[idx], best[idx], raw[0, :4][:, idx].T)).astype(
        np.float32
    )
