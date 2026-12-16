"""Single-image inference with identical FP32 device buffers and native filtering."""
import ctypes as c
from pathlib import Path

import numpy as np
import onnxruntime as ort

from engine import Detector
from path_b import SHAPE

NAMES = ("ort32", "ort16", "trt16")


def upload(image, host):
    image.update_inplace(host)
    # The TensorRT stream is nonblocking and separate from the upload stream.
    status = _sync()
    if status:
        raise RuntimeError(f"Input synchronization failed: {status}")


_sync = c.CDLL("libcudart.so.12").cudaDeviceSynchronize
_sync.argtypes = []


class TensorRT:
    def __init__(self, image):
        self.image = image
        self.output = ort.OrtValue.ortvalue_from_shape_and_type(SHAPE, np.float32, "cuda", 0)
        self.lib = lib = c.CDLL(str(Path("libbackend.so").resolve()))
        lib.open_engine.argtypes = [c.c_char_p, c.c_void_p, c.c_void_p]
        lib.open_engine.restype = c.c_void_p
        lib.infer.argtypes = [c.c_void_p]
        lib.close_engine.argtypes = [c.c_void_p]
        lib.close_engine.restype = None
        self.handle = lib.open_engine(b"detector.plan", image.data_ptr(), self.output.data_ptr())
        if not self.handle:
            raise RuntimeError("Could not open local TensorRT engine")

    def run(self, workspace):
        status = self.lib.infer(self.handle)
        if status:
            raise RuntimeError(f"TensorRT execution failed: {status}")
        return workspace.run(self.output, "mapped")

    def close(self):
        if self.handle:
            self.lib.close_engine(self.handle)
            self.handle = None


def backend(name, image, stack):
    if name == "trt16":
        model = TensorRT(image)
        stack.callback(model.close)
        return model
    if name in ("ort32", "ort16"):
        path = "raw.onnx" if name == "ort32" else "half.onnx"
        return Detector(image, "HEURISTIC", graph=True, path=path)
    raise ValueError(name)
