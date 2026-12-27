"""CUDA filtering on a synchronized, GPU-resident ONNX Runtime output."""

import ctypes as c
from operator import index
from pathlib import Path

import numpy as np

MODES = (
    "copy",
    "strided",
    "contiguous",
    "allocate",
    "reuse",
    "pinned",
    "mapped",
    "two_pass",
    "mapped_two_pass",
    "four_way",
    "four_way_128",
    "selected",
)
SHAPE = (1, 84, 33600)
MAX_BATCH = 8


class Filter:
    """One workspace per caller, on CUDA device 0 in the current process."""

    def __init__(self, count=None):
        from vocabulary import K

        n = K if count is None else count
        file = Path.cwd() / f"filter-{n}.so"
        self.lib = lib = c.CDLL(
            str(file if file.exists() else Path(__file__).with_name("libfilter.so"))
        )
        if lib.active_classes() != n:
            raise ValueError(f"Rebuild the CUDA filter for {n} classes")
        lib.create_filter.argtypes = [c.POINTER(c.c_void_p)]
        lib.run_filter.argtypes = [
            c.c_void_p,
            c.c_void_p,
            c.c_int,
            c.POINTER(c.c_int),
            c.POINTER(c.POINTER(c.c_float)),
        ]
        lib.destroy_filter.argtypes = [c.c_void_p]
        lib.destroy_filter.restype = None
        self._views = {}
        self._ptr = c.POINTER(c.c_float)()
        self._count = c.c_int()
        self.handle = c.c_void_p()
        self.check(lib.create_filter(c.byref(self.handle)))

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"CUDA filter failed with status {status}")

    def run(self, value, mode):
        """Return a view valid until the next call or close. Copy to retain."""
        if (
            not self.handle
            or tuple(value.shape()) != SHAPE
            or value.device_name().lower() != "cuda"
            or value.data_type() != "tensor(float)"
        ):
            raise ValueError("Expected open workspace and CUDA FP32 [1,84,33600]")
        ptr, count = self._ptr, self._count
        self.check(
            self.lib.run_filter(
                self.handle,
                value.data_ptr(),
                MODES.index(mode),
                c.byref(count),
                c.byref(ptr),
            )
        )
        return self._view(ptr, count)

    @property
    def selected_count(self):
        return self._count.value

    def select(self, value, active):
        """Select from a contiguous [1, 4+capacity, 33600] CUDA tensor."""
        shape = value.shape()
        if (
            not self.handle
            or len(shape) != 3
            or shape[0] != 1
            or shape[2] != 33600
            or not 1 <= active <= shape[1] - 4 <= 80
            or value.device_name().lower() != "cuda"
            or value.data_type() != "tensor(float)"
        ):
            raise ValueError("Invalid CUDA scores or vocabulary size")
        self.lib.run_open.argtypes = self.lib.run_filter.argtypes
        ptr, count = self._ptr, self._count
        self.check(
            self.lib.run_open(
                self.handle, value.data_ptr(), active, c.byref(count), c.byref(ptr)
            )
        )
        return self._view(ptr, count)

    def select_batch(self, value, active, threshold=0.15):
        """Return one borrowed candidate array per image, valid until reuse or close."""
        shape = value.shape()
        active = index(active)
        if (
            not self.handle
            or len(shape) != 3
            or not 1 <= shape[0] <= MAX_BATCH
            or shape[2] != SHAPE[2]
            or not 1 <= active <= shape[1] - 4 <= 80
            or not 0 <= threshold <= 1
            or value.device_name().lower() != "cuda"
            or value.data_type() != "tensor(float)"
        ):
            raise ValueError("Invalid CUDA batch, vocabulary size or score threshold")
        batch = shape[0]
        counts = (c.c_int * batch)()
        self.lib.run_batch.argtypes = [
            c.c_void_p,
            c.c_void_p,
            c.c_int,
            c.c_int,
            c.c_int,
            c.c_float,
            c.POINTER(c.c_int),
            c.POINTER(c.POINTER(c.c_float)),
        ]
        self.check(
            self.lib.run_batch(
                self.handle,
                value.data_ptr(),
                batch,
                shape[1] - 4,
                active,
                threshold,
                counts,
                c.byref(self._ptr),
            )
        )
        rows = np.ctypeslib.as_array(self._ptr, shape=(batch, SHAPE[2], 7))
        return [image[:count] for image, count in zip(rows, counts, strict=True)]

    def _view(self, ptr, count):
        address = c.addressof(ptr.contents)
        if address not in self._views:
            self._views[address] = np.ctypeslib.as_array(ptr, shape=(SHAPE[2], 7))
        return self._views[address][: count.value]

    def close(self):
        if self.handle:
            self.lib.destroy_filter(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
