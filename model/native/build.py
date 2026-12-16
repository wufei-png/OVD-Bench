"""Build a local FP16-enabled TensorRT engine from the FP32 detector."""
import ctypes as c
from pathlib import Path

if __name__ == "__main__":
    lib = c.CDLL(str(Path("libbackend.so").resolve()))
    lib.build_engine.argtypes = [c.c_char_p, c.c_char_p]
    status = lib.build_engine(b"raw.onnx", b"detector.plan")
    if status:
        raise RuntimeError(f"TensorRT build failed at step {status}")
    print("Saved detector.plan")
