"""Save one raw T4 output per JPEG to use as the correctness reference."""
from pathlib import Path
from verify import preprocess, reference, session

if __name__ == "__main__":
    files = sorted(Path("images").glob("*.jpg"))
    if len(files) != 128:
        raise ValueError("Expected 128 JPEGs")
    Path("raw").mkdir(exist_ok=True)
    model = session("raw.onnx", True)
    for path in files:
        tensor = model.run(["output0"], {"images": preprocess(path)})[0]
        print(path.stem, len(reference(tensor)))
        tensor.tofile(Path("raw") / (path.stem + ".bin"))
