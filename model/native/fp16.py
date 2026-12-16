"""Convert raw.onnx to FP16 internally, preserving the FP32 API."""

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16


def convert(source, output):
    model = convert_float_to_float16(onnx.load(source), keep_io_types=True)
    # The converter may append casts after their consumers.
    available = {x.name for x in [*model.graph.input, *model.graph.initializer]}
    nodes = list(model.graph.node)
    del model.graph.node[:]
    while nodes:
        ready = [n for n in nodes if all(not x or x in available for x in n.input)]
        if not ready:
            raise RuntimeError("Unresolved graph dependencies")
        model.graph.node.extend(ready)
        available.update(x for n in ready for x in n.output)
        nodes = [n for n in nodes if n not in ready]
    onnx.checker.check_model(model)
    onnx.save(model, output)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        convert(sys.argv[1] + ".onnx", sys.argv[1] + "-half.onnx")
    else:
        convert("raw.onnx", "half.onnx")
