"""Expose a shared keep mask at the four World attention maxima."""

import onnx
from onnx import TensorProto, helper

from attention import BLOCKS


def fix_text_size(model):
    text = next(value for value in model.graph.input if value.name == "text")
    text.type.tensor_type.shape.dim[1].dim_value = 80
    return model


def add_mask(model):
    graph = fix_text_size(model).graph
    graph.input.append(
        helper.make_tensor_value_info("keep", TensorProto.BOOL, [1, 1, 1, 1, 80])
    )
    graph.initializer.append(
        helper.make_tensor("excluded", TensorProto.FLOAT, [1] * 5, [-float("inf")])
    )
    targets = {f"/model.{block}/attn/ReduceMax" for block in BLOCKS}
    nodes = list(graph.node)
    del graph.node[:]
    for node in nodes:
        if node.name in targets:
            attrs = {
                attr.name: helper.get_attribute_value(attr) for attr in node.attribute
            }
            if node.op_type != "ReduceMax" or attrs.get("axes") != [-1]:
                raise ValueError("Unexpected attention reduction")
            targets.remove(node.name)
            name = node.name + "_masked"
            graph.node.append(
                helper.make_node("Where", ["keep", node.input[0], "excluded"], [name])
            )
            node.input[0] = name
        graph.node.append(node)
    if targets:
        raise ValueError(f"Missing attention reductions {targets}")
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    onnx.save(add_mask(onnx.load("world.onnx")), "world-mask.onnx")
