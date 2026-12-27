"""Expose shared or independent keep masks at the four World attention maxima."""

import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper

from attention import BLOCKS

SUBSETS = tuple(f"{value:04b}" for value in range(16))


def block_masks(active, subset):
    """Read bits in BLOCKS order. A one admits spare rows at this block."""
    if subset not in SUBSETS or not isinstance(active, int) or not 1 <= active <= 80:
        raise ValueError("Expected K in 1..80 and four binary switches")
    return {
        f"keep_{block}": (np.arange(80) < (80 if bit == "1" else active)).reshape(
            1, 1, 1, 1, 80
        )
        for block, bit in zip(BLOCKS, subset, strict=True)
    }


def fix_text_size(model):
    text = next(value for value in model.graph.input if value.name == "text")
    text.type.tensor_type.shape.dim[1].dim_value = 80
    return model


def add_mask(model, *, independent=False):
    graph = fix_text_size(model).graph
    names = [f"keep_{block}" for block in BLOCKS] if independent else ["keep"]
    for name in names:
        graph.input.append(
            helper.make_tensor_value_info(name, TensorProto.BOOL, [1, 1, 1, 1, 80])
        )
    graph.initializer.append(
        helper.make_tensor("excluded", TensorProto.FLOAT, [1] * 5, [-float("inf")])
    )
    targets = {
        f"/model.{block}/attn/ReduceMax": f"keep_{block}" if independent else "keep"
        for block in BLOCKS
    }
    nodes = list(graph.node)
    if independent:
        reductions = [
            node.name
            for node in nodes
            if node.op_type == "ReduceMax" and "/attn/" in node.name
        ]
        if reductions != list(targets):
            raise ValueError(f"Unexpected attention blocks {reductions}")
        einsums = {
            node.name: node.output[0] for node in nodes if node.op_type == "Einsum"
        }
    del graph.node[:]
    for node in nodes:
        if node.name in targets:
            attrs = {
                attr.name: helper.get_attribute_value(attr) for attr in node.attribute
            }
            if node.op_type != "ReduceMax" or attrs.get("axes") != [-1]:
                raise ValueError("Unexpected attention reduction")
            if independent and node.input[0] != einsums.get(
                node.name.replace("ReduceMax", "Einsum")
            ):
                raise ValueError(f"Unexpected attention input {node.name}")
            keep = targets.pop(node.name)
            name = node.name + "_masked"
            graph.node.append(
                helper.make_node("Where", [keep, node.input[0], "excluded"], [name])
            )
            node.input[0] = name
        graph.node.append(node)
    if targets:
        raise ValueError(f"Missing attention reductions {targets}")
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    onnx.save(
        add_mask(onnx.load("world.onnx"), independent=args.independent),
        "world-blocks.onnx" if args.independent else "world-mask.onnx",
    )
