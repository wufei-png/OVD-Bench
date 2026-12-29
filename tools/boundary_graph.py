"""Audit both fixed-width World graphs and export taps for the VOC run."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from attention import BLOCKS
from mask_export import add_mask
from padding_study import observe
from paired import digest, require


def audit(model):
    nodes = {n.name: n for n in model.graph.node}
    weights = {w.name: list(w.dims) for w in model.graph.initializer}

    def attr(node, key):
        return next(
            helper.get_attribute_value(a) for a in node.attribute if a.name == key
        )

    def scalar(name):
        return numpy_helper.to_array(attr(nodes[name], "value")).item()

    def users(value):
        return sorted(
            n.name for n in nodes.values() if value in n.input and n.op_type != "Shape"
        )

    def chain(*names):
        for a, b in zip(names, names[1:]):
            require(nodes[a].output[0] in nodes[b].input, (a, b))

    require(users("text") == ["/Cast"] and attr(nodes["/Cast"], "to") == 1, "cast")
    chain("/Cast", "/Expand")
    expected = []
    sizes = []
    for block in BLOCKS:
        p = f"/model.{block}/attn/"
        mat = nodes[p + "gl/MatMul"]
        expected.append(mat.name)
        dims = weights[mat.input[1]]
        sizes.append(dims[1])
        require(dims[0] == 512 and weights[nodes[p + "gl/Add"].input[0]] == dims[1:], p)
        chain(
            "/Expand",
            *[
                p + s
                for s in (
                    "gl/MatMul",
                    "gl/Add",
                    "Reshape",
                    "Einsum",
                    "ReduceMax",
                    "Div",
                    "Add",
                    "Sigmoid",
                    "Mul",
                    "Unsqueeze_1",
                    "Mul_1",
                    "Reshape_3",
                )
            ],
        )
        require(
            attr(nodes[p + "Einsum"], "equation") == b"bmchw,bnmc->bmhwn"
            and attr(nodes[p + "ReduceMax"], "axes") == [-1],
            p,
        )
        require(
            scalar(p + "Constant_6") == 1
            and np.isclose(scalar(p + "Constant_5"), np.sqrt(32)),
            p,
        )
        for a, b in (
            ("gl/MatMul", "gl/Add"),
            ("gl/Add", "Reshape"),
            ("Reshape", "Einsum"),
            ("Einsum", "ReduceMax"),
        ):
            require(users(nodes[p + a].output[0]) == [p + b], p + a)
    base = "/model.22/"
    norm = base + "cv4.0/ReduceL2"
    expected.append(norm)
    require(attr(nodes[norm], "axes") == [-1], "norm")
    for level in range(3):
        p = base + f"cv4.{level}/"
        expected.append(p + "Div")
        chain("/Expand", p + "Div", p + "Einsum", p + "Mul", p + "Add")
        require(attr(nodes[p + "Einsum"], "equation") == b"bchw,bkc->bkhw", p)
    require(users(nodes["/Expand"].output[0]) == sorted(expected), "text coupling")
    require(scalar(base + "Constant_8") == 64, "regression split")
    chain(base + "Concat_6", base + "Slice_1", base + "Sigmoid", base + "Concat_12")
    return sizes


def build(path, out, key):
    model = onnx.load(path)
    sizes = audit(model)
    require(sizes == dict(s=[128, 64, 128, 256], m=[192, 96, 192, 288])[key], sizes)
    plain = out / (key + ".onnx")
    probe = out / (key + "-tap.onnx")
    add_mask(model)
    onnx.save(model, plain)
    if key == "s":
        require(
            digest(plain)
            == "fa8e4b314d98e547dd57bc310206fb9456b851048f4624d89db394896b321522",
            "s export",
        )
    observe(model)
    for suffix in ("Reshape_1", "Reshape_2"):
        for block in BLOCKS:
            node = next(
                n for n in model.graph.node if n.name == f"/model.{block}/attn/{suffix}"
            )
            model.graph.output.append(
                helper.make_tensor_value_info(
                    node.output[0], onnx.TensorProto.FLOAT, [None] * 5
                )
            )
    onnx.checker.check_model(model)
    onnx.save(model, probe)
    print(key, sizes, digest(plain), digest(probe))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("s", "m", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    for key in ("s", "m"):
        build(getattr(args, key), args.out, key)
