"""Build independent plans and replay the same images at both profile optima."""

import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
import subprocess
import sys
from time import perf_counter, perf_counter_ns

import numpy as np

from study_report import read, write


CONFIGS = {
    "world-opt5": ("world", 5),
    "yoloe-opt80": ("yoloe", 80),
    "world-static": ("world-static", None),
    "world-opt80": ("world", 80),
    "yoloe-opt5": ("yoloe", 5),
    "world-mask": ("world-mask", None),
}
TRIALS = (1, 2, 3)


def build_order():
    groups = list(CONFIGS)
    for trial in TRIALS:
        for group in groups:
            yield f"{group}-{trial}"
        groups = groups[2:] + groups[:2]


def configuration(plan):
    group, trial = plan.rsplit("-", 1)
    graph, optimum = CONFIGS[group]
    return dict(
        plan=plan,
        model=group.split("-")[0],
        group=group,
        trial=trial,
        graph=graph,
        optimum=optimum or "",
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph_path(root, graph):
    return (root if graph.startswith("world-") else Path(".")) / f"{graph}.onnx"


def build_all(root):
    import onnx
    from mask_export import add_mask, fix_text_size

    root.mkdir()
    for graph, transform in (("world-static", fix_text_size), ("world-mask", add_mask)):
        model = transform(onnx.load("world.onnx"))
        onnx.checker.check_model(model)
        onnx.save(model, graph_path(root, graph))
    records = []
    for index, plan in enumerate(build_order(), 1):
        config = configuration(plan)
        print("Building", index, plan, flush=True)
        start = perf_counter()
        subprocess.run([sys.executable, __file__, "single", root, plan], check=True)
        records.append(
            dict(
                order=index,
                **config,
                seconds=round(perf_counter() - start, 3),
                graph_sha256=digest(graph_path(root, config["graph"])),
                text_sha256=digest(Path(config["model"] + ".npy")),
                plan_sha256=digest(root / f"{plan}.plan"),
            )
        )
        write(root / "builds.csv", records)


def check_graphs(root):
    from verify import preprocess, session

    graphs = ("world", "world-static", "world-mask")
    nets = [session(str(graph_path(root, graph)), False) for graph in graphs]
    paths = sorted(Path("../80/images").glob("*.jpg"))
    if len(paths) != 128:
        raise ValueError("Expected COCO128")
    features = np.load("world.npy")
    for path in paths:
        inputs = dict(images=np.ascontiguousarray(preprocess(path)), text=features)
        reference = nets[0].run(None, inputs)[0]
        if not np.isfinite(reference).all():
            raise ValueError(path)
        for graph, net in zip(graphs[1:], nets[1:], strict=True):
            if graph == "world-mask":
                inputs["keep"] = np.ones((1, 1, 1, 1, 80), bool)
            np.testing.assert_array_equal(
                net.run(None, inputs)[0], reference, err_msg=f"{graph} {path}"
            )
    print(len(paths), "images with identical World FP32 outputs on CPU")


def settings():
    for model in ("world", "yoloe"):
        for count in (5, 80):
            plans = [
                plan
                for plan in build_order()
                if plan.startswith(model + "-")
                and (count == 80 or configuration(plan)["optimum"])
            ]
            yield model, count, plans


def schedule(names, plans):
    for repeat in range(6):
        for index, name in enumerate(names):
            shift = (repeat // 2 * len(names) + index) % len(plans)
            order = plans[shift:] + plans[:shift]
            if repeat % 2:
                order.reverse()
            for position, plan in enumerate(order):
                yield repeat, name, position, plan


def inspect_engine(net, plan, root, count):
    import tensorrt as trt

    optimum = configuration(plan)["optimum"]
    if optimum:
        shapes = net.engine.get_tensor_profile_shape("text", 0)
        if [tuple(shape) for shape in shapes] != [
            (1, width, 512) for width in (1, optimum, 80)
        ]:
            raise ValueError(f"Unexpected profile for {plan}: {shapes}")
    elif tuple(net.engine.get_tensor_shape("text")) != (1, 80, 512):
        raise ValueError(f"Expected static text for {plan}")
    if net.has_mask != (configuration(plan)["graph"] == "world-mask"):
        raise ValueError(f"Unexpected mask input for {plan}")
    inspector = net.engine.create_engine_inspector()
    inspector.execution_context = net.context
    info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    (root / f"{plan}-{count}.json").write_text(info)


def measure(root, model, count, plans, images, workspace):
    from backends import upload
    from compare import gpu
    from open_runtime import Runtime
    from precision_study import check_output

    features = np.load(model + ".npy")
    if features.shape != (1, 80, 512) or not np.isfinite(features).all():
        raise ValueError("Expected 80 finite embeddings")
    names = sorted(images)
    image = gpu(images[names[0]])
    nets, saved, times = {}, {}, []
    with ExitStack() as stack:
        for plan in plans:
            net = Runtime(root / f"{plan}.plan", image)
            stack.callback(net.close)
            net.bind(features[:, :count], mask=net.has_mask)
            inspect_engine(net, plan, root, count)
            nets[plan] = net
        for name in names:
            upload(image, images[name])
            for plan, net in nets.items():
                rows = net.run(workspace)
                check_output(net, [rows], count)
                saved[f"{plan}-{name}"] = rows.copy()
        for _ in range(5):
            for net in nets.values():
                net.run(workspace)
        for repeat, name, position, plan in schedule(names, plans):
            if position == 0:
                upload(image, images[name])
            net = nets[plan]
            start = perf_counter_ns()
            rows = net.run(workspace)
            elapsed = perf_counter_ns() - start
            np.testing.assert_array_equal(rows, saved[f"{plan}-{name}"])
            times.append(
                dict(
                    plan=plan,
                    k=count,
                    repeat=repeat,
                    image=name,
                    position=position,
                    candidates=len(rows),
                    ordered_us=elapsed / 1000,
                )
            )
    np.savez(root / f"{model}-{count}.npz", **saved)
    print(model, count, len(saved), "checked,", len(times), "timed", flush=True)
    return times


def collect(root):
    from path_b import Filter
    from verify import preprocess

    for plan, row in zip(build_order(), read(root / "builds.csv"), strict=True):
        config = configuration(plan)
        if (
            row["plan"] != plan
            or digest(root / f"{plan}.plan") != row["plan_sha256"]
            or digest(graph_path(root, config["graph"])) != row["graph_sha256"]
            or digest(Path(config["model"] + ".npy")) != row["text_sha256"]
        ):
            raise ValueError(f"Artifact mismatch for {plan}")
    images = {
        path.stem: np.ascontiguousarray(preprocess(path))
        for path in sorted(Path("../80/images").glob("*.jpg"))
    }
    if len(images) != 128:
        raise ValueError("Expected COCO128")
    calls = []
    with Filter() as workspace:
        for model, count, plans in settings():
            calls.extend(measure(root, model, count, plans, images, workspace))
    write(root / "calls.csv", calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "single", "collect", "check"])
    parser.add_argument("root", type=Path)
    parser.add_argument("plan", nargs="?", choices=list(build_order()))
    args = parser.parse_args()
    if args.action == "build":
        build_all(args.root)
    elif args.action == "check":
        check_graphs(args.root)
    elif args.action == "collect":
        collect(args.root)
    else:
        from vocab_trt import build

        if not args.plan:
            parser.error("single requires a plan name")
        config = configuration(args.plan)
        build(
            graph_path(args.root, config["graph"]),
            config["optimum"],
            output=args.root / f"{args.plan}.plan",
            detailed=True,
        )
