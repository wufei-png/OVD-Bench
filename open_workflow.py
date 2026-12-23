"""Runtime vocabulary experiments, with separate artifacts from the COCO80 release."""

import os
import sys
from time import time_ns


def open_workflow(args, paths, base, native, call, py, stage, compile_cuda):
    from prompts import COUNTS
    from open_setup import prepare, evaluation_data
    from prompts import validate

    action = args.action
    if args.pad and action != "open-demo":
        raise ValueError("--pad is only supported by open-demo")
    if action == "open-demo":
        for phrases in args.words or ["person,bowl,broccoli"]:
            validate(phrases.split(","))
    root = base / "open"
    root.mkdir(exist_ok=True)
    os.chdir(root)
    extras = root / "extra"
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(root), str(extras), os.environ["PYTHONPATH"]]
    )
    sys.path[:0] = [str(root), str(extras)]
    uv = base / "tools/bin/uv"
    if uv.exists() and not (extras / ".ready").exists():
        call(
            uv,
            "pip",
            "install",
            "--index-url",
            "https://pypi.org/simple",
            "--target",
            extras,
            "--no-deps",
            "ftfy==6.3.1",
            "wcwidth==0.2.13",
            "regex==2024.11.6",
            "tqdm==4.67.1",
            "lvis==0.5.3",
        )
        (extras / ".ready").touch()
    stage("native", ["filter-80.so"], lambda: compile_cuda(80))
    tags = (
        [args.model] if action in ("open-demo", "open-freeze") else ["world", "yoloe"]
    )
    if action in ("open-padding-precision", "open-batch"):
        study = "batch" if action == "open-batch" else "padding"
        opt = 4 if study == "batch" else 5
        graphs = []
        for tag in tags:
            prepare(tag)
            name = tag + ("-batch" if study == "batch" else "")
            options = ["--batch"] if study == "batch" else []
            stage(name, [name + ".onnx"], lambda: py("vocab_export.py", tag, *options))
            graphs.append(name)
        if study == "padding":
            stage("world-mask", ["world-mask.onnx"], lambda: py("mask_export.py"))
            graphs.append("world-mask")
        for name in graphs:
            stage(name + "-half", [name + "-half.onnx"], lambda: py("fp16.py", name))
            stage(
                f"{name}-trt-{opt}",
                [f"{name}.opt{opt}.plan"],
                lambda: py("vocab_trt.py", str(opt), name + ".onnx"),
            )
        py("prompts.py")
        for tag in tags:
            for backend in ("ort32", "ort16", "trt16"):
                py("precision_study.py", study, tag, backend)
        py("study_report.py", study)
        if study == "batch":
            call(sys.executable, base.parent / "tools/batch_plot.py", study)
        return
    for tag in tags:
        prepare(tag)
        stage(tag, [tag + ".onnx"], lambda: py("vocab_export.py", tag))
        if action in ("open-bench", "open-pair") or (
            action == "open-demo" and args.backend == "ort16"
        ):
            stage(tag + "-half", [tag + "-half.onnx"], lambda: py("fp16.py", tag))
        trt = action in ("open-bench", "open-profiles", "open-pair") or (
            action in ("open-demo", "open-eval") and args.backend == "trt16"
        )
        if trt:
            for opt in [5, 80] if action == "open-profiles" else [5]:
                stage(
                    f"{tag}-trt-{opt}",
                    [f"{tag}.opt{opt}.plan"],
                    lambda: py("vocab_trt.py", str(opt), tag + ".onnx"),
                )
    if action == "open-freeze":
        if not args.words or len(args.words) != 1:
            raise ValueError("Pass exactly one --words list")
        return py(
            "freeze.py", args.model, args.words[0], base / "80/images/000000000009.jpg"
        )
    if action == "open-demo":
        options = [
            item
            for group in args.words or ["person,bowl,broccoli"]
            for item in ("--words", group)
        ]
        if args.pad:
            options.extend(["--pad", args.pad])
        return py(
            "vocab_demo.py",
            "--model",
            args.model,
            "--backend",
            args.backend,
            *options,
            *(paths or [base / "80/images/000000000009.jpg"]),
        )
    py("prompts.py")
    if action == "open-rebuilds":
        folder = root / f"rebuilds-{time_ns()}"
        py("rebuilds.py", "build", folder)
        py("rebuilds.py", "collect", folder)
        py("rebuild_report.py", folder)
        return call(sys.executable, base.parent / "tools/rebuild_plot.py", folder)
    if action == "open-pair":
        py("head_to_head.py")
        return call(sys.executable, base.parent / "tools/open_results.py")
    if action == "open-sensitivity":
        py("sensitivity.py")
        os.environ["PROMPTS"] = "1"
        return py("person_eval.py")
    if action in ("open-check", "open-deploy", "open-padding"):
        files = [
            f"{m}-{mode}-{k}.onnx"
            for m in tags
            for k in COUNTS
            for mode in (["exact", "frozen", "fold"] if k in (5, 80) else ["exact"])
        ]
        stage("deployment", files, lambda: py("deployment.py"))
        if action == "open-padding":
            py("padding.py")
            return call(sys.executable, base.parent / "tools/open_results.py")
        if action == "open-check":
            return py("check_open.py", "../80/images")
    if action == "open-eval":
        if args.backend == "trt16":
            print("Evaluating with the opt5 profile", flush=True)
        evaluation_data()
        py("vocab_eval.py", "prepare")
        suffix = {"ort32": ".onnx", "ort16": "-half.onnx", "trt16": ".opt5.plan"}[
            args.backend
        ]
        for tag in tags:
            if args.backend == "ort16":
                stage(tag + "-half", [tag + "-half.onnx"], lambda: py("fp16.py", tag))
            for dataset in ("coco", "lvis"):
                py("vocab_eval.py", "infer", dataset, tag, suffix)
                py("vocab_eval.py", "score", dataset, tag)
        return
    section = {
        "open-bench": "precision",
        "open-deploy": "deployment",
        "open-profiles": "profiles",
        "open-ort": "ort",
    }[action]
    for tag in tags:
        if action == "open-ort":
            stage(tag + "-half", [tag + "-half.onnx"], lambda: py("fp16.py", tag))
        py("vocab_bench.py", tag, section)
        if section in ("precision", "ort"):
            for k in COUNTS:
                os.environ["PROMPTS"] = str(k)
                py(
                    "quality.py",
                    "--images",
                    "../80/images",
                    "--labels",
                    "../80/labels",
                    "--data",
                    f"{tag}-{section}-{k}.npz",
                    csv=f"{tag}-{section}-{k}.csv",
                )
            os.environ["PROMPTS"] = "80"

    call(sys.executable, base.parent / "tools/open_results.py")
