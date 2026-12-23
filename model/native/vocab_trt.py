"""Build FP16-enabled TensorRT 8.6 plans locally from the floating point graphs."""

import sys
from pathlib import Path


def build(path, opt, *, output=None, detailed=False):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(path.read_bytes()):
        raise ValueError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 1
    if detailed:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if net.get_input(0).shape[0] < 0:
        profile = builder.create_optimization_profile()
        profile.set_shape(
            "images", (1, 3, 1280, 1280), (opt, 3, 1280, 1280), (8, 3, 1280, 1280)
        )
        config.add_optimization_profile(profile)
    elif net.num_inputs == 2 and net.get_input(1).shape[1] < 0:
        profile = builder.create_optimization_profile()
        profile.set_shape("text", (1, 1, 512), (1, opt, 512), (1, 80, 512))
        config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(net, config)
    if not blob:
        raise RuntimeError("TensorRT build failed")
    out = output or path.with_suffix(f".opt{opt}.plan")
    out.write_bytes(bytes(blob))
    print(out, out.stat().st_size, flush=True)


if __name__ == "__main__":
    for path in sys.argv[2:]:
        build(Path(path), int(sys.argv[1]))
