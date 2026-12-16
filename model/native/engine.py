"""Fixed-address I/O for a single CUDA stream and one image at a time."""
import numpy as np
import onnxruntime as ort

from path_b import SHAPE


class Detector:
    def __init__(self, image, algorithm="DEFAULT", graph=False, path="raw.onnx"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        ep = "CUDAExecutionProvider"
        config = {"cudnn_conv_algo_search": algorithm,
                  "enable_cuda_graph": "1" if graph else "0"}
        self.session = ort.InferenceSession(path, options, providers=[(ep, config)])
        actual = self.session.get_provider_options().get(ep, {})
        if (actual.get("cudnn_conv_algo_search") != algorithm or
                (actual.get("enable_cuda_graph") == "1") != graph):
            raise RuntimeError(f"Requested CUDA provider configuration unavailable: {actual}")
        self.image = image
        self.output = ort.OrtValue.ortvalue_from_shape_and_type(SHAPE, np.float32, "cuda", 0)
        self.io = self.session.io_binding()
        self.io.bind_ortvalue_input("images", image)
        self.io.bind_ortvalue_output("output0", self.output)

    def run(self, workspace, mode="mapped"):
        self.session.run_with_iobinding(self.io)
        self.io.synchronize_outputs()
        return workspace.run(self.output, mode)
