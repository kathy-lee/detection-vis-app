"""ONNX Runtime on the GPU (CUDA execution provider), FP32 or FP16.

FP16 is made at load time from the bundle's one FP32 model.onnx, keeping the graph's input
and outputs in FP32, so the pre- and post-processing are the same for both precisions.
Outputs land in host buffers allocated once and reused by every run(): the time of run()
includes the copies to and from the GPU, and it returns only when the results are on the
host."""
import logging
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

from radar_detector.errors import BackendError

logger = logging.getLogger(__name__)

PRECISIONS = ("fp32", "fp16")

# Load the CUDA and cuDNN libraries the onnxruntime-gpu[cuda,cudnn] extras installed as pip
# packages; without this the CUDA provider looks only on the system library path.
if hasattr(onnxruntime, "preload_dlls"):
    onnxruntime.preload_dlls()


def _shape(value_info):
    return tuple(d.dim_value for d in value_info.type.tensor_type.shape.dim)


class OnnxBackend:
    def __init__(self, onnx_path: Path, precision: str, input_shape: tuple, device_id: int = 0):
        if precision not in PRECISIONS:
            raise BackendError(f"precision {precision!r} is not available on ONNX Runtime "
                               f"(available: {', '.join(PRECISIONS)})")
        self.precision = precision
        model = onnx.load(str(onnx_path))
        if precision == "fp16":
            from onnxconverter_common import float16
            model = float16.convert_float_to_float16(model, keep_io_types=True)
        self.input_name = model.graph.input[0].name
        self.output_names = [o.name for o in model.graph.output]
        output_shapes = [_shape(o) for o in model.graph.output]

        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        try:
            self.session = onnxruntime.InferenceSession(
                model.SerializeToString(), sess_options=options,
                # TF32 off: on Ampere GPUs ONNX Runtime would otherwise run FP32 convolutions and
                # matrix products with 10-bit mantissas, and "fp32" would not mean FP32.
                providers=[("CUDAExecutionProvider", {"device_id": device_id, "use_tf32": 0})])
        except Exception as e:  # ONNX Runtime raises its own untyped errors here
            raise BackendError(f"ONNX Runtime could not create a session: {e}") from e
        providers = self.session.get_providers()
        if not providers or providers[0] != "CUDAExecutionProvider":
            raise BackendError(f"CUDA provider not active: the session runs on {providers}; "
                               "check the onnxruntime-gpu CUDA and cuDNN packages")

        self.input_shape = tuple(input_shape)
        self._outputs = {name: np.empty(shape, np.float32) for name, shape in zip(self.output_names, output_shapes)}
        self._binding = self.session.io_binding()
        for name, array in self._outputs.items():
            self._binding.bind_ortvalue_output(name, onnxruntime.OrtValue.ortvalue_from_numpy(array))
        logger.info("ONNX Runtime %s session on GPU %d, %s", onnxruntime.__version__, device_id, precision)

    def run(self, x: np.ndarray) -> dict:
        """x: float32 of input_shape. Returns the output buffers, overwritten by the next call."""
        self._binding.bind_cpu_input(self.input_name, x)
        try:
            self.session.run_with_iobinding(self._binding)
        except Exception as e:
            raise BackendError(f"ONNX Runtime run failed: {e}") from e
        return self._outputs
