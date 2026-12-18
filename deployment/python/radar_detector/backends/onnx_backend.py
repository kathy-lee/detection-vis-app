"""ONNX Runtime on the GPU (CUDA execution provider), FP32 or FP16.

onnx_path is the bundle's file for the precision (model.onnx or model_fp16.onnx, see
precision_artifacts), run as given, so ONNX Runtime and TensorRT run the same graph. Both keep
the graph's input and outputs in FP32, so the pre- and post-processing are the same for both
precisions.
Inputs are host arrays or tensors already on the GPU (DeviceTensor). Outputs land in buffers
allocated once and reused by every run(), on the host by default: then the time of run()
includes the copies to and from the GPU, and it returns only when the results are on the
host."""
import logging
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

from radar_detector.backends.tensors import DeviceTensor, check_inputs
from radar_detector.errors import BackendError

logger = logging.getLogger(__name__)

PRECISIONS = ("fp32", "fp16")

# How cuDNN chooses each convolution's algorithm, per precision. Measured on an RTX 3090 with
# onnxruntime-gpu 1.32.0 and cuDNN 9.28 for T-FFTRadNet / RADIal (peak GPU MB, inference ms):
#   fp32 (TF32 off)  EXHAUSTIVE 22294 MB 89.8 ms | HEURISTIC 22294 MB 90.1 ms | DEFAULT 792 MB 29.3 ms
#   fp16             EXHAUSTIVE   542 MB 15.0 ms | HEURISTIC   542 MB 14.9 ms | DEFAULT 540 MB 25.5 ms
# In strict FP32 the search picks an algorithm with a 19.6 GB workspace that is also slower;
# in FP16 the rule-based pick equals the search without its timing noise. Another GPU or
# ONNX Runtime version may differ: Detector(conv_algo_search=...) overrides it.
CONV_ALGO_SEARCH = {"fp32": "DEFAULT", "fp16": "HEURISTIC"}
CONV_ALGO_SEARCH_VALUES = ("EXHAUSTIVE", "HEURISTIC", "DEFAULT")

# ONNX Runtime 1.32.0 cannot load T-RODNet with this optimisation on ("Node input ... is not a
# graph input, initializer, or output of a previous node"), probably because the decoder scales
# the same matrix twice in a row. It only folds a multiplication by a constant into the matrix
# product that follows.
DISABLED_OPTIMIZERS = ["MatMulScaleFusion"]

# Load the CUDA and cuDNN libraries the onnxruntime-gpu[cuda,cudnn] extras installed as pip
# packages; without this the CUDA provider looks only on the system library path.
if hasattr(onnxruntime, "preload_dlls"):
    onnxruntime.preload_dlls()


def _shape(value_info):
    return tuple(d.dim_value for d in value_info.type.tensor_type.shape.dim)


class OnnxBackend:
    def __init__(self, onnx_path: Path, precision: str, input_shape: tuple, device_id: int = 0,
                 conv_algo_search: str | None = None):
        if precision not in PRECISIONS:
            raise BackendError(f"precision {precision!r} is not available on ONNX Runtime "
                               f"(available: {', '.join(PRECISIONS)})")
        conv_algo_search = conv_algo_search or CONV_ALGO_SEARCH[precision]
        if conv_algo_search not in CONV_ALGO_SEARCH_VALUES:
            raise BackendError(f"conv_algo_search {conv_algo_search!r} is not one of "
                               f"{', '.join(CONV_ALGO_SEARCH_VALUES)}")
        self.precision = precision
        # TF32 off: on Ampere GPUs ONNX Runtime would otherwise run FP32 convolutions and
        # matrix products with 10-bit mantissas, and "fp32" would not mean FP32.
        self.options = {"device_id": device_id, "use_tf32": 0, "cudnn_conv_algo_search": conv_algo_search}
        model = onnx.load(str(onnx_path))
        self.device_id = device_id
        self.input_names = [i.name for i in model.graph.input]
        self.input_shapes = {i.name: _shape(i) for i in model.graph.input}
        self.output_names = [o.name for o in model.graph.output]
        self.output_shapes = {o.name: _shape(o) for o in model.graph.output}

        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        # Fail at creation if any single node would run on the CPU: its copies between host
        # and GPU would hide inside the inference time.
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        try:
            self.session = onnxruntime.InferenceSession(
                model.SerializeToString(), sess_options=options,
                providers=[("CUDAExecutionProvider", self.options)],
                disabled_optimizers=DISABLED_OPTIMIZERS)
        except Exception as e:  # ONNX Runtime raises its own untyped errors here
            raise BackendError(f"ONNX Runtime could not create a session: {e}") from e
        providers = self.session.get_providers()
        if not providers or providers[0] != "CUDAExecutionProvider":
            raise BackendError(f"CUDA provider not active: the session runs on {providers}; "
                               "check the onnxruntime-gpu CUDA and cuDNN packages")

        self.input_shape = tuple(input_shape)
        self._outputs = {name: np.empty(self.output_shapes[name], np.float32) for name in self.output_names}
        self._binding = self.session.io_binding()
        for name, array in self._outputs.items():
            self._binding.bind_ortvalue_output(name, onnxruntime.OrtValue.ortvalue_from_numpy(array))
        # Outputs kept on the GPU have their own binding and memory, made on first use.
        self._device_binding, self._device_outputs, self._device_values = None, {}, []
        logger.info("ONNX Runtime %s session on GPU %d, %s", onnxruntime.__version__, device_id, precision)

    def _bind_for_device_outputs(self):
        self._device_binding = self.session.io_binding()
        for name in self.output_names:
            shape = self.output_shapes[name]
            value = onnxruntime.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, "cuda", self.device_id)
            self._device_binding.bind_ortvalue_output(name, value)
            self._device_values.append(value)  # keeps the GPU memory alive
            self._device_outputs[name] = DeviceTensor(value.data_ptr(), shape)

    def run(self, inputs: dict, outputs_on: str = "host") -> dict:
        """inputs: one float32 array (host) or DeviceTensor (GPU) per model input, by name.
        outputs_on "host": the output arrays; "device": DeviceTensors. Either way the
        buffers are reused and overwritten by the next call."""
        check_inputs(inputs, self.input_names, self.input_shapes)
        if outputs_on == "host":
            binding, outputs = self._binding, self._outputs
        elif outputs_on == "device":
            if self._device_binding is None:
                self._bind_for_device_outputs()
            binding, outputs = self._device_binding, self._device_outputs
        else:
            raise BackendError(f"outputs_on must be 'host' or 'device', not {outputs_on!r}")
        for name, value in inputs.items():
            # binding by name replaces the previous call's binding, host or device
            if isinstance(value, DeviceTensor):
                binding.bind_input(name, "cuda", self.device_id, np.float32, list(value.shape), value.pointer)
            else:
                binding.bind_cpu_input(name, value)
        try:
            self.session.run_with_iobinding(binding)
        except Exception as e:
            raise BackendError(f"ONNX Runtime run failed: {e}") from e
        return outputs
