"""TensorRT on the GPU, FP32, FP16 or INT8.

The network is strongly typed: each layer runs at the precision its ONNX file gives it, so the
precision comes from the bundle's per-precision model file, not from builder flags. TF32 is
off, so "fp32" means FP32. Building takes from seconds to minutes; the engine is kept in
cache_dir and reused while its record matches (see engine_cache).

As with OnnxBackend, run() takes host arrays or tensors already on the GPU (DeviceTensor),
copies host inputs to the GPU, runs, and by default copies the outputs back into host buffers
allocated once and reused; it returns only when the outputs are ready."""
import datetime
import logging
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart

from radar_detector.backends import engine_cache
from radar_detector.backends.engine_cache import current_environment
from radar_detector.backends.tensors import DeviceTensor, check_inputs
from radar_detector.errors import BackendError, EngineError

logger = logging.getLogger(__name__)

PRECISIONS = ("fp32", "fp16", "int8")
_LOGGER = trt.Logger(trt.Logger.WARNING)


def _check(result, what):
    """cuda.bindings calls return (error, *values)."""
    err, *values = result if isinstance(result, tuple) else (result,)
    if err != cudart.cudaError_t.cudaSuccess:
        raise EngineError(f"CUDA {what} failed: {err}")
    return values[0] if len(values) == 1 else values


def build_engine(onnx_path: Path) -> bytes:
    builder = trt.Builder(_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, _LOGGER)
    if not parser.parse(Path(onnx_path).read_bytes()):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise EngineError(f"TensorRT could not parse {onnx_path}: {errors}")
    config = builder.create_builder_config()
    # on Ampere and later, TF32 would run FP32 layers with 10-bit mantissas
    config.clear_flag(trt.BuilderFlag.TF32)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise EngineError(f"TensorRT could not build an engine from {onnx_path}; see the messages above")
    return engine


class TensorRTBackend:
    def __init__(self, onnx_path: Path, source_sha256: str, cache_dir: Path, precision: str,
                 input_shape: tuple, device_id: int = 0, build: bool = True):
        if precision not in PRECISIONS:
            raise BackendError(f"precision {precision!r} is not available on TensorRT "
                               f"(available: {', '.join(PRECISIONS)})")
        self.precision, self.input_shape = precision, tuple(input_shape)
        self._host, self._device, self._stream = {}, {}, None
        self.options = {"device_id": device_id, "tf32": False}

        hint = f"build it with: python -m tools.build_engine <bundle> --precisions {precision}"
        expected = engine_cache.expected_record(precision, source_sha256, current_environment(device_id))
        serialized = engine_cache.load_valid(cache_dir, precision, expected)
        _check(cudart.cudaSetDevice(device_id), "set device")
        self._runtime = trt.Runtime(_LOGGER)
        self._engine = None
        if serialized is not None:
            self._engine = self._runtime.deserialize_cuda_engine(serialized)
            if self._engine is None:
                # e.g. made by another TensorRT build that reports the same version
                logger.warning("the cached %s engine in %s could not be loaded; discarding it", precision, cache_dir)
                engine_cache.discard(cache_dir, precision)
        build_seconds = None
        if self._engine is not None:
            self.options["engine"] = "cached"
        elif not build:
            raise EngineError(f"no usable {precision} engine in {cache_dir}; {hint}")
        else:
            logger.info("building the TensorRT %s engine from %s", precision, onnx_path)
            start = time.perf_counter()
            serialized = build_engine(onnx_path)
            build_seconds = round(time.perf_counter() - start, 1)
            engine_cache.store(cache_dir, precision, serialized, {
                **expected, "build_date": datetime.datetime.now().isoformat(timespec="seconds"),
                "build_seconds": build_seconds})
            self.options["engine"] = "built"
            self._engine = self._runtime.deserialize_cuda_engine(serialized)
            if self._engine is None:
                raise EngineError(f"the {precision} engine just built from {onnx_path} could not be loaded")
        self.options["build_seconds"] = build_seconds
        self._context = self._engine.create_execution_context()
        self._stream = _check(cudart.cudaStreamCreate(), "stream create")

        self.input_names, self.output_names, self._shapes = [], [], {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(self._engine.get_tensor_shape(name))
            self._shapes[name] = shape
            dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            nbytes = int(np.prod(shape)) * dtype.itemsize
            # numpy owns the memory and CUDA only pins it, so outputs a caller still holds stay
            # valid after close() or after the backend is garbage collected
            array = np.empty(shape, dtype)
            _check(cudart.cudaHostRegister(array.ctypes.data, nbytes, cudart.cudaHostRegisterDefault),
                   "page-locking")
            self._host[name] = (array.ctypes.data, array)
            self._device[name] = _check(cudart.cudaMalloc(nbytes), "device allocation")
            self._context.set_tensor_address(name, self._device[name])
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
        self._outputs = {name: self._host[name][1] for name in self.output_names}
        self._device_outputs = {name: DeviceTensor(self._device[name], self._shapes[name])
                                for name in self.output_names}
        logger.info("TensorRT %s %s engine (%s) on GPU %d", trt.__version__, precision,
                    self.options["engine"], device_id)

    def _copy(self, dst, src, nbytes, kind):
        _check(cudart.cudaMemcpyAsync(dst, src, nbytes, kind, self._stream), "copy")

    def run(self, inputs: dict, outputs_on: str = "host") -> dict:
        """inputs: one float32 array (host) or DeviceTensor (GPU) per model input, by name.
        outputs_on "host": the output arrays; "device": DeviceTensors of the backend's own GPU
        memory. Either way the buffers are reused and overwritten by the next call."""
        check_inputs(inputs, self.input_names, self._shapes)
        if outputs_on not in ("host", "device"):
            raise BackendError(f"outputs_on must be 'host' or 'device', not {outputs_on!r}")
        for name, value in inputs.items():
            if isinstance(value, DeviceTensor):
                self._context.set_tensor_address(name, value.pointer)
            else:
                # the address is set on every call: a device input must not stick to the next one
                self._context.set_tensor_address(name, self._device[name])
                host_ptr, host = self._host[name]
                np.copyto(host, value)
                self._copy(self._device[name], host_ptr, host.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
        if not self._context.execute_async_v3(self._stream):
            raise EngineError("TensorRT execution failed")
        if outputs_on == "device":
            _check(cudart.cudaStreamSynchronize(self._stream), "stream synchronize")
            return self._device_outputs
        for name in self.output_names:
            out_ptr, out = self._host[name]
            self._copy(out_ptr, self._device[name], out.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
        _check(cudart.cudaStreamSynchronize(self._stream), "stream synchronize")
        return self._outputs

    def close(self) -> None:
        for pointer in self._device.values():
            cudart.cudaFree(pointer)
        for pointer, _ in self._host.values():
            cudart.cudaHostUnregister(pointer)
        if self._stream is not None:
            cudart.cudaStreamDestroy(self._stream)
        self._device, self._host, self._stream, self._outputs, self._device_outputs = {}, {}, None, {}, {}
        self._context = self._engine = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown may have unloaded the CUDA bindings
            pass
