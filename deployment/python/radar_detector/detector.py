"""Detector: one bundle, one backend, one precision. detect() takes one frame and returns the
results that are ready: one per frame for a single-frame model; for a window model none while
the window fills, then one or several at a time (see DetectionResult). flush() returns what is
still pending at the end of a stream; reset() drops it.

One Detector is used by one thread at a time. For parallel use create one Detector per
thread. Buffers are allocated once at creation and reused for every frame."""
import logging
import time

import numpy as np

from radar_detector.bundle import load_bundle
from radar_detector.errors import BackendError, BundleError, InputError
from radar_detector.networks import module_for
from radar_detector.pipeline import Pipeline
from radar_detector.precision_artifacts import artifact_for
from radar_detector.results import StageTimes
from radar_detector.temporal.window_store import HostStore, SingleStore

logger = logging.getLogger(__name__)

BACKENDS = ("onnx", "tensorrt")
WINDOW_STORES = ("host", "device")


class Detector:
    def __init__(self, bundle_dir, backend: str = "onnx", precision: str = "fp32",
                 warmup_frames: int = 10, device_id: int = 0, conv_algo_search: str | None = None,
                 build_engine: bool = True, window_store: str = "host"):
        """backend "onnx" (ONNX Runtime: fp32, fp16) or "tensorrt" (fp32, fp16, int8); each
        precision runs the bundle's own file for it (see precision_artifacts).

        window_store: where a window model keeps its frames, "host" (NumPy) or "device" (GPU
        memory, each frame copied to the GPU once). Single-frame models ignore it.

        conv_algo_search: ONNX Runtime only; how cuDNN picks convolution algorithms (EXHAUSTIVE,
        HEURISTIC or DEFAULT); None uses the backend's per-precision choice, measured on the
        reference PC.
        build_engine: TensorRT only; False refuses to build and needs an engine in
        <bundle>/engine_cache made earlier (python -m tools.build_engine), so a deployment never
        spends minutes building by surprise."""
        start = time.perf_counter()
        if backend not in BACKENDS:
            raise BackendError(f"backend {backend!r} is not available in this version "
                               f"(available: {', '.join(BACKENDS)})")
        if window_store not in WINDOW_STORES:
            raise BackendError(f"window_store {window_store!r} is not one of {', '.join(WINDOW_STORES)}")
        if backend == "tensorrt" and conv_algo_search is not None:
            raise BackendError("conv_algo_search is an ONNX Runtime (cuDNN) setting; TensorRT chooses "
                               "its kernels when it builds the engine")
        self.bundle = load_bundle(bundle_dir)
        self.backend_name, self.precision = backend, precision
        self._module = module_for(self.bundle.network, self.bundle.dataset)
        self._module.validate(self.bundle)
        self._input_shape = tuple(self.bundle.input["shape"])
        self._input_dtype = np.dtype(self.bundle.input["dtype"])
        shape = self._module.network_input_shape(self.bundle.preprocessing)
        contract = self.bundle.temporal
        axis = self._module.WINDOW_AXIS
        if contract.window > 1 and (axis is None or shape[axis] != contract.window):
            raise BundleError(f"temporal: window {contract.window} does not match the network input "
                              f"{shape} (window axis {axis})")

        if backend == "onnx":
            from radar_detector.backends import onnx_backend as backend_module
        else:
            from radar_detector.backends import tensorrt_backend as backend_module
        if precision not in backend_module.PRECISIONS:
            raise BackendError(f"precision {precision!r} is not available on {backend} "
                               f"(available: {', '.join(backend_module.PRECISIONS)})")
        model = artifact_for(self.bundle, precision)
        if backend == "onnx":
            self._backend = backend_module.OnnxBackend(model, precision, shape, device_id, conv_algo_search)
        else:
            # keyed on the file the engine is built from: a remade model_fp16.onnx needs a new
            # engine even when model.onnx is unchanged
            self._backend = backend_module.TensorRTBackend(
                model, self.bundle.raw["files"][model.name]["sha256"], self.bundle.folder / "engine_cache",
                precision, shape, device_id, build_engine)
        self.backend_options = dict(self._backend.options)

        if contract.window == 1:
            store = SingleStore(shape)
        elif window_store == "host":
            store = HostStore(shape, axis)
        else:
            from radar_detector.temporal.device_store import DeviceStore
            store = DeviceStore(shape, axis, device_id)
        self.window_store = window_store if contract.window > 1 else None
        # the function must not refer to self: that reference cycle would keep the model in GPU
        # memory after the Detector is deleted, until Python's garbage collector runs
        network, input_name = self._backend, self._backend.input_names[0]
        self._pipeline = Pipeline(self._module, self.bundle.preprocessing, self.bundle.postprocessing,
                                  contract, store, lambda window: network.run({input_name: window}))

        # enough frames for warmup_frames inference calls, so window calls are warmed up too;
        # then a reset, so warm-up never reaches a result
        scheduler = self._pipeline.scheduler
        n = scheduler.first_end + 1 + (warmup_frames - 1) * contract.stride if warmup_frames > 0 else 0
        zeros = np.zeros(self._input_shape, self._input_dtype)
        for i in range(n):
            self.detect(zeros, frame_id=f"warmup-{i}")
        self.reset()
        self.load_seconds = time.perf_counter() - start
        logger.info("Detector ready: %s / %s on %s %s, %d warm-up frames, %.2f s",
                    self.bundle.network, self.bundle.dataset, backend, precision, warmup_frames,
                    self.load_seconds)

    def _check(self, frame):
        if not isinstance(frame, np.ndarray):
            raise InputError(f"frame must be a NumPy array, got {type(frame).__name__}")
        if frame.shape != self._input_shape:
            raise InputError(f"frame shape {frame.shape} does not match the bundle's input shape "
                             f"{self._input_shape}")
        if frame.dtype != self._input_dtype:
            raise InputError(f"frame dtype {frame.dtype} does not match the bundle's input dtype "
                             f"{self._input_dtype}")
        if not np.isfinite(frame).all():
            raise InputError("frame holds NaN or infinite values")

    def detect(self, frame: np.ndarray, frame_id, timestamp: float | None = None, seq: int | None = None,
               keep_candidates: bool = False) -> list:
        """frame: the bundle's declared input representation, frames in sensor order.
        frame_id: the caller's label, returned unchanged. timestamp: the frame's time in
        seconds. seq: a counter rising by exactly 1 per sensor frame; with it (or with
        timestamps and the bundle's frame period) missing frames are noticed and no window
        joins frames that were not consecutive.
        keep_candidates also returns the decoded points before the score threshold and NMS,
        which accuracy scoring needs.

        Returns the results ready now, oldest first. A frame that is refused, or whose
        inference fails, breaks the stream as a gap does."""
        start = time.perf_counter()
        try:
            self._check(frame)
            return self._pipeline.detect(frame, frame_id, timestamp, seq, keep_candidates, started=start)
        except BaseException:  # any error or Ctrl-C can leave the window half updated
            self._pipeline.break_stream()
            self._pipeline.last_call = StageTimes(time.perf_counter() - start, 0.0, 0.0)
            raise

    def flush(self, keep_candidates: bool = False) -> list:
        """End of a stream: the results still pending, then a reset."""
        return self._pipeline.flush(keep_candidates)

    def reset(self) -> None:
        """Drops the window and pending results, e.g. before a new recording."""
        self._pipeline.reset()

    @property
    def last_call(self) -> StageTimes:
        """The last detect() call's own times: preprocessing of its frame, inference (0 when
        no call ran) and all post-processing it did."""
        return self._pipeline.last_call
