"""Detector: one bundle, one backend, one precision; detect() runs one frame through
preprocessing, inference and post-processing and returns the detections with each stage's
time.

One Detector is used by one thread at a time. For parallel use create one Detector per
thread. Buffers are allocated once at creation and reused for every frame."""
import logging
import time
from dataclasses import dataclass

import numpy as np

from radar_detector.bundle import load_bundle
from radar_detector.errors import BackendError, InputError
from radar_detector.networks import module_for
from radar_detector.precision_artifacts import artifact_for

logger = logging.getLogger(__name__)

BACKENDS = ("onnx", "tensorrt")


@dataclass(frozen=True)
class StageTimes:
    preprocess_s: float
    inference_s: float
    postprocess_s: float

    @property
    def library_total_s(self) -> float:
        return self.preprocess_s + self.inference_s + self.postprocess_s


@dataclass
class DetectionResult:
    frame_id: object
    timestamp: float | None
    detections: list
    maps: dict
    stage_times: StageTimes
    candidates: np.ndarray | None = None


class Detector:
    def __init__(self, bundle_dir, backend: str = "onnx", precision: str = "fp32",
                 warmup_frames: int = 10, device_id: int = 0, conv_algo_search: str | None = None,
                 build_engine: bool = True):
        """backend "onnx" (ONNX Runtime: fp32, fp16) or "tensorrt" (fp32, fp16, int8); each
        precision runs the bundle's own file for it (see precision_artifacts).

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
        self._tensor = np.empty(shape, np.float32)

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

        zeros = np.zeros(self._input_shape, self._input_dtype)
        for i in range(warmup_frames):
            self.detect(zeros, frame_id=f"warmup-{i}")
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

    def detect(self, frame: np.ndarray, frame_id, timestamp: float | None = None,
               keep_candidates: bool = False) -> DetectionResult:
        """frame: the bundle's declared input representation. frame_id and timestamp are
        returned unchanged. keep_candidates also returns the decoded points before the
        score threshold and NMS, which accuracy scoring needs."""
        t0 = time.perf_counter()
        self._check(frame)
        tensor = self._module.preprocess(frame, self.bundle.preprocessing, self._tensor)
        t1 = time.perf_counter()
        outputs = self._backend.run({self._backend.input_names[0]: tensor})
        t2 = time.perf_counter()
        for name, value in outputs.items():
            # an FP16 overflow would otherwise read as "nothing detected"
            if not np.isfinite(value).all():
                raise BackendError(f"non-finite values in network output {name!r} (frame {frame_id})")
        detections, maps, candidates = self._module.postprocess(outputs, self.bundle.postprocessing)
        maps = {name: np.array(value, copy=True) for name, value in maps.items()}
        t3 = time.perf_counter()
        return DetectionResult(frame_id=frame_id, timestamp=timestamp, detections=detections, maps=maps,
                               stage_times=StageTimes(t1 - t0, t2 - t1, t3 - t2),
                               candidates=candidates if keep_candidates else None)
