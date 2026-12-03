"""Which of the bundle's model files runs at each precision. Every precision has its own file,
made ahead of time, so ONNX Runtime and TensorRT run the same graph at the same precision."""
from pathlib import Path

from radar_detector.errors import BackendError

ARTIFACTS = {"fp32": "model.onnx", "fp16": "model_fp16.onnx", "int8": "model_int8.onnx"}


def artifact_for(bundle, precision: str) -> Path:
    if precision not in ARTIFACTS:
        raise BackendError(f"precision {precision!r} is unknown (known: {', '.join(ARTIFACTS)})")
    name = ARTIFACTS[precision]
    if name not in bundle.raw["files"]:
        raise BackendError(f"bundle has no {name} for {precision}; make it with: "
                           f"python -m tools.make_precision_models {bundle.folder}")
    return bundle.path(name)
