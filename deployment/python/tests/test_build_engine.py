import pytest

from radar_detector.backends import tensorrt_backend
from tests.helpers import DATA, tiny_bundle
from tools import build_engine


class FakeBackend:
    """Stands in for TensorRTBackend: remembers which precisions were asked for."""
    built = []

    def __init__(self, onnx_path, source_sha256, cache_dir, precision, input_shape, device_id=0, build=True):
        FakeBackend.built.append((precision, onnx_path.name, build))
        self.options = {"engine": "built", "build_seconds": 1.5}

    def close(self):
        pass


def test_build_engine_default_precisions_follow_files(tmp_path, monkeypatch):
    FakeBackend.built = []
    monkeypatch.setattr(tensorrt_backend, "TensorRTBackend", FakeBackend)
    folder = tiny_bundle(tmp_path, DATA / "tiny_fp32.onnx", DATA / "tiny_fp16.onnx")
    results = build_engine.build(folder, None)
    assert FakeBackend.built == [("fp32", "model.onnx", True), ("fp16", "model_fp16.onnx", True)]
    assert results == [{"precision": "fp32", "engine": "built", "seconds": 1.5},
                       {"precision": "fp16", "engine": "built", "seconds": 1.5}]


@pytest.mark.gpu
def test_build_engine_then_detector_uses_cache(tmp_path):
    from radar_detector import Detector
    from tests.test_detector import radial_bundle
    folder = radial_bundle(tmp_path)
    build_engine.build(folder, ["fp32"])
    detector = Detector(folder, backend="tensorrt", build_engine=False, warmup_frames=0)
    assert detector.backend_options["engine"] == "cached"
