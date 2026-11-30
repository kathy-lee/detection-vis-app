import numpy as np
import pytest

from radar_detector.backends import onnx_backend
from radar_detector.backends.onnx_backend import OnnxBackend
from radar_detector.errors import BackendError
from tests.helpers import conv2d_numpy, tiny_conv_model


@pytest.fixture
def tiny(tmp_path):
    return tiny_conv_model(tmp_path / "tiny.onnx")


def frame():
    return np.random.default_rng(1).standard_normal((1, 1, 8, 8)).astype(np.float32)


@pytest.mark.gpu
def test_fp32_matches_numpy_conv(tiny):
    path, weight, bias = tiny
    out = OnnxBackend(path, "fp32", (1, 1, 8, 8)).run(frame())
    np.testing.assert_allclose(out["detection"], conv2d_numpy(frame(), weight, bias), rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_fp16_close_and_finite(tiny):
    path, _, _ = tiny
    fp32 = OnnxBackend(path, "fp32", (1, 1, 8, 8)).run(frame())["detection"].copy()
    fp16 = OnnxBackend(path, "fp16", (1, 1, 8, 8)).run(frame())
    assert fp16["detection"].dtype == np.float32 and np.isfinite(fp16["detection"]).all()
    np.testing.assert_allclose(fp16["detection"], fp32, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
def test_outputs_are_reused_buffers(tiny):
    backend = OnnxBackend(tiny[0], "fp32", (1, 1, 8, 8))
    first, second = backend.run(frame()), backend.run(frame())
    assert all(first[k] is second[k] for k in first)


def test_unknown_precision_refused(tiny):
    with pytest.raises(BackendError, match="int3"):
        OnnxBackend(tiny[0], "int3", (1, 1, 8, 8))


def test_cpu_fallback_refused(tiny, monkeypatch):
    class CpuOnlySession:
        def __init__(self, *args, **kwargs):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(onnx_backend.onnxruntime, "InferenceSession", CpuOnlySession)
    with pytest.raises(BackendError, match="CUDA provider not active"):
        OnnxBackend(tiny[0], "fp32", (1, 1, 8, 8))
