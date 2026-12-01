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


class RecordingSession:
    """Stands in for onnxruntime.InferenceSession and keeps the provider options it was given."""
    created = []

    def __init__(self, model, sess_options=None, providers=None):
        RecordingSession.created.append(dict(providers[0][1]))
        RecordingSession.session_options = sess_options

    def get_providers(self):
        return ["CUDAExecutionProvider"]

    def io_binding(self):
        class Binding:
            def bind_ortvalue_output(self, name, value):
                pass
        return Binding()


@pytest.fixture
def recording(monkeypatch):
    RecordingSession.created = []
    monkeypatch.setattr(onnx_backend.onnxruntime, "InferenceSession", RecordingSession)
    monkeypatch.setattr(onnx_backend.onnxruntime.OrtValue, "ortvalue_from_numpy", staticmethod(lambda a: a))
    return RecordingSession.created


@pytest.mark.parametrize("precision, expected", [("fp32", "DEFAULT"), ("fp16", "HEURISTIC")])
def test_conv_algo_search_per_precision(tiny, recording, precision, expected):
    backend = OnnxBackend(tiny[0], precision, (1, 1, 8, 8))
    assert recording[-1]["cudnn_conv_algo_search"] == expected
    assert backend.options["cudnn_conv_algo_search"] == expected


def test_cpu_placement_of_single_nodes_disabled(tiny, recording):
    OnnxBackend(tiny[0], "fp32", (1, 1, 8, 8))
    entry = RecordingSession.session_options.get_session_config_entry("session.disable_cpu_ep_fallback")
    assert entry == "1"


def test_conv_algo_search_override(tiny, recording):
    OnnxBackend(tiny[0], "fp32", (1, 1, 8, 8), conv_algo_search="EXHAUSTIVE")
    assert recording[-1]["cudnn_conv_algo_search"] == "EXHAUSTIVE"


def test_unknown_conv_algo_search_refused(tiny):
    with pytest.raises(BackendError, match="FASTEST"):
        OnnxBackend(tiny[0], "fp32", (1, 1, 8, 8), conv_algo_search="FASTEST")


def test_cpu_fallback_refused(tiny, monkeypatch):
    class CpuOnlySession:
        def __init__(self, *args, **kwargs):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(onnx_backend.onnxruntime, "InferenceSession", CpuOnlySession)
    with pytest.raises(BackendError, match="CUDA provider not active"):
        OnnxBackend(tiny[0], "fp32", (1, 1, 8, 8))
