import numpy as np
import pytest

from radar_detector.backends import onnx_backend
from radar_detector.backends.onnx_backend import OnnxBackend
from radar_detector.backends.tensors import DeviceTensor
from radar_detector.errors import BackendError
from tests.helpers import DATA, conv2d_numpy, device_copy, free_device, tiny_conv_model, to_host

TWO_CONV_SHAPE = (1, 16, 8, 8)


@pytest.fixture
def tiny(tmp_path):
    return tiny_conv_model(tmp_path / "tiny.onnx")


def frame():
    return np.random.default_rng(1).standard_normal((1, 1, 8, 8)).astype(np.float32)


@pytest.mark.gpu
def test_fp32_matches_numpy_conv(tiny):
    path, weight, bias = tiny
    out = OnnxBackend(path, "fp32", (1, 1, 8, 8)).run({"input": frame()})
    np.testing.assert_allclose(out["detection"], conv2d_numpy(frame(), weight, bias), rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_fp16_close_and_finite():
    x = np.random.default_rng(1).random(TWO_CONV_SHAPE, dtype=np.float32)
    fp32 = OnnxBackend(DATA / "tiny_fp32.onnx", "fp32", TWO_CONV_SHAPE).run({"input": x})["output"].copy()
    fp16 = OnnxBackend(DATA / "tiny_fp16.onnx", "fp16", TWO_CONV_SHAPE).run({"input": x})
    assert fp16["output"].dtype == np.float32 and np.isfinite(fp16["output"]).all()
    np.testing.assert_allclose(fp16["output"], fp32, rtol=1e-2, atol=1e-2)


def test_fp16_loads_given_file_without_conversion(recording, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def refusing_import(name, *args, **kwargs):
        if name.startswith("onnxconverter_common"):
            raise AssertionError("the FP16 file must be loaded as given, not converted")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refusing_import)
    backend = OnnxBackend(DATA / "tiny_fp16.onnx", "fp16", TWO_CONV_SHAPE)
    assert backend.output_names == ["output"]


def two_conv_inputs(seed):
    return np.random.default_rng(seed).random(TWO_CONV_SHAPE, dtype=np.float32)


@pytest.fixture
def two_conv():
    return OnnxBackend(DATA / "tiny_fp32.onnx", "fp32", TWO_CONV_SHAPE)


@pytest.mark.gpu
def test_device_input_equals_host_input(two_conv):
    name, x = two_conv.input_names[0], two_conv_inputs(1)
    host = two_conv.run({name: x})["output"].copy()
    on_gpu = device_copy(x)
    try:
        np.testing.assert_array_equal(two_conv.run({name: on_gpu})["output"], host)
    finally:
        free_device(on_gpu)


@pytest.mark.gpu
def test_host_input_after_device_input(two_conv):
    # the device address bound for one call must not stick to the next host call
    name, x1, x2 = two_conv.input_names[0], two_conv_inputs(1), two_conv_inputs(2)
    expected_x2 = two_conv.run({name: x2})["output"].copy()
    on_gpu = device_copy(x1)
    try:
        two_conv.run({name: on_gpu})
        np.testing.assert_array_equal(two_conv.run({name: x2})["output"], expected_x2)
    finally:
        free_device(on_gpu)


@pytest.mark.gpu
def test_outputs_on_device(two_conv):
    name, x = two_conv.input_names[0], two_conv_inputs(1)
    host = two_conv.run({name: x})["output"].copy()
    out = two_conv.run({name: x}, outputs_on="device")["output"]
    assert isinstance(out, DeviceTensor) and out.shape == host.shape
    np.testing.assert_array_equal(to_host(out), host)


@pytest.mark.gpu
def test_unknown_or_missing_input_refused(two_conv):
    with pytest.raises(BackendError, match="input"):
        two_conv.run({"wrong": two_conv_inputs(1)})
    with pytest.raises(BackendError, match="input"):
        two_conv.run({})


@pytest.mark.gpu
def test_device_input_of_wrong_shape_refused(two_conv):
    wrong = device_copy(np.zeros((1, 16, 8, 4), np.float32))
    try:
        with pytest.raises(BackendError, match="shape"):
            two_conv.run({two_conv.input_names[0]: wrong})
    finally:
        free_device(wrong)


@pytest.mark.gpu
def test_unknown_output_place_refused(two_conv):
    with pytest.raises(BackendError, match="outputs_on"):
        two_conv.run({two_conv.input_names[0]: two_conv_inputs(1)}, outputs_on="disk")


@pytest.mark.gpu
def test_outputs_are_reused_buffers(tiny):
    backend = OnnxBackend(tiny[0], "fp32", (1, 1, 8, 8))
    first, second = backend.run({"input": frame()}), backend.run({"input": frame()})
    assert all(first[k] is second[k] for k in first)


def test_unknown_precision_refused(tiny):
    with pytest.raises(BackendError, match="int3"):
        OnnxBackend(tiny[0], "int3", (1, 1, 8, 8))


class RecordingSession:
    """Stands in for onnxruntime.InferenceSession and keeps the provider options it was given."""
    created = []

    def __init__(self, model, sess_options=None, providers=None, disabled_optimizers=None):
        RecordingSession.created.append(dict(providers[0][1]))
        RecordingSession.session_options = sess_options
        RecordingSession.disabled_optimizers = disabled_optimizers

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


def test_scale_fusion_that_breaks_t_rodnet_disabled(tiny, recording):
    OnnxBackend(tiny[0], "fp32", (1, 1, 8, 8))
    assert RecordingSession.disabled_optimizers == ["MatMulScaleFusion"]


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
