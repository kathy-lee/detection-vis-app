import json

import numpy as np
import pytest

from radar_detector.backends import tensorrt_backend
from radar_detector.backends.onnx_backend import OnnxBackend
from radar_detector.backends.tensorrt_backend import TensorRTBackend
from radar_detector.backends.tensors import DeviceTensor
from radar_detector.errors import BackendError, EngineError
from tests.helpers import DATA, conv2d_numpy, device_copy, free_device, tiny_conv_model, to_host

TWO_CONV_SHAPE = (1, 16, 8, 8)
SOURCE = "b" * 64


def frame(shape=(1, 1, 8, 8)):
    return np.random.default_rng(1).random(shape, dtype=np.float32)


def backend(path, precision, cache, shape=TWO_CONV_SHAPE, **kwargs):
    return TensorRTBackend(path, SOURCE, cache, precision, shape, **kwargs)


@pytest.fixture
def fp32_reference():
    return OnnxBackend(DATA / "tiny_fp32.onnx", "fp32", TWO_CONV_SHAPE).run({"input": frame(TWO_CONV_SHAPE)})["output"].copy()


@pytest.mark.gpu
def test_fp32_matches_numpy_conv(tmp_path):
    path, weight, bias = tiny_conv_model(tmp_path / "tiny.onnx")
    out = backend(path, "fp32", tmp_path / "cache", (1, 1, 8, 8)).run({"input": frame()})
    assert np.abs(out["detection"] - conv2d_numpy(frame(), weight, bias)).max() <= 1e-4


@pytest.mark.gpu
def test_fp16_artifact_close_and_finite(tmp_path, fp32_reference):
    out = backend(DATA / "tiny_fp16.onnx", "fp16", tmp_path)
    result = out.run({"input": frame(TWO_CONV_SHAPE)})["output"]
    assert result.dtype == np.float32 and np.isfinite(result).all()
    np.testing.assert_allclose(result, fp32_reference, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
def test_int8_artifact_runs_close(tmp_path, fp32_reference):
    result = backend(DATA / "tiny_int8.onnx", "int8", tmp_path).run({"input": frame(TWO_CONV_SHAPE)})["output"]
    assert np.isfinite(result).all()
    assert np.abs(result - fp32_reference).max() / np.abs(fp32_reference).max() <= 0.05


@pytest.mark.gpu
def test_second_backend_uses_cache(tmp_path):
    first = backend(DATA / "tiny_fp16.onnx", "fp16", tmp_path)
    assert first.options["engine"] == "built"
    built = json.loads((tmp_path / "fp16.engine.json").read_text())["build_date"]
    first.close()
    second = backend(DATA / "tiny_fp16.onnx", "fp16", tmp_path, build=False)
    assert second.options["engine"] == "cached"
    assert json.loads((tmp_path / "fp16.engine.json").read_text())["build_date"] == built


@pytest.mark.gpu
def test_no_build_refuses_missing_engine(tmp_path):
    with pytest.raises(EngineError, match="fp16"):
        backend(DATA / "tiny_fp16.onnx", "fp16", tmp_path, build=False)


@pytest.mark.gpu
def test_engine_that_fails_to_load_is_rebuilt(tmp_path, monkeypatch):
    backend(DATA / "tiny_fp16.onnx", "fp16", tmp_path).close()
    real_runtime = tensorrt_backend.trt.Runtime

    class RefusingOnce:
        """A Runtime whose first deserialization fails, as for an engine from another TensorRT
        build with the same version string."""
        refused = False

        def __init__(self, logger):
            self.runtime = real_runtime(logger)

        def deserialize_cuda_engine(self, data):
            if not RefusingOnce.refused:
                RefusingOnce.refused = True
                return None
            return self.runtime.deserialize_cuda_engine(data)

    monkeypatch.setattr(tensorrt_backend.trt, "Runtime", RefusingOnce)
    rebuilt = backend(DATA / "tiny_fp16.onnx", "fp16", tmp_path)
    assert rebuilt.options["engine"] == "built"


@pytest.mark.gpu
def test_engine_that_fails_to_load_without_build_names_the_fix(tmp_path, monkeypatch):
    backend(DATA / "tiny_fp16.onnx", "fp16", tmp_path).close()

    class Refusing:
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, data):
            return None

    monkeypatch.setattr(tensorrt_backend.trt, "Runtime", Refusing)
    with pytest.raises(EngineError, match="tools.build_engine"):
        backend(DATA / "tiny_fp16.onnx", "fp16", tmp_path, build=False)


@pytest.mark.gpu
def test_no_build_message_gives_a_working_command(tmp_path):
    with pytest.raises(EngineError, match="--precisions fp16"):
        backend(DATA / "tiny_fp16.onnx", "fp16", tmp_path, build=False)


@pytest.fixture
def two_conv(tmp_path):
    return backend(DATA / "tiny_fp32.onnx", "fp32", tmp_path)


@pytest.mark.gpu
def test_device_input_equals_host_input(two_conv):
    name, x = two_conv.input_names[0], frame(TWO_CONV_SHAPE)
    host = two_conv.run({name: x})["output"].copy()
    on_gpu = device_copy(x)
    try:
        np.testing.assert_array_equal(two_conv.run({name: on_gpu})["output"], host)
    finally:
        free_device(on_gpu)


@pytest.mark.gpu
def test_host_input_after_device_input(two_conv):
    # the device address bound for one call must not stick to the next host call
    name = two_conv.input_names[0]
    x1, x2 = frame(TWO_CONV_SHAPE), np.random.default_rng(2).random(TWO_CONV_SHAPE, dtype=np.float32)
    expected_x2 = two_conv.run({name: x2})["output"].copy()
    on_gpu = device_copy(x1)
    try:
        two_conv.run({name: on_gpu})
        np.testing.assert_array_equal(two_conv.run({name: x2})["output"], expected_x2)
    finally:
        free_device(on_gpu)


@pytest.mark.gpu
def test_outputs_on_device(two_conv):
    name, x = two_conv.input_names[0], frame(TWO_CONV_SHAPE)
    host = two_conv.run({name: x})["output"].copy()
    out = two_conv.run({name: x}, outputs_on="device")["output"]
    assert isinstance(out, DeviceTensor) and out.shape == host.shape
    np.testing.assert_array_equal(to_host(out), host)


@pytest.mark.gpu
def test_unknown_or_missing_input_refused(two_conv):
    with pytest.raises(BackendError, match="input"):
        two_conv.run({"wrong": frame(TWO_CONV_SHAPE)})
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
        two_conv.run({two_conv.input_names[0]: frame(TWO_CONV_SHAPE)}, outputs_on="disk")


@pytest.mark.gpu
def test_outputs_are_reused_buffers(tmp_path):
    trt_backend = backend(DATA / "tiny_fp32.onnx", "fp32", tmp_path)
    first, second = trt_backend.run({"input": frame(TWO_CONV_SHAPE)}), trt_backend.run({"input": frame(TWO_CONV_SHAPE)})
    assert all(first[k] is second[k] for k in first)


@pytest.mark.gpu
def test_outputs_readable_after_close(tmp_path):
    trt_backend = backend(DATA / "tiny_fp32.onnx", "fp32", tmp_path)
    out = trt_backend.run({"input": frame(TWO_CONV_SHAPE)})
    expected = out["output"].copy()
    trt_backend.close()
    np.testing.assert_array_equal(out["output"], expected)


class RecordingConfig:
    """Stands in for tensorrt.IBuilderConfig and keeps which flags were set and cleared."""

    def __init__(self):
        self.set, self.cleared = [], []

    def set_flag(self, flag):
        self.set.append(flag)

    def clear_flag(self, flag):
        self.cleared.append(flag)

    def set_memory_pool_limit(self, *args):
        pass


class RecordingBuilder:
    config = None

    def __init__(self, logger):
        pass

    def create_network(self, flags):
        RecordingBuilder.network_flags = flags
        return object()

    def create_builder_config(self):
        RecordingBuilder.config = RecordingConfig()
        return RecordingBuilder.config

    def build_serialized_network(self, network, config):
        return None


class AcceptingParser:
    num_errors = 0

    def __init__(self, network, logger):
        pass

    def parse(self, data):
        return True


@pytest.mark.gpu
def test_tf32_off(tmp_path, monkeypatch):
    path, _, _ = tiny_conv_model(tmp_path / "tiny.onnx")
    monkeypatch.setattr(tensorrt_backend.trt, "Builder", RecordingBuilder)
    monkeypatch.setattr(tensorrt_backend.trt, "OnnxParser", AcceptingParser)
    monkeypatch.setattr(tensorrt_backend, "current_environment",
                        lambda device_id: {"gpu": "g", "compute_capability": "8.6", "tensorrt": "t",
                                           "cuda_runtime": "c"})
    with pytest.raises(EngineError, match="build"):
        backend(path, "fp32", tmp_path / "cache", (1, 1, 8, 8))
    trt = tensorrt_backend.trt
    assert trt.BuilderFlag.TF32 in RecordingBuilder.config.cleared
    assert trt.BuilderFlag.TF32 not in RecordingBuilder.config.set
    assert RecordingBuilder.network_flags & (1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))


def test_unknown_precision_refused(tmp_path):
    from radar_detector.errors import BackendError
    with pytest.raises(BackendError, match="fp8"):
        backend(DATA / "tiny_fp32.onnx", "fp8", tmp_path)
