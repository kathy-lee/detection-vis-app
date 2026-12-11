import pytest

from radar_detector.bundle import load_bundle
from radar_detector.errors import BackendError
from radar_detector.precision_artifacts import ARTIFACTS, artifact_for
from tests.helpers import DATA, tiny_bundle


@pytest.fixture
def bundle(tmp_path):
    return load_bundle(tiny_bundle(tmp_path, DATA / "tiny_fp32.onnx", DATA / "tiny_fp16.onnx"))


def test_artifact_for_maps_each_precision(bundle):
    assert ARTIFACTS == {"fp32": "model.onnx", "fp16": "model_fp16.onnx", "int8": "model_int8.onnx"}
    assert artifact_for(bundle, "fp32") == bundle.folder / "model.onnx"
    assert artifact_for(bundle, "fp16") == bundle.folder / "model_fp16.onnx"


def test_missing_artifact_names_file_and_tool(bundle):
    with pytest.raises(BackendError, match="model_int8.onnx") as e:
        artifact_for(bundle, "int8")
    assert "tools.make_precision_models" in str(e.value)


def test_unknown_precision_refused(bundle):
    with pytest.raises(BackendError, match="fp8"):
        artifact_for(bundle, "fp8")
