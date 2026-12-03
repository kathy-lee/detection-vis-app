import hashlib
import json
from pathlib import Path

import pytest

from radar_detector.bundle import load_bundle
from radar_detector.errors import BundleError

DEPLOY_DIR = Path(__file__).resolve().parents[2]


def minimal_bundle_json(onnx_sha):
    return {
        "bundle_format_version": 1,
        "network": "T_FFTRadNet",
        "dataset": "RADIal",
        "provenance": {
            "training_run": "run",
            "checkpoint": {"file": "c.pth", "epoch": 1, "sha256": "0" * 64},
            "code": {"git_commit": "abc1234", "uncommitted_changes": False},
            "export": {"date": "2026-11-30T10:00:00", "tools": {"torch": "2.1.2"}},
            "reference_accuracy": {"split": "test", "frames": 1, "backend": "torch_eager",
                                   "precision": "fp32", "metrics": {"AP": 90.0}},
        },
        "files": {"model.onnx": {"sha256": onnx_sha}},
        "input": {"shape": [512, 256, 16], "dtype": "complex64", "layout": "range,doppler,receiver"},
        "preprocessing": {"in_graph": []},
        "postprocessing": {},
        "precision": {"artifacts": {}},
        "outputs": {"classes": ["vehicle"], "detection_fields": ["score", "class_id"], "maps": {}},
    }


def make_bundle(tmp_path, **overrides):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"not really onnx")
    data = minimal_bundle_json(hashlib.sha256(onnx.read_bytes()).hexdigest())
    for key, value in overrides.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    (tmp_path / "bundle.json").write_text(json.dumps(data))
    return tmp_path


def test_loads_a_valid_bundle(tmp_path):
    bundle = load_bundle(make_bundle(tmp_path))
    assert bundle.network == "T_FFTRadNet" and bundle.path("model.onnx") == tmp_path / "model.onnx"


def test_unknown_format_version_refused_first(tmp_path):
    with pytest.raises(BundleError, match="format version 99"):
        load_bundle(make_bundle(tmp_path, bundle_format_version=99, network=None))


def test_schema_violation_refused(tmp_path):
    with pytest.raises(BundleError, match="outputs"):
        load_bundle(make_bundle(tmp_path, outputs=None))


def test_changed_file_refused(tmp_path):
    folder = make_bundle(tmp_path)
    with open(folder / "model.onnx", "ab") as f:
        f.write(b"x")
    with pytest.raises(BundleError, match="model.onnx"):
        load_bundle(folder)


def test_missing_listed_file_refused(tmp_path):
    folder = make_bundle(tmp_path)
    (folder / "model.onnx").unlink()
    with pytest.raises(BundleError, match="model.onnx"):
        load_bundle(folder)


def test_unlisted_model_refused(tmp_path):
    # without its entry under files, model.onnx would load without a checksum
    with pytest.raises(BundleError, match="model.onnx"):
        load_bundle(make_bundle(tmp_path, files={}))


def precision_record(file, source_sha256):
    return {"file": file, "source_sha256": source_sha256, "tool": "modelopt.autocast",
            "tool_version": "0.48.0", "settings": {"data_max": 512}, "fp32_nodes": [],
            "measured": {}, "calibration_frames": 256, "date": "2026-12-03T10:00:00"}


def bundle_with_fp16(tmp_path, record_source_sha=None):
    """A bundle listing model_fp16.onnx, with a precision record made from model.onnx unless
    record_source_sha says otherwise."""
    folder = make_bundle(tmp_path)
    data = json.loads((folder / "bundle.json").read_text())
    (folder / "model_fp16.onnx").write_bytes(b"not really fp16")
    data["files"]["model_fp16.onnx"] = {"sha256": hashlib.sha256(b"not really fp16").hexdigest()}
    source = record_source_sha or data["files"]["model.onnx"]["sha256"]
    data["precision"] = {"artifacts": {"fp16": precision_record("model_fp16.onnx", source)}}
    (folder / "bundle.json").write_text(json.dumps(data))
    return folder, data


def test_precision_record_loads(tmp_path):
    folder, _ = bundle_with_fp16(tmp_path)
    assert load_bundle(folder).precision["artifacts"]["fp16"]["file"] == "model_fp16.onnx"


def test_stale_precision_record_refused(tmp_path):
    # model.onnx re-exported after the FP16 file was made: the FP16 file is out of date
    folder, _ = bundle_with_fp16(tmp_path, record_source_sha="f" * 64)
    with pytest.raises(BundleError, match="fp16.*model.onnx"):
        load_bundle(folder)


def test_precision_record_file_must_be_listed(tmp_path):
    folder, data = bundle_with_fp16(tmp_path)
    del data["files"]["model_fp16.onnx"]
    (folder / "bundle.json").write_text(json.dumps(data))
    with pytest.raises(BundleError, match="model_fp16.onnx"):
        load_bundle(folder)


def test_schema_refuses_record_without_fp32_nodes(tmp_path):
    folder, data = bundle_with_fp16(tmp_path)
    del data["precision"]["artifacts"]["fp16"]["fp32_nodes"]
    (folder / "bundle.json").write_text(json.dumps(data))
    with pytest.raises(BundleError, match="fp32_nodes"):
        load_bundle(folder)


def test_schema_refuses_unknown_precision_key(tmp_path):
    folder, data = bundle_with_fp16(tmp_path)
    data["precision"]["artifacts"]["fp8"] = data["precision"]["artifacts"]["fp16"]
    (folder / "bundle.json").write_text(json.dumps(data))
    with pytest.raises(BundleError, match="fp8"):
        load_bundle(folder)


def test_packaged_schema_matches_source():
    source = DEPLOY_DIR / "bundle_schema.json"
    packaged = DEPLOY_DIR / "python" / "radar_detector" / "bundle_schema.json"
    assert json.loads(source.read_text()) == json.loads(packaged.read_text())
