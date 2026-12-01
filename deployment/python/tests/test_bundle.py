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
        "precision": {"pinned_fp32_layers": []},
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


def test_packaged_schema_matches_source():
    source = DEPLOY_DIR / "bundle_schema.json"
    packaged = DEPLOY_DIR / "python" / "radar_detector" / "bundle_schema.json"
    assert json.loads(source.read_text()) == json.loads(packaged.read_text())
