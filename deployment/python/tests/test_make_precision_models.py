import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from radar_detector.bundle import load_bundle
from tests.helpers import tiny_conv_model
from tests.test_bundle import minimal_bundle_json
from tools import make_precision_models

FRAMES = 3


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FakeMaker:
    """Stands in for the ModelOpt subprocess: copies the model and returns a fixed record, and
    remembers what it was asked."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, precision, onnx_in, calibration, onnx_out, keep_fp32):
        self.calls.append({"precision": precision, "calibration": Path(calibration),
                           "calibration_existed": Path(calibration).is_file(), "keep_fp32": list(keep_fp32)})
        if self.fail:
            raise RuntimeError("maker failed")
        shutil.copy(onnx_in, onnx_out)
        nodes = ["big_conv", *keep_fp32] if precision == "fp16" else list(keep_fp32)
        return {"tool": "fake", "tool_version": "0", "settings": {}, "fp32_nodes": nodes,
                "measured": {"big_conv": 600.0} if precision == "fp16" else {}}


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    folder = tmp_path / "bundle"
    folder.mkdir()
    tiny_conv_model(folder / "model.onnx")
    (folder / "bundle.json").write_text(json.dumps(minimal_bundle_json(sha256(folder / "model.onnx"))))
    monkeypatch.setenv("TMP_ROOTDIR", str(tmp_path / "tmp"))
    monkeypatch.setattr(make_precision_models, "calibration_frames",
                        lambda bundle: np.ones((FRAMES, 1, 8, 8), np.float32))
    return folder


@pytest.fixture
def maker(monkeypatch):
    fake = FakeMaker()
    monkeypatch.setattr(make_precision_models, "run_maker", fake)
    return fake


def test_calibration_file_deleted_by_default(bundle, maker, tmp_path):
    make_precision_models.make(bundle)
    calibration = maker.calls[0]["calibration"]
    assert maker.calls[0]["calibration_existed"]
    assert calibration == tmp_path / "tmp" / "calibration" / "bundle.npz"
    assert not calibration.exists()


def test_calibration_file_deleted_when_a_step_fails(bundle, monkeypatch, tmp_path):
    monkeypatch.setattr(make_precision_models, "run_maker", FakeMaker(fail=True))
    with pytest.raises(RuntimeError):
        make_precision_models.make(bundle)
    assert not (tmp_path / "tmp" / "calibration" / "bundle.npz").exists()


def test_calibration_file_kept_on_request(bundle, maker):
    make_precision_models.make(bundle, keep_calibration=True)
    with np.load(maker.calls[0]["calibration"]) as frames:
        assert frames.files == ["input"] and frames["input"].shape == (FRAMES, 1, 8, 8)


def test_make_writes_records(bundle, maker):
    block = make_precision_models.make(bundle)
    loaded = load_bundle(bundle)
    source = loaded.raw["files"]["model.onnx"]["sha256"]
    assert loaded.precision == block
    for precision, name in (("fp16", "model_fp16.onnx"), ("int8", "model_int8.onnx")):
        assert loaded.raw["files"][name]["sha256"] == sha256(bundle / name)
        record = block["artifacts"][precision]
        assert record["file"] == name and record["source_sha256"] == source
        assert record["calibration_frames"] == FRAMES and record["tool"] == "fake"
    assert block["artifacts"]["fp16"]["measured"] == {"big_conv": 600.0}


def test_int8_excludes_fp16_fp32_nodes(bundle, maker):
    make_precision_models.make(bundle)
    assert [c["precision"] for c in maker.calls] == ["fp16", "int8"]
    assert maker.calls[0]["keep_fp32"] == [] and maker.calls[1]["keep_fp32"] == ["big_conv"]


def test_cli_keep_fp32_inherited_by_int8(bundle, maker, monkeypatch):
    monkeypatch.setattr("sys.argv", ["make_precision_models", str(bundle), "--keep-fp32", "head.1", "head.2"])
    make_precision_models.main()
    assert maker.calls[0]["keep_fp32"] == ["head.1", "head.2"]
    assert maker.calls[1]["keep_fp32"] == ["big_conv", "head.1", "head.2"]


def test_keep_fp32_requires_fp16(bundle, maker):
    with pytest.raises(SystemExit, match="--keep-fp32"):
        make_precision_models.make(bundle, ["int8"], keep_fp32=["head"])
    assert maker.calls == []


def test_int8_alone_uses_the_recorded_fp16_nodes(bundle, maker):
    make_precision_models.make(bundle, ["fp16"])
    make_precision_models.make(bundle, ["int8"])
    assert maker.calls[-1]["keep_fp32"] == ["big_conv"]
    assert set(load_bundle(bundle).precision["artifacts"]) == {"fp16", "int8"}


def test_remaking_fp16_alone_drops_the_int8_made_from_the_old_one(bundle, maker):
    make_precision_models.make(bundle)
    make_precision_models.make(bundle, ["fp16"])
    loaded = load_bundle(bundle)
    assert "int8" not in loaded.precision["artifacts"]
    assert "model_int8.onnx" not in loaded.raw["files"]


def test_maker_changing_the_source_model_refused(bundle, monkeypatch):
    def touching_maker(precision, onnx_in, calibration, onnx_out, keep_fp32):
        with open(onnx_in, "ab") as f:
            f.write(b"annotations")
        shutil.copy(onnx_in, onnx_out)
        return {"tool": "fake", "tool_version": "0", "settings": {}, "fp32_nodes": [], "measured": {}}

    monkeypatch.setattr(make_precision_models, "run_maker", touching_maker)
    before = (bundle / "bundle.json").read_text()
    with pytest.raises(SystemExit, match="model.onnx"):
        make_precision_models.make(bundle)
    assert (bundle / "bundle.json").read_text() == before
    assert not (bundle / "model_fp16.onnx").exists()


def test_int8_without_fp16_refused(bundle, maker):
    with pytest.raises(SystemExit, match="fp16"):
        make_precision_models.make(bundle, ["int8"])
    assert maker.calls == []


def test_calibration_frames_come_from_the_dataset_evaluation(monkeypatch):
    from types import SimpleNamespace
    from tools import evaluations
    asked = []

    def evaluation_for(network, dataset):
        asked.append((network, dataset))
        return SimpleNamespace(calibration_inputs=lambda bundle: np.ones((2, 3), np.float32))

    monkeypatch.setattr(evaluations, "evaluation_for", evaluation_for)
    frames = make_precision_models.calibration_frames(SimpleNamespace(network="T_RODNet", dataset="CRUW"))
    assert asked == [("T_RODNet", "CRUW")] and frames.shape == (2, 3)


def test_unknown_precision_refused(bundle, maker):
    with pytest.raises(SystemExit, match="fp8"):
        make_precision_models.make(bundle, ["fp8"])
