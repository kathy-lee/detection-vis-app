import json
import zipfile
from pathlib import Path

import pytest

from radar_detector.bundle import load_bundle
from tests.helpers import DATA, tiny_bundle
from tools import release


def installed_version():
    """The release is named after the installed library's version."""
    import importlib.metadata
    return importlib.metadata.version(release.DISTRIBUTION)

REFERENCE = {"AP": 96.84, "AR": 94.65, "freespace_mIoU": 80.01}


def metric_rows(deltas):
    metrics = {name: {"value": REFERENCE[name] + d, "reference": REFERENCE[name], "delta": d, "max_drop": 1.0,
                      "pass": d >= -1.0} for name, d in deltas.items()}
    return {"metrics": metrics, "pass": all(m["pass"] for m in metrics.values())}


def row(backend, precision, total_ms, deltas):
    accuracy = metric_rows(deltas)
    return {"backend": backend, "precision": precision, "result": "PASS" if accuracy["pass"] else "FAIL",
            "accuracy": accuracy, "latency_ms": {"total": {"median": total_ms, "p95": total_ms + 2, "p99": total_ms + 4}},
            "fps": 1000 / total_ms}


def report_for(bundle, rows=None):
    rows = rows if rows is not None else [
        row("onnx", "fp32", 46.4, {"AP": 0.0, "AR": 0.0, "freespace_mIoU": 0.0}),
        row("tensorrt", "fp16", 26.0, {"AP": -0.1, "AR": 0.05, "freespace_mIoU": -0.02}),
        row("tensorrt", "int8", 24.6, {"AP": -5.52, "AR": -4.71, "freespace_mIoU": -7.90}),
        {"backend": "tensorrt", "precision": "fp32", "result": "FAIL", "error": "no valid fp32 engine"},
    ]
    return {"bundle": {"network": bundle.network, "dataset": bundle.dataset,
                       "training_run": bundle.provenance["training_run"],
                       "epoch": bundle.provenance["checkpoint"]["epoch"], "files": bundle.raw["files"]},
            "reference": REFERENCE, "rate_hz": 5, "environment": {"gpu": "RTX 3090"}, "read_ahead": 2,
            "date": "2026-12-04_10-00-00", "rows": rows}


@pytest.fixture
def bundle_dir(tmp_path):
    folder = tiny_bundle(tmp_path, DATA / "tiny_fp32.onnx", DATA / "tiny_fp16.onnx")
    (folder / "engine_cache").mkdir()
    (folder / "engine_cache" / "fp16.engine").write_bytes(b"engine")
    return folder


def write_report(tmp_path, report):
    folder = tmp_path / "report"
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps(report))
    (folder / "report.md").write_text("# Benchmark\n")
    return folder / "report.json"


def fake_wheel(names):
    def build(out_dir: Path) -> Path:
        wheel = out_dir / "radar_detector-0.1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as z:
            for name in names:
                z.writestr(name, "")
        return wheel
    return build


GOOD_WHEEL = ["radar_detector/__init__.py", "radar_detector/bundle_schema.json",
              "radar_detector-0.1.0.dist-info/METADATA"]


@pytest.fixture
def no_side_effects(monkeypatch):
    monkeypatch.setattr(release, "build_wheel", fake_wheel(GOOD_WHEEL))
    monkeypatch.setattr(release, "environment", lambda: {"gpu": "RTX 3090"})
    monkeypatch.setattr(release, "run_test_suites", lambda: 0)
    monkeypatch.setattr(release, "pinned_requirements", lambda: ["nvidia-cudnn-cu13==9.28.1.4", "numpy==2.5.5"])


def test_pinned_requirements_follow_extras_and_skip_dev_tools():
    import importlib.metadata
    pins = release.pinned_requirements()
    assert "onnxruntime-gpu==1.32.0" in pins
    assert f"nvidia-cudnn-cu13=={importlib.metadata.version('nvidia-cudnn-cu13')}" in pins
    names = [p.split("==")[0] for p in pins]
    assert "radar-detector" not in names and "pytest" not in names and "nvidia-ml-py" not in names
    assert names == sorted(names) and len(names) == len(set(names))


def test_report_for_other_model_refused(bundle_dir):
    bundle = load_bundle(bundle_dir)
    report = report_for(bundle)
    report["bundle"]["files"] = json.loads(json.dumps(report["bundle"]["files"]))
    report["bundle"]["files"]["model_fp16.onnx"]["sha256"] = "0" * 64
    problems = release.check_report(bundle, report)
    assert any("model_fp16.onnx" in p for p in problems)


def test_report_without_file_list_refused(bundle_dir):
    bundle = load_bundle(bundle_dir)
    report = report_for(bundle)
    del report["bundle"]["files"]
    assert any("model.onnx" in p for p in release.check_report(bundle, report))


def test_limited_report_refused(bundle_dir):
    bundle = load_bundle(bundle_dir)
    report = report_for(bundle)
    report["limit"] = 50
    assert any("--limit" in p for p in release.check_report(bundle, report))


def test_no_passing_setting_refused(bundle_dir):
    bundle = load_bundle(bundle_dir)
    report = report_for(bundle, [row("tensorrt", "int8", 24.6, {"AP": -5.52, "AR": -4.71, "freespace_mIoU": -7.9})])
    assert any("PASS" in p for p in release.check_report(bundle, report))


def test_failed_tests_refused_and_nothing_left(bundle_dir, tmp_path, no_side_effects, monkeypatch):
    monkeypatch.setattr(release, "run_test_suites", lambda: 1)
    out_root = tmp_path / "releases"
    with pytest.raises(SystemExit, match="test"):
        release.make_release(bundle_dir, write_report(tmp_path, report_for(load_bundle(bundle_dir))), out_root)
    assert not out_root.exists() or not any(out_root.iterdir())


def test_wheel_with_tools_refused(bundle_dir, tmp_path, no_side_effects, monkeypatch):
    monkeypatch.setattr(release, "build_wheel", fake_wheel(GOOD_WHEEL + ["tools/benchmark.py"]))
    out_root = tmp_path / "releases"
    with pytest.raises(SystemExit, match="tools/benchmark.py"):
        release.make_release(bundle_dir, write_report(tmp_path, report_for(load_bundle(bundle_dir))), out_root,
                             run_tests=False)
    assert not out_root.exists() or not any(out_root.iterdir())


def test_release_layout(bundle_dir, tmp_path, no_side_effects):
    out_root = tmp_path / "releases"
    folder = release.make_release(bundle_dir, write_report(tmp_path, report_for(load_bundle(bundle_dir))), out_root)
    assert folder.parent == out_root and folder.name.startswith(f"radar_detector-{installed_version()}_run_")
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
    assert (folder / "library" / "constraints.txt").read_text() == "nvidia-cudnn-cu13==9.28.1.4\nnumpy==2.5.5\n"
    assert files == sorted(["library/radar_detector-0.1.0-py3-none-any.whl", "library/constraints.txt",
                            "bundle/bundle.json",
                            "bundle/model.onnx", "bundle/model_fp16.onnx", "acceptance/report.json",
                            "acceptance/report.md", "environment.json", "RELEASE_NOTES.md", "release.json"])
    assert (folder / "bundle" / "bundle.json").read_bytes() == (bundle_dir / "bundle.json").read_bytes()
    assert [p.name for p in out_root.iterdir()] == [folder.name]


def test_notes_recommend_only_passing_rows_and_list_limits(bundle_dir):
    bundle = load_bundle(bundle_dir)
    report = report_for(bundle)
    assert [(r["backend"], r["precision"]) for r in release.recommended(report)] == [("tensorrt", "fp16"),
                                                                                      ("onnx", "fp32")]
    notes = release.release_notes("0.1.0", bundle, report, None)
    recommended = notes.split("## Recommended settings")[1].split("## Known limits")[0]
    assert "| tensorrt | fp16 |" in recommended and "| onnx | fp32 |" in recommended
    assert "int8" not in recommended
    limits = notes.split("## Known limits")[1]
    assert "tensorrt int8: AP -5.52, AR -4.71, freespace_mIoU -7.90 (tolerance 1.0)" in limits
    assert "tensorrt fp32" in limits and "no valid fp32 engine" in limits
    assert "first release" in notes
    install = notes.split("## Install")[1].split("## Recommended settings")[0]
    assert "-c library/constraints.txt" in install
    assert bundle.raw["files"]["model.onnx"]["sha256"][:12] in notes


def test_notes_compare_with_previous_release(bundle_dir):
    bundle = load_bundle(bundle_dir)
    previous = {"library_version": "0.0.9", "model_sha256": "f" * 64, "recommended": {"onnx fp32": 50.0}}
    notes = release.release_notes("0.1.0", bundle, report_for(bundle), previous)
    changes = notes.split("## Changes since the previous release")[1]
    assert "0.0.9 → 0.1.0" in changes
    assert "ffffffffffff" in changes
    assert "added: tensorrt fp16" in changes
    assert "onnx fp32: 50.0 → 46.4 ms" in changes


def test_previous_release_found(bundle_dir, tmp_path, no_side_effects):
    out_root = tmp_path / "releases"
    report_path = write_report(tmp_path, report_for(load_bundle(bundle_dir)))
    first = release.make_release(bundle_dir, report_path, out_root)
    assert release.previous_release(out_root)["library_version"] == installed_version()
    assert json.loads((first / "release.json").read_text())["recommended"] == {"tensorrt fp16": 26.0,
                                                                                "onnx fp32": 46.4}
