import json
import zipfile
from pathlib import Path

import pytest

from radar_detector.bundle import load_bundle
from tests.helpers import DATA, tiny_bundle
from tools import benchmark, release


def installed_version():
    """The release is named after the installed library's version."""
    import importlib.metadata
    return importlib.metadata.version(release.DISTRIBUTION)

REFERENCE = {"AP": 96.84, "AR": 94.65, "freespace_mIoU": 80.01}
STREAM = {"window": 16, "stride": 1, "covers": [15], "fill": "none", "frame_period_s": 1 / 30}
EVAL = dict(STREAM, stride=8, covers="all", combine="mean")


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


@pytest.fixture
def stream_bundle(bundle_dir):
    folder = bundle_dir.rename(bundle_dir.with_name("run_stream"))
    path = folder / "bundle.json"
    data = json.loads(path.read_text())
    data["temporal"] = STREAM
    data["provenance"]["published_accuracy"] = {
        "metrics": {"AP": 83.27, "AR": 86.98}, "source": "T-RODNet paper, Table I", "reproduced": True}
    path.write_text(json.dumps(data))
    return load_bundle(folder)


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


def test_report_records_temporal_setting(stream_bundle):
    assert benchmark.report_bundle(stream_bundle)["temporal"] == STREAM


@pytest.mark.parametrize("recorded", [EVAL, None])
def test_other_or_missing_temporal_setting_refused(stream_bundle, tmp_path, no_side_effects, recorded):
    report = report_for(stream_bundle)
    if recorded:
        report["bundle"]["temporal"] = report["temporal"] = recorded
    with pytest.raises(SystemExit, match="release refused"):
        release.make_release(stream_bundle.folder, write_report(tmp_path, report), tmp_path / "releases")


def test_existing_report_with_temporal_at_top_level(stream_bundle):
    report = report_for(stream_bundle)
    report["temporal"] = STREAM
    assert release.check_report(stream_bundle, report) == []
    report["temporal"] = EVAL
    assert release.check_report(stream_bundle, report)


@pytest.mark.parametrize("header, top", [(EVAL, STREAM), (STREAM, EVAL)])
def test_conflicting_temporal_settings_refused(stream_bundle, header, top):
    report = report_for(stream_bundle)
    report["bundle"]["temporal"] = header
    report["temporal"] = top
    assert any("temporal" in reason for reason in release.check_report(stream_bundle, report))


def test_old_report_without_temporal_still_accepted(bundle_dir):
    bundle = load_bundle(bundle_dir)
    assert release.check_report(bundle, report_for(bundle)) == []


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
    assert folder.parent == out_root and folder.name.startswith(f"radar_detector-{installed_version()}_{bundle_dir.name}_")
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


@pytest.mark.parametrize("verdict, limit", [
    ("no", "onnx fp32: cannot keep up with 30 Hz, 46.0 ms per frame on average against 33.3 ms"),
    ("with buffering", "onnx fp32: some frames miss the 33.3 ms deadline (p99 49.4 ms)"),
    ("yes", None)])
def test_notes_name_settings_that_miss_the_deadline(stream_bundle, verdict, limit):
    report = report_for(stream_bundle)
    report["rate_hz"] = 30
    onnx, tensorrt = report["rows"][:2]
    # the average over all frames decides, not the one over the frames with inference
    onnx.update(library_ms={"mean": 48.0, "p99": 49.4}, library_mean_ms=46.0, meets_deadline=verdict)
    tensorrt.update(library_ms={"mean": 27.0, "p99": 29.0}, library_mean_ms=26.0, meets_deadline="yes")
    notes = release.release_notes("0.2.1", stream_bundle, report, None)
    recommended = notes.split("## Recommended settings")[1].split("## Known limits")[0]
    assert "| 29.0 | yes |" in recommended and f"| 49.4 | {verdict} |" in recommended
    limits = notes.split("## Known limits")[1]
    assert "tensorrt fp16" not in limits
    assert (limit in limits) if limit else ("onnx fp32" not in limits)


def test_notes_from_a_report_without_speed_verdicts(bundle_dir):
    bundle = load_bundle(bundle_dir)
    notes = release.release_notes("0.2.1", bundle, report_for(bundle), None)
    assert "| — | — |" in notes and "deadline (p99" not in notes and "cannot keep up" not in notes


def test_notes_compare_with_previous_release(bundle_dir):
    bundle = load_bundle(bundle_dir)
    previous = {"library_version": "0.0.9", "model_sha256": "f" * 64, "recommended": {"onnx fp32": 50.0}}
    notes = release.release_notes("0.1.0", bundle, report_for(bundle), previous)
    changes = notes.split("## Changes since the previous release")[1]
    assert "0.0.9 → 0.1.0" in changes
    assert "ffffffffffff" in changes
    assert "added: tensorrt fp16" in changes
    assert "onnx fp32: 50.0 → 46.4 ms" in changes


@pytest.mark.parametrize("old_version, noted", [("0.2.0", True), ("0.2.1", False)])
def test_notes_say_that_the_median_total_is_measured_differently(stream_bundle, old_version, noted):
    previous = {"library_version": old_version, "model_sha256": "f" * 64, "recommended": {"onnx fp32": 0.9}}
    notes = release.release_notes("0.2.1", stream_bundle, report_for(stream_bundle), previous)
    assert ("the measurement changed, not the speed" in notes) == noted


def test_single_frame_notes_do_not_mention_the_changed_median(bundle_dir):
    previous = {"library_version": "0.2.0", "model_sha256": "f" * 64, "recommended": {"onnx fp32": 46.0}}
    bundle = load_bundle(bundle_dir)
    assert "the measurement changed" not in release.release_notes("0.2.1", bundle, report_for(bundle), previous)


def test_previous_release_found(bundle_dir, tmp_path, no_side_effects):
    out_root = tmp_path / "releases"
    report_path = write_report(tmp_path, report_for(load_bundle(bundle_dir)))
    first = release.make_release(bundle_dir, report_path, out_root)
    assert release.previous_release(out_root, load_bundle(bundle_dir))["library_version"] == installed_version()
    assert json.loads((first / "release.json").read_text())["recommended"] == {"tensorrt fp16": 26.0,
                                                                                "onnx fp32": 46.4}


def test_previous_release_matches_bundle_even_when_training_run_is_shared(stream_bundle, tmp_path):
    for day, name in enumerate(["run_stream", "run_eval", None], start=1):
        record = {"training_run": "run", "date": f"2026-12-0{day}"}
        if name:
            record["bundle"] = name
        folder = tmp_path / str(day)
        folder.mkdir()
        (folder / "release.json").write_text(json.dumps(record))
    assert release.previous_release(tmp_path, stream_bundle)["bundle"] == "run_stream"


def test_legacy_release_matches_single_frame_training_run_only(bundle_dir, tmp_path):
    for day, run in enumerate(["run", "other"], start=1):
        folder = tmp_path / str(day)
        folder.mkdir()
        (folder / "release.json").write_text(json.dumps({"training_run": run, "date": f"2026-12-0{day}"}))
    assert release.previous_release(tmp_path, load_bundle(bundle_dir))["training_run"] == "run"


def test_stream_release_identity(stream_bundle, tmp_path, no_side_effects):
    report = report_for(stream_bundle)
    report["bundle"]["temporal"] = STREAM
    folder = release.make_release(stream_bundle.folder, write_report(tmp_path, report), tmp_path / "releases")
    assert folder.name.startswith(f"radar_detector-{installed_version()}_run_stream_")
    record = json.loads((folder / "release.json").read_text())
    assert record["bundle"] == "run_stream"
    assert record["temporal"] == STREAM


def test_notes_describe_stream_coverage(stream_bundle):
    notes = release.release_notes("0.2.0", stream_bundle, report_for(stream_bundle), None).lower()
    assert "window 16" in notes and "stride 1" in notes
    assert "first 15 frames of each recording get no result" in notes


def test_notes_describe_eval_tail(bundle_dir):
    path = bundle_dir / "bundle.json"
    data = json.loads(path.read_text())
    data["temporal"] = EVAL
    path.write_text(json.dumps(data))
    bundle = load_bundle(bundle_dir)
    notes = release.release_notes("0.2.0", bundle, report_for(bundle), None).lower()
    assert "stride 8" in notes and "up to 7" in notes


def test_notes_distinguish_published_accuracy_from_stream(stream_bundle):
    notes = release.release_notes("0.2.0", stream_bundle, report_for(stream_bundle), None).lower()
    assert "83.27" in notes and "86.98" in notes
    assert "reproduced" in notes and "published setting" in notes


def test_notes_explain_list_return_when_upgrading(bundle_dir):
    bundle = load_bundle(bundle_dir)
    previous = {"library_version": "0.1.0", "model_sha256": "f" * 64, "recommended": {}}
    notes = release.release_notes("0.2.0", bundle, report_for(bundle), previous)
    assert "detect() now returns a list" in notes
