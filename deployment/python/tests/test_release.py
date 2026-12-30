import json
import re
import subprocess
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
    folder.mkdir(exist_ok=True)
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


# ---- releases of the C++ library -------------------------------------------------------------

EXACT = {"AP": 0.0, "AR": 0.0, "freespace_mIoU": 0.0}
TOO_LOW = {"AP": -5.52, "AR": -4.71, "freespace_mIoU": -7.90}
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def library_row(library, version, precision, total_ms, library_median, library_p99, deltas=EXACT):
    measured = row("tensorrt", precision, total_ms, deltas)
    measured.update(library=library, library_version=version, meets_deadline="yes", library_mean_ms=library_median,
                    library_ms={"median": library_median, "p99": library_p99})
    return measured


def python_rows():
    onnx = row("onnx", "fp32", 46.4, EXACT)
    onnx.update(library="python", library_version="0.2.2")
    return [onnx, library_row("python", "0.2.2", "fp32", 30.0, 28.0, 29.0),
            library_row("python", "0.2.2", "fp16", 26.0, 24.0, 25.0)]


def cpp_rows(deltas=EXACT, fp32=(27.0, 28.0)):
    return [library_row("cpp", "0.1.0", "fp32", 29.0, *fp32, deltas),
            library_row("cpp", "0.1.0", "fp16", 25.0, 23.0, 24.0, deltas)]


class FakeCommands:
    """Stands in for the commands that build and test the packed C++ source."""

    def __init__(self, failing=None):
        self.calls, self.failing = [], failing

    def __call__(self, command, cwd):
        command = [str(part) for part in command]
        self.calls.append((command, Path(cwd)))
        if self.failing and self.failing in command:
            return 1, "first line\nerror: the compiler said no\n"
        if command[-1] == "--version":
            return 0, "cmake version 3.28.3\n\nCMake suite maintained and supported by Kitware.\n"
        if "-S" in command:
            return 0, "-- The CXX compiler identification is GNU 13.3.0\n-- Configuring done\n"
        return 0, "ok\n"

    def argument(self, flag):
        """The value that follows the flag in the first command holding it."""
        command = next(c for c, _ in self.calls if flag in c)
        return command[command.index(flag) + 1]


@pytest.fixture
def cpp_side_effects(tmp_path, monkeypatch):
    """A small source tree and SDK in place of the repository's and the workstation's; the
    Python side of the release tool must not run at all."""
    source = tmp_path / "source"
    files = {"CMakeLists.txt": "project(radar_detector VERSION 0.1.0 LANGUAGES CXX)\n", "src/detector.cpp": "",
             "bundle_schema.json": "{}", "tests/data/models/tiny_fp32.onnx": "onnx"}
    for name, text in files.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(text)
    sdk = tmp_path / "sdk"
    (sdk / "tensorrt" / "include").mkdir(parents=True)
    (sdk / "tensorrt" / "include" / "NvInferVersion.h").write_text(
        "#define TRT_MAJOR_ENTERPRISE 11\n#define TRT_MINOR_ENTERPRISE 5\n#define TRT_PATCH_ENTERPRISE 0\n"
        "#define TRT_BUILD_ENTERPRISE 63\n#define NV_TENSORRT_MAJOR TRT_MAJOR_ENTERPRISE //!< major\n")
    (sdk / "cuda" / "lib").mkdir(parents=True)
    (sdk / "cuda" / "lib" / "libcudart.so.13.5.37").write_bytes(b"")
    (sdk / "cuda" / "lib" / "libcudart.so").symlink_to("libcudart.so.13.5.37")

    def must_not_run(*args, **kwargs):
        raise AssertionError("a C++ release must not build the wheel or run the Python suites")

    monkeypatch.setattr(release, "cpp_source", lambda: (COMMIT, {name: source / name for name in files}))
    monkeypatch.setattr(release, "cpp_version", lambda: "0.1.0")
    monkeypatch.setattr(release, "sdk_folders", lambda: (sdk / "tensorrt", sdk / "cuda"))
    for name in ("build_wheel", "run_test_suites", "environment", "pinned_requirements"):
        monkeypatch.setattr(release, name, must_not_run)
    return source


def cpp_release(bundle_dir, tmp_path, rows=None, commands=None):
    report = report_for(load_bundle(bundle_dir), rows if rows is not None else python_rows() + cpp_rows())
    return release.make_release(bundle_dir, write_report(tmp_path, report), tmp_path / "releases", library="cpp",
                                run_command=commands or FakeCommands())


def nothing_released(tmp_path):
    out_root = tmp_path / "releases"
    return not out_root.exists() or not any(out_root.iterdir())


def test_cpp_release_layout(bundle_dir, tmp_path, cpp_side_effects):
    folder = cpp_release(bundle_dir, tmp_path)
    assert folder.name.startswith(f"radar_detector_cpp-0.1.0_{bundle_dir.name}_")
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
    assert files == sorted(["library/cpp/CMakeLists.txt", "library/cpp/src/detector.cpp",
                            "library/cpp/bundle_schema.json", "library/cpp/tests/data/models/tiny_fp32.onnx",
                            "bundle/bundle.json", "bundle/model.onnx", "bundle/model_fp16.onnx",
                            "acceptance/report.json", "acceptance/report.md", "RELEASE_NOTES.md", "release.json"])
    assert (folder / "acceptance" / "report.json").read_bytes() == (tmp_path / "report" / "report.json").read_bytes()
    assert [p.name for p in (tmp_path / "releases").iterdir()] == [folder.name]


def test_cpp_release_record(bundle_dir, tmp_path, cpp_side_effects):
    record = json.loads((cpp_release(bundle_dir, tmp_path) / "release.json").read_text())
    assert record["library"] == "cpp" and record["library_version"] == "0.1.0"
    assert record["baseline"] == {"library": "python", "version": "0.2.2"}
    assert record["tensorrt"] == "11.5.0.63" and record["cuda_runtime"] == "13.5.37"
    assert record["compiler"] == "GNU 13.3.0" and record["cmake"] == "3.28.3"
    assert record["source_commit"] == COMMIT
    assert record["bundle"] == bundle_dir.name
    assert record["model_sha256"] == load_bundle(bundle_dir).raw["files"]["model.onnx"]["sha256"]
    assert record["recommended"] == {"tensorrt fp16 (C++)": 25.0, "tensorrt fp32 (C++)": 29.0}


def test_cpp_release_refused_without_cpp_rows(bundle_dir, tmp_path, cpp_side_effects):
    with pytest.raises(SystemExit, match="--cpp-build"):
        cpp_release(bundle_dir, tmp_path, python_rows())
    assert nothing_released(tmp_path)


def test_cpp_release_refused_when_the_report_measured_another_version(bundle_dir, tmp_path, cpp_side_effects):
    """The report must describe the source that is packed: the source says 0.1.0."""
    earlier = [dict(r, library_version="0.0.9") for r in cpp_rows()]
    with pytest.raises(SystemExit, match=r"C\+\+ library 0\.0\.9.*packs 0\.1\.0.*--cpp-build"):
        cpp_release(bundle_dir, tmp_path, python_rows() + earlier)
    assert nothing_released(tmp_path)


def released_earlier(bundle_dir, tmp_path):
    """A C++ release, moved aside so that the next one, made within the same second, gets a
    folder of its own."""
    return cpp_release(bundle_dir, tmp_path).rename(tmp_path / "releases" / "earlier")


def test_cpp_release_refused_when_the_same_version_has_other_source(bundle_dir, tmp_path, cpp_side_effects):
    released_earlier(bundle_dir, tmp_path)
    (cpp_side_effects / "src" / "detector.cpp").write_text("changed")
    with pytest.raises(SystemExit, match=r"(?s)release earlier has the same version 0\.1\.0 but other source"
                                         r".*src/detector\.cpp.*new version number.*delete that release"):
        cpp_release(bundle_dir, tmp_path)
    assert [p.name for p in (tmp_path / "releases").iterdir()] == ["earlier"]


def test_cpp_release_refused_when_the_same_version_has_another_set_of_files(bundle_dir, tmp_path, cpp_side_effects,
                                                                            monkeypatch):
    released_earlier(bundle_dir, tmp_path)
    (cpp_side_effects / "src" / "added.cpp").write_text("")
    _, files = release.cpp_source()
    files = {name: path for name, path in files.items() if name != "src/detector.cpp"}
    files["src/added.cpp"] = cpp_side_effects / "src" / "added.cpp"
    monkeypatch.setattr(release, "cpp_source", lambda: (COMMIT, files))
    with pytest.raises(SystemExit, match=r"(?s)other source.*src/added\.cpp.*src/detector\.cpp"):
        cpp_release(bundle_dir, tmp_path)
    assert [p.name for p in (tmp_path / "releases").iterdir()] == ["earlier"]


def test_cpp_release_of_the_same_version_and_source_is_made_again(bundle_dir, tmp_path, cpp_side_effects,
                                                                   monkeypatch):
    """A later commit that leaves the packed files alone is the same source; with a new report,
    for example after a change of the driver, it is released again."""
    released_earlier(bundle_dir, tmp_path)
    _, files = release.cpp_source()
    monkeypatch.setattr(release, "cpp_source", lambda: ("f" * 40, files))
    measured_again = python_rows() + [dict(r, load_s=9.9) for r in cpp_rows()]
    notes = (cpp_release(bundle_dir, tmp_path, measured_again) / "RELEASE_NOTES.md").read_text()
    assert "- library: unchanged (0.1.0)" in notes


def test_cpp_release_refused_when_nothing_changed_since_the_previous_one(bundle_dir, tmp_path, cpp_side_effects):
    released_earlier(bundle_dir, tmp_path)
    with pytest.raises(SystemExit, match=r"release refused: nothing changed since release earlier: "
                                         r"same version 0\.1\.0, same source, same bundle, same report"):
        cpp_release(bundle_dir, tmp_path)
    assert [p.name for p in (tmp_path / "releases").iterdir()] == ["earlier"]


def test_cpp_release_with_a_changed_bundle_json_is_made_again(bundle_dir, tmp_path, cpp_side_effects):
    earlier = released_earlier(bundle_dir, tmp_path)
    (earlier / "bundle" / "bundle.json").write_text("{}")
    assert cpp_release(bundle_dir, tmp_path).name != "earlier"


def test_cpp_release_of_a_new_version_may_have_other_source(bundle_dir, tmp_path, cpp_side_effects, monkeypatch):
    released_earlier(bundle_dir, tmp_path)
    (cpp_side_effects / "src" / "detector.cpp").write_text("changed")
    monkeypatch.setattr(release, "cpp_version", lambda: "0.1.1")
    rows = python_rows() + [dict(r, library_version="0.1.1") for r in cpp_rows()]
    notes = (cpp_release(bundle_dir, tmp_path, rows) / "RELEASE_NOTES.md").read_text()
    assert "- library: 0.1.0 → 0.1.1" in notes


def test_cpp_release_needs_a_row_for_every_tensorrt_precision(bundle_dir):
    bundle = load_bundle(bundle_dir)
    only_fp32 = report_for(bundle, python_rows() + cpp_rows()[:1])
    problems = release.check_report(bundle, only_fp32, "cpp")
    assert any("fp16" in p and "--cpp-build" in p for p in problems) and not any("fp32" in p for p in problems)
    assert release.check_report(bundle, report_for(bundle, python_rows() + cpp_rows()), "cpp") == []


def test_cpp_row_that_was_not_measured_counts_as_missing(bundle_dir):
    bundle = load_bundle(bundle_dir)
    unmeasured = {"library": "cpp", "library_version": None, "backend": "tensorrt", "precision": "fp16",
                  "result": "FAIL", "error": "no valid fp16 engine in the cache"}
    report = report_for(bundle, python_rows() + cpp_rows()[:1] + [unmeasured])
    assert any("fp16" in p and "no valid fp16 engine" in p for p in release.check_report(bundle, report, "cpp"))


def test_cpp_release_judges_accuracy_by_the_cpp_rows_only(bundle_dir):
    bundle = load_bundle(bundle_dir)
    report = report_for(bundle, python_rows() + cpp_rows(TOO_LOW))
    assert any("PASS" in p for p in release.check_report(bundle, report, "cpp"))
    assert release.check_report(bundle, report) == []


def test_python_release_judges_accuracy_by_the_python_rows_only(bundle_dir):
    bundle = load_bundle(bundle_dir)
    failing = [dict(r, result="FAIL") for r in python_rows()]
    assert any("PASS" in p for p in release.check_report(bundle, report_for(bundle, failing + cpp_rows())))


def test_python_release_does_not_read_cpp_rows(bundle_dir, tmp_path, no_side_effects):
    bundle = load_bundle(bundle_dir)
    made = {}
    for name, rows in (("with", python_rows() + cpp_rows(TOO_LOW)), ("without", python_rows())):
        (tmp_path / name).mkdir()
        report_path = write_report(tmp_path / name, report_for(bundle, rows))
        made[name] = release.make_release(bundle_dir, report_path, tmp_path / name / "releases")

    def content(folder):
        files = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
        del files["acceptance/report.json"]
        record = json.loads(files.pop("release.json"))
        del record["date"]
        return files, record

    assert content(made["with"]) == content(made["without"])
    assert "C++" not in (made["with"] / "RELEASE_NOTES.md").read_text()


def test_cpp_notes_recommend_cpp_rows_only(bundle_dir):
    bundle = load_bundle(bundle_dir)
    report = report_for(bundle, python_rows() + cpp_rows())
    notes = release.release_notes("0.1.0", bundle, report, None, "cpp")
    assert notes.startswith(f"# radar_detector (C++) 0.1.0 with {bundle_dir.name}\n")
    versions = notes.split("## Versions")[1].split("##")[0]
    assert "library/cpp/" in versions and "Python library 0.2.2" in versions
    recommended = notes.split("## Recommended settings")[1].split("## Known limits")[0]
    assert "| tensorrt | fp16 | 25.0 |" in recommended and "| tensorrt | fp32 | 29.0 |" in recommended
    assert "onnx" not in recommended and "| 26.0 |" not in recommended and "| 30.0 |" not in recommended
    assert "- none found in the benchmark" in notes.split("## Known limits")[1]
    assert ".whl" not in notes and "constraints.txt" not in notes
    assert "library/cpp/README.md" in notes.split("## Install")[1].split("##")[0]
    assert "- first C++ release" in notes.split("## Changes since the previous release")[1]


@pytest.mark.parametrize("fp32, listed", [((28.0, 28.0), True), ((27.0, 29.0), True), ((29.5, 28.5), True),
                                          ((27.9, 28.9), False)])
def test_cpp_notes_list_rows_not_below_the_python_library(bundle_dir, fp32, listed):
    """The Python fp32 row has a library median of 28.0 and a 99th percentile of 29.0 ms."""
    bundle = load_bundle(bundle_dir)
    report = report_for(bundle, python_rows() + cpp_rows(fp32=fp32))
    limits = release.release_notes("0.1.0", bundle, report, None, "cpp").split("## Known limits")[1].split("##")[0]
    assert "tensorrt fp16 (C++)" not in limits
    assert ("tensorrt fp32 (C++): not below the Python library" in limits) == listed
    if listed:
        assert f"median {fp32[0]:.1f} against 28.0 ms" in limits and f"p99 {fp32[1]:.1f} against 29.0 ms" in limits


def test_cpp_notes_list_failing_cpp_rows_and_no_python_rows(bundle_dir):
    bundle = load_bundle(bundle_dir)
    python_failing = [dict(r, result="FAIL") for r in python_rows()]
    cpp = cpp_rows()[:1] + [library_row("cpp", "0.1.0", "fp16", 25.0, 23.0, 24.0, TOO_LOW)]
    notes = release.release_notes("0.1.0", bundle, report_for(bundle, python_failing + cpp), None, "cpp")
    limits = notes.split("## Known limits")[1].split("##")[0]
    assert "tensorrt fp16 (C++): AP -5.52" in limits
    assert "onnx" not in limits and "- tensorrt fp32:" not in limits and "- tensorrt fp16:" not in limits


def test_cpp_notes_compare_with_the_previous_cpp_release(bundle_dir):
    bundle = load_bundle(bundle_dir)
    previous = {"library": "cpp", "library_version": "0.1.0", "model_sha256": "f" * 64,
                "recommended": {"tensorrt fp16 (C++)": 26.5}}
    notes = release.release_notes("0.1.1", bundle, report_for(bundle, python_rows() + cpp_rows()), previous, "cpp")
    changes = notes.split("## Changes since the previous release")[1]
    assert "0.1.0 → 0.1.1" in changes and "tensorrt fp16 (C++): 26.5 → 25.0 ms" in changes
    assert "added: tensorrt fp32 (C++)" in changes
    assert "detect() now returns a list" not in changes


def test_each_library_finds_only_its_own_previous_release(bundle_dir, tmp_path):
    bundle = load_bundle(bundle_dir)
    for day, library in enumerate([None, "cpp", "python"], start=1):
        record = {"bundle": bundle_dir.name, "date": f"2026-12-0{day}", "library_version": f"{day}"}
        if library:
            record["library"] = library
        (tmp_path / str(day)).mkdir()
        (tmp_path / str(day) / "release.json").write_text(json.dumps(record))
    assert release.previous_release(tmp_path, bundle, "cpp")["library_version"] == "2"
    assert release.previous_release(tmp_path, bundle)["library_version"] == "3"
    (tmp_path / "3" / "release.json").unlink()
    assert release.previous_release(tmp_path, bundle)["library_version"] == "1"
    (tmp_path / "2" / "release.json").unlink()
    assert release.previous_release(tmp_path, bundle, "cpp") is None


def test_packed_source_is_built_and_tested_where_it_was_copied(bundle_dir, tmp_path, cpp_side_effects):
    commands = FakeCommands()
    cpp_release(bundle_dir, tmp_path, commands=commands)
    source, build = Path(commands.argument("-S")), Path(commands.argument("-B"))
    assert source.is_relative_to(tmp_path / "releases") and source.parts[-2:] == ("library", "cpp")
    assert not build.is_relative_to(release.REPO_ROOT) and not build.is_relative_to(tmp_path / "releases")
    configure = next(c for c, _ in commands.calls if "-S" in c)
    assert f"-DTENSORRT_ROOT={tmp_path / 'sdk' / 'tensorrt'}" in configure
    assert f"-DCUDA_ROOT={tmp_path / 'sdk' / 'cuda'}" in configure
    assert ["cmake", "--build", str(build)] in [c for c, _ in commands.calls]
    tests = next(c for c, _ in commands.calls if c[0] == "ctest")
    assert commands.argument("--test-dir") == str(build) and tests[tests.index("-L") + 1] == "unit"
    assert not build.exists()


@pytest.mark.parametrize("failing, step", [("-S", "configure"), ("--build", "build"), ("ctest", "unit tests")])
def test_packed_source_that_fails_stops_the_release(bundle_dir, tmp_path, cpp_side_effects, failing, step):
    with pytest.raises(SystemExit) as refused:
        cpp_release(bundle_dir, tmp_path, commands=FakeCommands(failing))
    message = str(refused.value)
    assert "release refused" in message and step in message and "error: the compiler said no" in message
    assert nothing_released(tmp_path)


def test_sdk_versions_are_read_from_the_sdk_folders(tmp_path, cpp_side_effects):
    assert release.sdk_versions(*release.sdk_folders()) == {"tensorrt": "11.5.0.63", "cuda_runtime": "13.5.37"}


def test_cpp_version_is_read_from_the_cmake_project(tmp_path):
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\nproject(radar_detector VERSION 1.2.3 LANGUAGES CXX)\n")
    assert release.cpp_version(tmp_path) == "1.2.3"
    assert re.fullmatch(r"\d+\.\d+\.\d+", release.cpp_version())


def git(folder, *arguments):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *arguments],
                   cwd=folder, check=True, capture_output=True)


@pytest.fixture
def source_repository(tmp_path):
    """A repository shaped like deployment/: the C++ folder, the schema, the Python test models."""
    for name in ("cpp/CMakeLists.txt", "cpp/src/detector.cpp", "bundle_schema.json",
                 "python/tests/data/tiny_fp32.onnx", "python/tests/data/other.bin", "python/tools/release.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "source")
    (tmp_path / "cpp" / "build").mkdir()
    (tmp_path / "cpp" / "build" / "left_over.o").write_text("not tracked")
    return tmp_path


def test_cpp_source_is_the_tracked_files(source_repository):
    commit, files = release.cpp_source(source_repository)
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert files == {"CMakeLists.txt": source_repository / "cpp" / "CMakeLists.txt",
                     "src/detector.cpp": source_repository / "cpp" / "src" / "detector.cpp",
                     "bundle_schema.json": source_repository / "bundle_schema.json",
                     "tests/data/models/tiny_fp32.onnx": source_repository / "python/tests/data/tiny_fp32.onnx"}


def test_cpp_source_with_uncommitted_changes_is_refused(source_repository):
    (source_repository / "cpp" / "src" / "detector.cpp").write_text("changed")
    with pytest.raises(SystemExit, match="src/detector.cpp"):
        release.cpp_source(source_repository)
