import contextlib
from pathlib import Path

import pytest

import radar_detector
from radar_detector.errors import EngineError
from tools import benchmark, metrics
from tools.benchmark import evaluate_row, render_markdown, resolve_max_drop, settings
from tools.evaluations.paths import evaluation_dir, ground_truth_path

ALL_FILES = {"model.onnx", "model_fp16.onnx", "model_int8.onnx"}


def test_settings_all_available():
    assert settings(["onnx", "tensorrt"], None, ALL_FILES) == [
        ("onnx", "fp32"), ("onnx", "fp16"), ("tensorrt", "fp32"), ("tensorrt", "fp16"), ("tensorrt", "int8")]


def test_settings_follow_files():
    assert len(settings(["onnx", "tensorrt"], None, ALL_FILES - {"model_int8.onnx"})) == 4


def test_settings_unavailable_refused():
    with pytest.raises(SystemExit, match="onnx int8"):
        settings(["onnx"], ["int8"], ALL_FILES)


def test_requested_setting_without_file_refused():
    with pytest.raises(SystemExit, match="tensorrt int8"):
        settings(["tensorrt"], ["int8"], {"model.onnx"})


def test_missing_engine_row_failed(monkeypatch):
    class NoEngineDetector:
        def __init__(self, *args, **kwargs):
            assert kwargs.get("build_engine") is False
            raise EngineError("no valid int8 engine")

    monkeypatch.setattr(radar_detector, "Detector", NoEngineDetector)
    monkeypatch.setattr(metrics, "GpuMemoryPeak", contextlib.nullcontext)
    row = benchmark.run_setting("/bundle", "tensorrt", "int8", 0, 5.0, None)
    assert row["result"] == "FAIL" and "tools.build_engine" in row["error"]


def test_frames_closed_when_detection_fails(tmp_path, monkeypatch):
    import numpy as np
    from radar_detector.errors import BackendError
    from tools.sources import read_ahead
    from tools.sources.radial_source import Frame

    bundle = tmp_path / "bundle"
    evaluation_dir(bundle).mkdir(parents=True)
    np.savez(ground_truth_path(bundle), sample_ids=np.array([1, 2]),
             rd_files=np.array(["fft_000001.npy", "fft_000002.npy"]))
    closed = []

    def frames(source, depth):
        try:
            for sample in source.sample_ids:
                yield Frame(frame_id=sample, timestamp=None, data=np.zeros(1), read_s=0.001)
        finally:
            closed.append(True)

    class FailingDetector:
        load_seconds, backend_options = 0.0, {}

        def __init__(self, *args, **kwargs):
            pass

        def detect(self, *args, **kwargs):
            raise BackendError("non-finite values in network output 'detection'")

    monkeypatch.setattr(read_ahead, "read_ahead", frames)
    monkeypatch.setattr(radar_detector, "Detector", FailingDetector)
    monkeypatch.setattr(metrics, "GpuMemoryPeak", contextlib.nullcontext)
    with pytest.raises(BackendError):
        benchmark.run_setting(str(bundle), "onnx", "fp32", 0, 5.0, None)
    assert closed == [True]


def test_report_md_lists_failed_row_and_tensorrt_options():
    latency = {s: {"median": 10.0, "p95": 12.0, "p99": 15.0} for s in benchmark.STAGES}
    passing = evaluate_row(REFERENCE, REFERENCE, drops())
    ok = {"backend": "tensorrt", "precision": "fp32", "result": "PASS", "accuracy": passing, "latency_ms": latency,
          "fps": 100.0, "deadline_miss_rate": 0.0, "peak_gpu_mb": 900.0, "peak_rss_mb": 1500.0, "load_s": 2.0,
          "frames": 1035, "backend_options": {"tf32": False, "engine": "cached", "build_seconds": None}}
    failed = {"backend": "tensorrt", "precision": "int8", "result": "FAIL",
              "error": "no engine; run python -m tools.build_engine /b"}
    report = {"bundle": {"network": "T_FFTRadNet", "dataset": "RADIal", "training_run": "run", "epoch": 131},
              "reference": REFERENCE, "rate_hz": 5, "environment": {"gpu": "RTX 3090"}, "date": "2026-12-03",
              "rows": [ok, failed]}
    md = render_markdown(report)
    assert "tf32=False" in md and "engine=cached" in md
    assert any("int8" in line and "tools.build_engine" in line for line in md.splitlines())


def test_evaluation_data_lives_beside_the_bundle():
    bundle = Path("/data/bundles/RUN")
    assert evaluation_dir(bundle) == Path("/data/bundles/RUN_evaluation")
    assert ground_truth_path(bundle) == Path("/data/bundles/RUN_evaluation/radial_test_ground_truth.npz")

REFERENCE = {"AP": 90.5, "AR": 89.9, "freespace_mIoU": 79.6}
SETTINGS = {"max_drop": 1.0, "overrides": {"T_FFTRadNet/RADIal": {"freespace_mIoU": 2.0}}, "rate_hz": 5}


def drops(**kw):
    return {"AP": 1.0, "AR": 1.0, "freespace_mIoU": 1.0, **kw}


def test_row_passes_within_tolerance():
    row = evaluate_row({"AP": 89.6, "AR": 89.9, "freespace_mIoU": 79.6}, REFERENCE, drops())
    assert row["pass"] and row["metrics"]["AP"]["delta"] == pytest.approx(-0.9)


def test_row_fails_beyond_tolerance():
    row = evaluate_row({"AP": 89.4, "AR": 89.9, "freespace_mIoU": 79.6}, REFERENCE, drops())
    assert not row["pass"] and not row["metrics"]["AP"]["pass"] and row["metrics"]["AR"]["pass"]
    assert row["metrics"]["AP"]["delta"] == pytest.approx(-1.1)


def test_improvement_passes():
    assert evaluate_row({"AP": 91.0, "AR": 90.0, "freespace_mIoU": 80.0}, REFERENCE, drops())["pass"]


def test_per_metric_override_applies():
    max_drop = resolve_max_drop(SETTINGS, "T_FFTRadNet", "RADIal", list(REFERENCE), cli_max_drop=None)
    assert max_drop == {"AP": 1.0, "AR": 1.0, "freespace_mIoU": 2.0}


def test_cli_max_drop_overrides_settings():
    max_drop = resolve_max_drop(SETTINGS, "T_FFTRadNet", "RADIal", list(REFERENCE), cli_max_drop=0.5)
    assert max_drop == {"AP": 0.5, "AR": 0.5, "freespace_mIoU": 0.5}


def test_report_records_bundle_files(tmp_path):
    from radar_detector.bundle import load_bundle
    from tests.helpers import DATA, tiny_bundle
    bundle = load_bundle(tiny_bundle(tmp_path, DATA / "tiny_fp32.onnx", DATA / "tiny_fp16.onnx"))
    header = benchmark.report_bundle(bundle)
    assert header["files"] == bundle.raw["files"] and set(header["files"]) == {"model.onnx", "model_fp16.onnx"}
    assert header["training_run"] == "run" and header["epoch"] == 1


@pytest.mark.gpu
def test_environment_lists_cuda_runtime_and_cudnn():
    import re
    env = benchmark.environment()
    assert re.fullmatch(r"\d+\.\d+", env["cuda_runtime"])
    assert re.fullmatch(r"\d+(\.\d+)+", env["cudnn"])


def test_report_has_wait_stage():
    assert benchmark.STAGES.index("wait") < benchmark.STAGES.index("total")
    latency = {s: {"median": 10.0, "p95": 12.0, "p99": 15.0} for s in benchmark.STAGES}
    row = {"backend": "onnx", "precision": "fp32", "result": "PASS", "accuracy": evaluate_row(REFERENCE, REFERENCE, drops()),
           "latency_ms": latency, "fps": 100.0, "deadline_miss_rate": 0.0, "peak_gpu_mb": 900.0,
           "peak_rss_mb": 1500.0, "load_s": 2.0, "frames": 1035, "backend_options": {}}
    base = {"bundle": {"network": "T_FFTRadNet", "dataset": "RADIal", "training_run": "run", "epoch": 131},
            "reference": REFERENCE, "rate_hz": 5, "environment": {"gpu": "RTX 3090"}, "date": "2026-12-03",
            "rows": [row]}
    ahead = render_markdown({**base, "read_ahead": 2})
    header = next(line for line in ahead.splitlines() if line.startswith("| backend | precision | read"))
    assert "| wait |" in header
    assert "Total = wait for the frame" in ahead and "read ahead 2" in ahead
    assert "Total = disk read" in render_markdown({**base, "read_ahead": 0})


def test_report_md_marks_failed_rows():
    failing = evaluate_row({"AP": 80.0, "AR": 89.9, "freespace_mIoU": 79.6}, REFERENCE, drops())
    passing = evaluate_row(REFERENCE, REFERENCE, drops())
    latency = {s: {"median": 10.0, "p95": 12.0, "p99": 15.0} for s in benchmark.STAGES}
    rows = [{"backend": "onnx", "precision": p, "accuracy": acc, "latency_ms": latency, "fps": 100.0,
             "deadline_miss_rate": 0.0, "peak_gpu_mb": 900.0, "peak_rss_mb": 1500.0, "load_s": 2.0, "frames": 1035,
             "backend_options": {"cudnn_conv_algo_search": algo}}
            for p, acc, algo in (("fp32", passing, "DEFAULT"), ("fp16", failing, "HEURISTIC"))]
    report = {"bundle": {"network": "T_FFTRadNet", "dataset": "RADIal", "training_run": "run", "epoch": 131},
              "reference": REFERENCE, "rate_hz": 5, "environment": {"gpu": "RTX 3090"}, "date": "2026-12-01",
              "rows": rows}
    md = render_markdown(report)
    fp16_line = next(line for line in md.splitlines() if "| fp16" in line)
    fp32_line = next(line for line in md.splitlines() if "| fp32" in line)
    assert "FAIL" in fp16_line and "PASS" in fp32_line and "-10.50" in md
    assert "cudnn_conv_algo_search=DEFAULT" in md and "cudnn_conv_algo_search=HEURISTIC" in md
