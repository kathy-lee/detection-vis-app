import pytest

from pathlib import Path

from tools.benchmark import evaluate_row, render_markdown, resolve_max_drop
from tools.evaluation import evaluation_dir, ground_truth_path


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


def test_report_md_marks_failed_rows():
    failing = evaluate_row({"AP": 80.0, "AR": 89.9, "freespace_mIoU": 79.6}, REFERENCE, drops())
    passing = evaluate_row(REFERENCE, REFERENCE, drops())
    latency = {s: {"median": 10.0, "p95": 12.0, "p99": 15.0} for s in ("read", "preprocess", "inference",
                                                                        "postprocess", "total")}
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
