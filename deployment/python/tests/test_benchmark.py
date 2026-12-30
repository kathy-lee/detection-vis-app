import contextlib
import importlib.metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import radar_detector
from radar_detector.errors import EngineError
from radar_detector.results import DetectionResult, StageTimes
from tools.sources.frame import Frame
from tools import benchmark, metrics
from tools.benchmark import evaluate_row, render_markdown, resolve_max_drop, settings
from tools.evaluations.paths import evaluation_dir, ground_truth_path

ALL_FILES = {"model.onnx", "model_fp16.onnx", "model_int8.onnx"}
PYTHON_VERSION = importlib.metadata.version("radar-detector")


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
    assert row["library"] == "python" and row["library_version"] == PYTHON_VERSION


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
        bundle = single_frame_bundle()

        def __init__(self, *args, **kwargs):
            pass

        def reset(self):
            pass

        def detect(self, *args, **kwargs):
            raise BackendError("non-finite values in network output 'detection'")

    monkeypatch.setattr(read_ahead, "read_ahead", frames)
    monkeypatch.setattr(radar_detector, "Detector", FailingDetector)
    monkeypatch.setattr(metrics, "GpuMemoryPeak", contextlib.nullcontext)
    with pytest.raises(BackendError):
        benchmark.run_setting(str(bundle), "onnx", "fp32", 0, 5.0, None)
    assert closed == [True]


def single_frame_bundle():
    return SimpleNamespace(network="T_FFTRadNet", dataset="RADIal", raw={},
                           temporal=SimpleNamespace(window=1, frame_period_s=None))


def window_bundle():
    block = {"window": 16, "stride": 8, "covers": "all", "combine": "mean", "fill": "none",
             "frame_period_s": 1 / 30}
    return SimpleNamespace(network="T_RODNet", dataset="CRUW", raw={"temporal": block},
                           temporal=SimpleNamespace(window=16, frame_period_s=1 / 30))


class NoGpu:
    peak_mb = 0.0

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def described(frame_id, delay):
    return DetectionResult(frame_id=frame_id, timestamp=None, detections=[], maps={},
                           stage_times=StageTimes(0.0, 0.0, 0.0), candidates=np.zeros((0, 4)),
                           delay_frames=delay)


@pytest.fixture
def scripted(monkeypatch):
    """A window-model run over recordings A (frames a0, a1) and B (frame b0), with a fake
    detector that plays a script: per input frame, its inference time and the results
    (described frame, delay) it returns; flush returns each recording's last frame."""
    from tools import evaluations
    from tools.sources import read_ahead

    script = {"a0": (0.0, []), "a1": (0.02, [("a0", 1)]), "b0": (0.04, [])}
    flushes = {"A": [("a1", 0)], "B": [("b0", 0)]}
    run = SimpleNamespace(calls=[], scored=None, script=script)

    class ScriptedDetector:
        load_seconds, backend_options = 0.0, {}
        bundle = window_bundle()

        def __init__(self, *args, **kwargs):
            run.kwargs = kwargs
            self.recording = None

        def reset(self):
            run.calls.append("reset")

        def detect(self, data, frame_id, keep_candidates=False, **kwargs):
            run.calls.append("detect")
            self.recording = "A" if frame_id.startswith("a") else "B"
            inference_s, out = script[frame_id]
            self.last_call = StageTimes(0.001, inference_s, 0.004 if inference_s else 0.0)
            return [described(f, d) for f, d in out]

        def flush(self, keep_candidates=False):
            run.calls.append("flush")
            return [described(f, d) for f, d in flushes[self.recording]]

    def frames(ids):
        return [Frame(frame_id=i, timestamp=None, data=np.zeros(1), read_s=0.002) for i in ids]

    def ahead(source, depth):
        yield from source

    def score(folder, results, limit):
        run.scored = {name: [r.frame_id for r in rs] for name, rs in results.items()}
        return {"AP": 80.0, "AR": 85.0}

    evaluation = SimpleNamespace(recordings=lambda folder, limit: [("A", frames(["a0", "a1"])), ("B", frames(["b0"]))],
                                 score=score)
    monkeypatch.setattr(evaluations, "evaluation_for", lambda network, dataset: evaluation)
    monkeypatch.setattr(read_ahead, "read_ahead", ahead)
    monkeypatch.setattr(radar_detector, "Detector", ScriptedDetector)
    monkeypatch.setattr(metrics, "GpuMemoryPeak", NoGpu)
    return run


def test_recordings_are_reset_and_flushed(scripted):
    benchmark.run_setting("/bundle", "onnx", "fp32", 0, 30.0, None)
    assert scripted.calls == ["reset", "detect", "detect", "flush", "reset", "detect", "flush"]


def test_flushed_results_are_scored(scripted):
    row = benchmark.run_setting("/bundle", "onnx", "fp32", 0, 30.0, None)
    assert scripted.scored == {"A": ["a0", "a1"], "B": ["b0"]}
    assert row["scores"] == {"AP": 80.0, "AR": 85.0} and row["frames"] == 3


def test_inference_latency_counts_only_inference_frames(scripted):
    row = benchmark.run_setting("/bundle", "onnx", "fp32", 0, 30.0, None)
    # a0 filled the window without inference; a1 and b0 ran it (20 and 40 ms)
    assert row["latency_ms"]["inference"]["median"] == pytest.approx(30.0)
    assert row["latency_ms"]["postprocess"]["median"] == pytest.approx(4.0)
    assert row["latency_ms"]["preprocess"]["median"] == pytest.approx(1.0)


def test_total_and_library_count_only_inference_frames(scripted):
    row = benchmark.run_setting("/bundle", "onnx", "fp32", 0, 30.0, None)
    # the library takes 1 ms for a0, which is only stored, then 25 and 45 ms; each frame waits 2 ms
    assert row["library_ms"]["median"] == pytest.approx(35.0)
    assert row["latency_ms"]["total"]["median"] == pytest.approx(37.0)
    # throughput and the average load are over all three frames
    assert row["library_mean_ms"] == pytest.approx((1 + 25 + 45) / 3)
    assert row["fps"] == pytest.approx(1000 / ((3 + 27 + 47) / 3))


def test_deadline_misses_leave_out_the_disk(scripted):
    # a 26 ms deadline: a1 takes the library 25 ms, 27 ms with its wait for the disk
    row = benchmark.run_setting("/bundle", "onnx", "fp32", 0, 1000 / 26, None)
    assert row["deadline_miss_rate"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("rate_hz, verdict", [(10.0, "yes"), (30.0, "with buffering"), (50.0, "no")])
def test_row_says_whether_the_deadline_is_met(scripted, rate_hz, verdict):
    # the library takes 1, 25 and 45 ms: 23.7 ms on average
    assert benchmark.run_setting("/bundle", "onnx", "fp32", 0, rate_hz, None)["meets_deadline"] == verdict


def test_run_without_inference_has_no_verdict(scripted):
    scripted.script.update(a1=(0.0, []), b0=(0.0, []))   # fewer frames than one window
    row = benchmark.run_setting("/bundle", "onnx", "fp32", 0, 30.0, None)
    assert row["latency_ms"]["total"] is None and row["library_ms"] is None and row["meets_deadline"] is None
    md = render_markdown(report_with([measured_row(library_ms=None, meets_deadline=None)]))
    assert any(line.startswith("| python | onnx | fp32") and line.endswith("| — |") for line in md.splitlines())


def test_accuracy_and_speed_verdicts_are_in_their_own_tables():
    md = render_markdown(report_with([measured_row(meets_deadline="no")]))
    accuracy, latency = md.split("## Latency")
    header = next(line for line in latency.splitlines() if line.startswith("| language | backend"))
    row = next(line for line in latency.splitlines() if line.startswith("| python | onnx | fp32"))
    assert header.endswith("| meets deadline |") and "result" not in header
    assert row.endswith("| no |")
    assert "| meets accuracy |" in accuracy and "| yes |" in accuracy
    assert "PASS" not in md and "FAIL" not in md   # neither verdict alone is a final one
    # what the table answers stands above it, the columns are explained below
    assert "Whether the PC can keep up with the sensor" in latency.split("| backend")[0]


def test_latency_columns_are_explained_in_a_list_in_table_order():
    latency = render_markdown(report_with([measured_row()])).split("## Latency")[1].split("Backend options:")[0]
    header = next(line for line in latency.splitlines() if line.startswith("| language | backend"))
    columns = [cell.strip() for cell in header.strip("|").split("|")][3:]   # language, backend and precision need no text
    items = [line for line in latency.splitlines() if line.startswith("- **")]
    explained = [name for item in items for name in item.split("**")[1].split(", ")]
    assert explained == columns
    assert '- **deadline misses**: share of frames whose "library" time is over the deadline.' in latency
    assert "- **load s**: seconds to create the detector, including warm-up." in latency
    verdicts = [line.split("**")[1] for line in latency.splitlines() if line.startswith("  - **")]
    assert verdicts == ["yes", "with buffering", "no"]
    assert "on which the network runs" not in latency   # it runs on every frame of a single-frame model


def test_report_opens_with_the_accuracy_criterion():
    md = render_markdown(report_with([measured_row()], max_drop=drops(freespace_mIoU=2.0)))
    limits = next(line for line in md.split("## Accuracy")[0].splitlines() if line.startswith("Deadline at 5 Hz"))
    assert "Accuracy acceptance criterion = no metric" in limits
    assert limits.endswith("AP 1.0, AR 1.0, freespace_mIoU 2.0.")


@pytest.mark.parametrize("date, text", [("2026-12-16_10-29-11", "Benchmark run on 2026-12-16 at 10:29:11."),
                                        ("2026-12-03", "Benchmark run on 2026-12-03.")])
def test_report_says_the_date_is_the_benchmarks(date, text):
    md = render_markdown({**report_with([measured_row()]), "date": date})
    line = next(line for line in md.splitlines() if line.startswith("Training run"))
    assert line == f"Training run `run`, epoch 131. {text}"


def test_report_without_speed_verdict_still_renders():
    md = render_markdown(report_with([measured_row()]))
    assert any(line.startswith("| python | onnx | fp32") and line.endswith("| — |") for line in md.splitlines())


def test_result_time_adds_the_delay(scripted):
    row = benchmark.run_setting("/bundle", "onnx", "fp32", 0, 30.0, None)
    # only a1's result for a0 (delay 1) is timed: flushed results never waited for a frame
    assert row["delay_frames"] == {"median": 1.0, "max": 1}
    assert row["result_ms"]["median"] == pytest.approx(1000 / 30 + 2.0 + 25.0)


def test_window_store_reaches_the_detector(scripted):
    row = benchmark.run_setting("/bundle", "onnx", "fp32", 0, 30.0, None, window_store="device")
    assert scripted.kwargs["window_store"] == "device" and row["window_store"] == "device"


def test_rate_from_frame_period():
    config = {"rate_hz": 5}
    assert benchmark.sensor_rate(None, {"frame_period_s": 1 / 30}, config) == pytest.approx(30.0)
    assert benchmark.sensor_rate(10.0, {"frame_period_s": 1 / 30}, config) == 10.0
    assert benchmark.sensor_rate(None, None, config) == 5
    assert benchmark.sensor_rate(None, {"frame_period_s": None}, config) == 5


def report_with(rows, **extra):
    return {"bundle": {"network": "T_FFTRadNet", "dataset": "RADIal", "training_run": "run", "epoch": 131},
            "reference": REFERENCE, "rate_hz": 5, "environment": {"gpu": "RTX 3090"}, "date": "2026-12-03",
            "rows": rows, **extra}


def measured_row(**extra):
    latency = {s: {"median": 10.0, "p95": 12.0, "p99": 15.0} for s in benchmark.STAGES}
    return {"backend": "onnx", "precision": "fp32", "result": "PASS",
            "accuracy": evaluate_row(REFERENCE, REFERENCE, drops()), "latency_ms": latency, "fps": 100.0,
            "deadline_miss_rate": 0.0, "peak_gpu_mb": 900.0, "peak_rss_mb": 1500.0, "load_s": 2.0,
            "frames": 1035, "backend_options": {}, **extra}


def test_single_frame_report_is_unchanged():
    md = render_markdown(report_with([measured_row()], temporal=None))
    headings = [line for line in md.splitlines() if line.startswith("#")]
    assert headings == ["# Benchmark: T_FFTRadNet / RADIal", "## Accuracy",
                        "## Latency (ms, median / p95 / p99) and resource usage"]
    assert "Deadline at 5 Hz = 200 ms per frame." in md
    assert "emporal" not in md and "delay" not in md.lower()


def test_report_names_the_bundle_before_the_training_run():
    md = render_markdown(report_with([measured_row()], bundle_name="T_FFTRadNet_RADIal_run_in_graph"))
    assert "Bundle `T_FFTRadNet_RADIal_run_in_graph`. Training run `run`, epoch 131. Benchmark run on" in md


def test_report_from_before_the_bundle_name_was_recorded_still_renders():
    md = render_markdown(report_with([measured_row()]))
    assert "\nTraining run `run`, epoch 131." in md and "Bundle `" not in md


def test_window_report_shows_setting_and_delay():
    summary = {"median": 40.0, "p95": 50.0, "p99": 55.0, "mean": 41.0, "max": 60.0}
    row = measured_row(delay_frames={"median": 11.5, "max": 15}, result_ms=summary, library_ms=summary)
    block = {"window": 16, "stride": 8, "covers": "all", "combine": "mean", "fill": "none", "frame_period_s": 1 / 30}
    md = render_markdown(report_with([row], temporal=block, window_store="host", rate_hz=30.0))
    assert "Deadline at 30 Hz = 33.3 ms per frame." in md
    temporal = next(line for line in md.splitlines() if line.startswith("Temporal:"))
    assert "window 16" in temporal and "stride 8" in temporal and "covers all" in temporal
    assert "combine mean" in temporal and "window store host" in temporal
    latency, age = md.split("## Age of the results")
    assert "| python | onnx | fp32 | 11.5 / 15 | 40.0 / 50.0 / 55.0 |" in age and "library" not in age
    assert "| total | library | FPS |" in latency and "| 40.0 / 50.0 / 55.0 | 100.0 |" in latency
    assert '"total" and "library" count only the frames on which the network runs' in latency


@pytest.mark.parametrize("frame_period_s, rate_hz, period", [(1 / 30, 30.0, "33.3"), (0.1, 30.0, "100.0"),
                                                             (None, 20.0, "50.0")])
def test_result_age_equation_is_below_its_table(frame_period_s, rate_hz, period):
    block = {"window": 16, "stride": 8, "covers": "all", "combine": "mean", "fill": "none",
             "frame_period_s": frame_period_s}
    md = render_markdown(report_with([measured_row()], temporal=block, rate_hz=rate_hz))
    equation = f'result age = delay frames × {period} ms + "total" of the frame that completed the window'
    assert md.count(equation) == 1
    assert md.index(equation) > md.index("| language | backend | precision | delay frames")
    assert '"Result age" =' not in md


@pytest.mark.parametrize("verdicts, warned", [(["yes", "no"], True), (["yes", "with buffering"], False),
                                              ([None], False)])
def test_result_age_warns_when_a_setting_is_too_slow(verdicts, warned):
    block = {"window": 16, "stride": 1, "covers": [15], "combine": None, "fill": "none", "frame_period_s": 1 / 30}
    rows = [measured_row(meets_deadline=verdict) for verdict in verdicts]
    age = render_markdown(report_with(rows, temporal=block, rate_hz=30.0)).split("## Age of the results")[1]
    assert ('If "meets deadline" is "no", the PC is too slow for a live sensor: the results come later and later, '
            "and their real age is higher than shown here." in age) == warned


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
    header = next(line for line in ahead.splitlines() if line.startswith("| language | backend | precision | read"))
    assert "| wait |" in header
    assert '- **total**: "wait" + the library\'s three stages.' in ahead
    assert "While one frame is processed, up to 2 following frames are already read from disk." in ahead
    assert 'Shorter than "read" if the frame was already read in advance.' in ahead
    direct = render_markdown({**base, "read_ahead": 0})
    assert "already read" not in direct
    assert "- **wait**: waiting for the frame. Here this is the disk read, because no frame is read in advance." in direct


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
    assert "(-10.50, too low)" in fp16_line and fp16_line.endswith("| no |") and fp32_line.endswith("| yes |")
    assert "cudnn_conv_algo_search=DEFAULT" in md and "cudnn_conv_algo_search=HEURISTIC" in md


def test_python_rows_name_their_library(scripted):
    row = benchmark.run_setting("/bundle", "onnx", "fp32", 0, 30.0, None)
    assert row["library"] == "python" and row["library_version"] == PYTHON_VERSION


def cpp_window_run(folder):
    """The run of the scripted fixture as cpp_benchmark would have written it: a0 is only
    stored, a1 and b0 run the network (20 and 40 ms), a1 returns the result for a0, and each
    recording's last frame comes from flush."""
    from tests.cpp_run_folder import entry, frame_times, write_run
    a = [entry("a0", emitted_at=1, delay_frames=1, candidates=np.zeros((0, 4))),
         entry("a1", emitted_at=None, candidates=np.zeros((0, 4)))]
    b = [entry("b0", emitted_at=None, candidates=np.zeros((0, 4)))]
    times = [frame_times(), frame_times(inference=20.0, postprocess=4.0), frame_times(inference=40.0, postprocess=4.0)]
    return write_run(folder, {"A": a, "B": b}, times, frames_per_recording={"A": 2, "B": 1})


@pytest.fixture
def cpp_scored(monkeypatch):
    """A fake evaluation that notes what it was given to score."""
    from tools import evaluations
    seen = SimpleNamespace(scored=None, limit=None)

    def score(folder, results, limit):
        seen.scored = {name: [r.frame_id for r in rs] for name, rs in results.items()}
        seen.limit = limit
        return {"AP": 80.0, "AR": 85.0}

    monkeypatch.setattr(evaluations, "evaluation_for", lambda network, dataset: SimpleNamespace(score=score))
    monkeypatch.setattr(metrics, "GpuMemoryPeak", NoGpu)
    return seen


def cpp_bundle(tmp_path):
    return SimpleNamespace(folder=tmp_path / "bundle", **vars(window_bundle()))


def test_cpp_row_is_built_from_a_run_folder(tmp_path, cpp_scored):
    row = benchmark.cpp_row(cpp_window_run(tmp_path / "run"), cpp_bundle(tmp_path), 30.0, None, peak_gpu_mb=321.0)
    assert row["library"] == "cpp" and row["library_version"] == "0.1.0"
    assert row["backend"] == "tensorrt" and row["precision"] == "fp32" and row["frames"] == 3
    assert cpp_scored.scored == {"A": ["a0", "a1"], "B": ["b0"]}
    assert row["scores"] == {"AP": 80.0, "AR": 85.0}
    assert row["load_s"] == 2.5 and row["peak_rss_mb"] == 700.0 and row["peak_gpu_mb"] == 321.0
    assert row["backend_options"]["tf32"] is False


def test_cpp_row_has_the_statistics_of_a_python_row(tmp_path, cpp_scored, scripted):
    cpp = benchmark.cpp_row(cpp_window_run(tmp_path / "run"), cpp_bundle(tmp_path), 30.0, None, peak_gpu_mb=0.0)
    python = benchmark.run_setting("/bundle", "onnx", "fp32", 0, 30.0, None)
    assert cpp["latency_ms"]["inference"]["median"] == pytest.approx(30.0)
    assert cpp["library_ms"]["median"] == pytest.approx(35.0)
    assert cpp["delay_frames"] == {"median": 1.0, "max": 1}
    assert cpp["result_ms"]["median"] == pytest.approx(1000 / 30 + 2.0 + 25.0)
    for key in ("frames", "meets_deadline", "delay_frames"):
        assert cpp[key] == python[key]
    for key in ("fps", "deadline_miss_rate", "library_mean_ms"):
        assert cpp[key] == pytest.approx(python[key])
    for stage in benchmark.STAGES:
        assert cpp["latency_ms"][stage] == pytest.approx(python["latency_ms"][stage])
    assert cpp["library_ms"] == pytest.approx(python["library_ms"])
    assert cpp["result_ms"] == pytest.approx(python["result_ms"])


def fake_program(build, body):
    """A stand-in for cpp_benchmark in a build folder; `body` runs with the output folder in $out."""
    program = build / "tools" / "cpp_benchmark"
    program.parent.mkdir(parents=True)
    program.write_text('#!/bin/sh\necho "$@" > "$(dirname "$0")/arguments"\n'
                       'while [ $# -gt 0 ]; do [ "$1" = "--out" ] && out="$2"; shift; done\n' + body + "\n")
    program.chmod(0o755)
    return build


def test_cpp_setting_runs_the_program_and_reads_its_files(tmp_path, cpp_scored):
    prepared = cpp_window_run(tmp_path / "prepared")
    build = fake_program(tmp_path / "build", f'cp -r "{prepared}/." "$out"')
    bundle = cpp_bundle(tmp_path)
    row = benchmark.run_cpp_setting(bundle, build, tmp_path / "frames.json", "fp16", 3, 30.0, 5, read_ahead=0)
    assert row["library"] == "cpp" and row["frames"] == 3 and row["scores"] == {"AP": 80.0, "AR": 85.0}
    assert cpp_scored.limit == 5
    arguments = (build / "tools" / "arguments").read_text()
    assert arguments.startswith(str(bundle.folder))
    assert f"--frames {tmp_path / 'frames.json'}" in arguments
    assert "--precision fp16" in arguments and "--warmup-frames 3" in arguments
    assert "--read-ahead 0" in arguments and "--limit 5" in arguments


def test_cpp_setting_without_a_limit_passes_none(tmp_path, cpp_scored):
    prepared = cpp_window_run(tmp_path / "prepared")
    build = fake_program(tmp_path / "build", f'cp -r "{prepared}/." "$out"')
    benchmark.run_cpp_setting(cpp_bundle(tmp_path), build, tmp_path / "frames.json", "fp32", 10, 30.0, None)
    assert "--limit" not in (build / "tools" / "arguments").read_text()


def test_cpp_setting_without_an_engine_is_a_failed_row(tmp_path, cpp_scored):
    build = fake_program(tmp_path / "build", 'echo "cpp_benchmark: no valid int8 engine" >&2; exit 3')
    row = benchmark.run_cpp_setting(cpp_bundle(tmp_path), build, tmp_path / "frames.json", "int8", 10, 30.0, None)
    assert row["result"] == "FAIL" and row["library"] == "cpp"
    assert row["backend"] == "tensorrt" and row["precision"] == "int8"
    assert "no valid int8 engine" in row["error"]
    assert "cpp_build_engine" in row["error"] and "--precisions int8" in row["error"]


def test_cpp_setting_that_fails_is_a_failed_row(tmp_path, cpp_scored):
    build = fake_program(tmp_path / "build", 'echo "cpp_benchmark: the bundle is not supported" >&2; exit 1')
    row = benchmark.run_cpp_setting(cpp_bundle(tmp_path), build, tmp_path / "frames.json", "fp32", 10, 30.0, None)
    assert row["result"] == "FAIL" and "the bundle is not supported" in row["error"]
    assert "cpp_build_engine" not in row["error"]


def test_missing_cpp_program_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="cpp_benchmark"):
        benchmark.cpp_program(tmp_path)
    build = fake_program(tmp_path / "build", "")
    assert benchmark.cpp_program(build) == build / "tools" / "cpp_benchmark"


def test_reports_without_the_library_field_show_python():
    md = render_markdown(report_with([measured_row()]))
    rows = [line for line in md.splitlines() if "| onnx | fp32 |" in line]
    assert len(rows) == 2 and all(line.startswith("| python | onnx | fp32 |") for line in rows)
    assert "- python onnx fp32:" in md


def test_all_three_tables_show_the_language():
    block = {"window": 16, "stride": 8, "covers": "all", "combine": "mean", "fill": "none", "frame_period_s": 1 / 30}
    summary = {"median": 40.0, "p95": 50.0, "p99": 55.0, "mean": 41.0, "max": 60.0}
    shared = dict(backend="tensorrt", delay_frames={"median": 11.5, "max": 15}, result_ms=summary, library_ms=summary)
    rows = [measured_row(library="python", library_version="0.2.1", **shared),
            measured_row(library="cpp", library_version="0.1.0", **shared)]
    md = render_markdown(report_with(rows, temporal=block, rate_hz=30.0))
    accuracy, rest = md.split("## Latency")
    latency, age = rest.split("## Age of the results")
    for table in (accuracy, latency, age.split("Backend options:")[0]):
        lines = [line for line in table.splitlines() if line.startswith("|")]
        assert lines[0].startswith("| language | backend | precision |")
        assert lines[1].count("---") == lines[0].count("|") - 1
        assert [line.split("|")[1].strip() for line in lines[2:]] == ["python", "cpp"]
    assert "- python tensorrt fp32:" in md and "- cpp tensorrt fp32:" in md
    # which library versions were measured stands above the tables
    assert "Libraries: python 0.2.1, cpp 0.1.0." in accuracy


def test_failed_cpp_row_is_listed_with_its_language():
    failed = {"library": "cpp", "library_version": None, "backend": "tensorrt", "precision": "int8",
              "result": "FAIL", "error": "no valid int8 engine"}
    md = render_markdown(report_with([measured_row(), failed]))
    assert any(line.startswith("| cpp | tensorrt | int8 |") and "not measured: no valid int8 engine" in line
               for line in md.splitlines())
    assert "Libraries" not in md   # nothing to say while only reports without versions are rendered
