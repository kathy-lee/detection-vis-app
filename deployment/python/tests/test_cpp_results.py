"""Reading the files cpp_benchmark writes back into the Python library's result type, so that
the same scoring runs over both libraries' results."""
import numpy as np
import pytest

from radar_detector.results import DetectionResult, StageTimes
from tests.cpp_run_folder import entry, frame_times, write_run
from tools.cpp import results


def freespace(value):
    return {"freespace": np.full((4, 6), value, bool)}


@pytest.fixture
def folder(tmp_path):
    """A single-frame run over recording "test": three frames, of which the second has no
    detection."""
    first = entry(10, detections=[[0.9, 0, 20.0, 5.0, 1.74, 19.9], [0.6, 0, 40.0, -3.0, -2.1, 39.9]],
                  candidates=[[20.0, 5.0, 0.9], [40.0, -3.0, 0.6], [41.0, -3.0, 0.15]], maps=freespace(True),
                  emitted_at=0, timestamp_s=1.5)
    second = entry(11, candidates=np.zeros((0, 3)), maps=freespace(False), emitted_at=1)
    third = entry(12, detections=[[0.7, 0, 30.0, 0.0, 0.0, 30.0]], candidates=[[30.0, 0.0, 0.7]],
                  maps=freespace(True), emitted_at=2)
    times = [frame_times(inference=10.0, postprocess=0.5), frame_times(inference=11.0, postprocess=0.25),
             frame_times(inference=12.0, postprocess=0.5)]
    return write_run(tmp_path / "run", {"test": [first, second, third]}, times)


def test_run_record_is_returned(folder):
    run, _ = results.load_run(folder)
    assert run["library"] == "cpp" and run["library_version"] == "0.1.0" and run["precision"] == "fp32"
    assert run["load_s"] == 2.5 and run["frames"]["inference_ms"] == [10.0, 11.0, 12.0]


def test_results_come_back_as_detection_results(folder):
    _, loaded = results.load_run(folder)
    assert list(loaded) == ["test"]
    first, second, third = loaded["test"]
    assert all(isinstance(r, DetectionResult) for r in loaded["test"])
    assert [r.frame_id for r in loaded["test"]] == [10, 11, 12]
    assert first.timestamp == 1.5 and second.timestamp is None
    assert first.detections == [
        {"score": 0.9, "class_id": 0, "range_m": 20.0, "azimuth_deg": 5.0, "x_m": 1.74, "y_m": 19.9},
        {"score": 0.6, "class_id": 0, "range_m": 40.0, "azimuth_deg": -3.0, "x_m": -2.1, "y_m": 39.9}]
    assert isinstance(first.detections[0]["class_id"], int)
    assert second.detections == [] and len(third.detections) == 1 and third.detections[0]["score"] == 0.7
    assert first.source_frame_ids == [10] and first.delay_frames == 0 and first.n_predictions == 1
    assert first.partial is False


def test_each_result_gets_its_own_candidates_and_maps(folder):
    _, loaded = results.load_run(folder)
    first, second, third = loaded["test"]
    np.testing.assert_array_equal(first.candidates, [[20.0, 5.0, 0.9], [40.0, -3.0, 0.6], [41.0, -3.0, 0.15]])
    assert second.candidates.shape == (0, 3)
    np.testing.assert_array_equal(third.candidates, [[30.0, 0.0, 0.7]])
    assert first.maps["freespace"].dtype == bool and first.maps["freespace"].shape == (4, 6)
    assert first.maps["freespace"].all() and not second.maps["freespace"].any()


def test_stage_times_are_those_of_the_emitting_frame(folder):
    _, loaded = results.load_run(folder)
    assert loaded["test"][1].stage_times == StageTimes(0.001, 0.011, 0.00025)


@pytest.fixture
def window_folder(tmp_path):
    """A window run: recording A gets its result for a0 on frame a1 and flushes a1; recording
    B flushes its only frame."""
    a = [entry("a0", emitted_at=1, delay_frames=1, n_predictions=2, source_frame_ids=["a0", "a1"],
               candidates=np.zeros((1, 4))),
         entry("a1", emitted_at=None, partial=True, source_frame_ids=["a0", "a1"], candidates=np.zeros((0, 4)))]
    b = [entry("b0", emitted_at=None, candidates=np.zeros((2, 4)))]
    times = [frame_times(), frame_times(inference=20.0, postprocess=4.0), frame_times()]
    return write_run(tmp_path / "run", {"A": a, "B": b}, times, frames_per_recording={"A": 2, "B": 1})


def test_window_fields_and_recordings(window_folder):
    run, loaded = results.load_run(window_folder)
    assert list(loaded) == ["A", "B"]
    a0, a1 = loaded["A"]
    assert (a0.delay_frames, a0.n_predictions, a0.partial, a0.source_frame_ids) == (1, 2, False, ["a0", "a1"])
    assert a1.partial is True
    assert a0.stage_times == StageTimes(0.001, 0.020, 0.004)
    # a flushed result was completed by no frame
    assert a1.stage_times == StageTimes(0.0, 0.0, 0.0)
    assert loaded["B"][0].candidates.shape == (2, 4)
    # which input frame returned each result, for the result's age
    assert run["emitted_at"] == {"A": [1, None], "B": [None]}


def test_results_without_candidates(tmp_path):
    folder = write_run(tmp_path / "run", {"test": [entry(1, emitted_at=0)]}, [frame_times()])
    _, loaded = results.load_run(folder)
    assert loaded["test"][0].candidates is None and loaded["test"][0].maps == {}


def test_folder_without_a_run_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="run.json"):
        results.load_run(tmp_path)
