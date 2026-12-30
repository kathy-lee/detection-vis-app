"""Comparing the C++ library's results with the Python library's, frame by frame."""
import copy
import math

import numpy as np
import pytest

from radar_detector.results import DetectionResult, StageTimes
from tools.cpp.compare import compare, has_overlapping_tie

NMS = {"score_threshold": 0.2, "nms_iou": 0.05}


def detection(range_m, azimuth_deg, score, class_id=0):
    rad = math.radians(azimuth_deg)
    return {"score": score, "class_id": class_id, "range_m": range_m, "azimuth_deg": azimuth_deg,
            "x_m": range_m * math.sin(rad), "y_m": range_m * math.cos(rad)}


def result(frame_id, kept=(), candidates=None, **fields):
    """kept: the detections as rows [range_m, azimuth_deg, score]."""
    rows = np.asarray(kept if candidates is None else candidates, np.float64).reshape(-1, 3)
    return DetectionResult(frame_id=frame_id, timestamp=None, detections=[detection(*row) for row in kept],
                           maps={"freespace": np.zeros((4, 6), bool)}, stage_times=StageTimes(0.0, 0.0, 0.0),
                           candidates=rows, source_frame_ids=[frame_id], **fields)


def run():
    return {"test": [result(1, [[20.0, 5.0, 0.9], [40.0, -3.0, 0.6]]), result(2), result(3, [[30.0, 0.0, 0.7]])]}


@pytest.fixture
def both():
    return run(), run()


def test_equal_results_give_no_difference(both):
    assert compare(*both) == []


def test_values_within_the_tolerance_are_equal(both):
    python, cpp = both
    cpp["test"][0].detections[0]["score"] += 5e-5
    cpp["test"][0].candidates[1, 0] -= 5e-5
    assert compare(python, cpp) == []


def only(differences):
    assert len(differences) == 1, differences
    return differences[0]


def test_a_missing_recording_is_reported(both):
    python, cpp = both
    cpp["other"] = cpp.pop("test")
    differences = compare(python, cpp)
    assert any("test" in d and "missing" in d for d in differences)
    assert any("other" in d and "only" in d for d in differences)


def test_different_frames_are_reported(both):
    python, cpp = both
    cpp["test"].pop()
    assert "3 results" in only(compare(python, cpp)) and "2" in only(compare(python, cpp))
    python, cpp = run(), run()
    cpp["test"][1].frame_id = 7
    difference = only(compare(python, cpp))
    assert "test" in difference and "result 1" in difference and "frame 2" in difference and "7" in difference


@pytest.mark.parametrize("field, value", [("delay_frames", 3), ("n_predictions", 2), ("partial", True),
                                          ("source_frame_ids", [0, 1])])
def test_a_different_window_field_is_reported(both, field, value):
    python, cpp = both
    setattr(cpp["test"][0], field, value)
    difference = only(compare(python, cpp))
    assert "frame 1" in difference and field in difference


def test_a_different_detection_count_is_reported(both):
    python, cpp = both
    cpp["test"][0].detections.pop()
    difference = only(compare(python, cpp))
    assert "frame 1" in difference and "2 detections" in difference and "C++ 1" in difference


def test_a_different_class_is_reported(both):
    python, cpp = both
    cpp["test"][2].detections[0]["class_id"] = 1
    assert "frame 3" in only(compare(python, cpp)) and "class_id" in only(compare(python, cpp))


@pytest.mark.parametrize("key", ["score", "range_m", "azimuth_deg", "x_m", "y_m"])
def test_a_value_beyond_the_tolerance_is_reported(both, key):
    python, cpp = both
    cpp["test"][0].detections[1][key] += 1e-3
    difference = only(compare(python, cpp))
    assert "frame 1" in difference and "detection 1" in difference and key in difference
    assert compare(python, cpp, tolerance=1e-2) == []


def test_different_candidates_are_reported(both):
    python, cpp = both
    cpp["test"][0].candidates[0, 2] += 1e-3
    assert "frame 1" in only(compare(python, cpp)) and "candidates" in only(compare(python, cpp))
    python, cpp = run(), run()
    cpp["test"][2].candidates = np.zeros((2, 3))
    difference = only(compare(python, cpp))
    assert "frame 3" in difference and "1 candidates" in difference and "C++ 2" in difference
    python, cpp = run(), run()
    cpp["test"][2].candidates = None
    assert "candidates" in only(compare(python, cpp))


def test_a_different_map_is_reported(both):
    python, cpp = both
    cpp["test"][1].maps["freespace"][2, 3] = True
    difference = only(compare(python, cpp))
    assert "frame 2" in difference and "freespace" in difference and "1 of 24 cells" in difference
    python, cpp = run(), run()
    cpp["test"][1].maps = {}
    assert "maps" in only(compare(python, cpp))


def test_float_maps_are_compared_within_the_tolerance(both):
    python, cpp = both
    for results in (python, cpp):
        results["test"][0].maps = {"confidence": np.full((2, 2), 0.5, np.float32)}
    cpp["test"][0].maps["confidence"][0, 0] += 5e-5
    assert compare(python, cpp) == []
    cpp["test"][0].maps["confidence"][0, 0] += 1e-2
    assert "confidence" in only(compare(python, cpp))


# Two candidates 0.5 m apart with the same score overlap; whichever comes first in the sort
# removes the other. Both libraries take the later row first.
TIED = [[10.0, 0.0, 0.9], [10.5, 0.0, 0.9], [40.0, 10.0, 0.5]]
EARLIER, LATER = [TIED[0], TIED[2]], [TIED[1], TIED[2]]


def test_overlapping_tie_is_recognised():
    assert has_overlapping_tie(np.array(TIED), **NMS)
    apart = np.array([[10.0, 0.0, 0.9], [60.0, 0.0, 0.9]])        # equal scores, no overlap
    unequal = np.array([[10.0, 0.0, 0.9], [10.5, 0.0, 0.8]])      # overlap, different scores
    low = np.array([[10.0, 0.0, 0.1], [10.5, 0.0, 0.1]])          # tied under the score threshold
    assert not has_overlapping_tie(apart, **NMS) and not has_overlapping_tie(unequal, **NMS)
    assert not has_overlapping_tie(low, **NMS) and not has_overlapping_tie(np.zeros((0, 3)), **NMS)


def test_a_tie_decided_the_other_way_is_a_difference():
    python = {"test": [result(1, LATER, candidates=TIED)]}
    cpp = {"test": [result(1, EARLIER, candidates=TIED)]}
    differences = compare(python, cpp)
    assert differences and all("frame 1" in d and "detection 0" in d for d in differences)


def test_equal_scores_in_another_order_are_a_difference():
    # both boxes are kept whichever comes first, but their order must be the same
    apart = [[46.8, -6.2, 0.9], [64.3, -1.2, 0.9], [20.0, 30.0, 0.5]]
    assert not has_overlapping_tie(np.array(apart), **NMS)
    python = {"test": [result(1, [apart[1], apart[0], apart[2]], candidates=apart)]}
    cpp = {"test": [result(1, [apart[0], apart[1], apart[2]], candidates=apart)]}
    differences = compare(python, cpp)
    assert differences and all("frame 1" in d and ("detection 0" in d or "detection 1" in d) for d in differences)


def test_inputs_are_not_changed(both):
    python, cpp = both
    before = copy.deepcopy(python)
    compare(python, cpp)
    assert [r.detections for r in python["test"]] == [r.detections for r in before["test"]]


def listed_frames():
    """A frame list of two recordings, three and two frames."""
    def entry(k):
        return {"path": f"/data/{k}.npy", "frame_id": k, "seq": k}
    return {"limit": None, "recordings": [{"name": "one", "frames": [entry(k) for k in (0, 1, 2)]},
                                          {"name": "two", "frames": [entry(k) for k in (10, 11)]}]}


def ids_of(listed):
    return {r["name"]: [f["frame_id"] for f in r["frames"]] for r in listed["recordings"]}


@pytest.mark.parametrize("place, left", [(0, {"one": [1, 2], "two": [10, 11]}),
                                         (2, {"one": [0, 1], "two": [10, 11]}),
                                         (3, {"one": [0, 1, 2], "two": [11]}),
                                         (4, {"one": [0, 1, 2], "two": [10]})])
def test_a_frame_is_left_out_of_the_list_by_its_place_in_the_feeding_order(place, left):
    from tools.cpp.compare import without_frame
    listed = listed_frames()
    assert ids_of(without_frame(listed, place)) == left
    assert ids_of(listed) == {"one": [0, 1, 2], "two": [10, 11]}   # the list given is not changed


def test_the_other_frames_keep_their_seq_so_that_the_gap_shows():
    from tools.cpp.compare import without_frame
    shortened = without_frame(listed_frames(), 1)
    assert [f["seq"] for f in shortened["recordings"][0]["frames"]] == [0, 2]


def test_a_place_beyond_the_frames_is_refused():
    from tools.cpp.compare import without_frame
    with pytest.raises(SystemExit, match="5 frames"):
        without_frame(listed_frames(), 5)
    with pytest.raises(SystemExit, match="5 frames"):
        without_frame(listed_frames(), -1)


def test_python_is_fed_the_same_frames_as_the_shortened_list():
    """The Python side skips the frame while playing; both ways must leave out the same one."""
    import itertools

    from tools.cpp.compare import all_but, without_frame
    listed = listed_frames()
    for place in range(5):
        places = itertools.count()
        fed = {r["name"]: [f["frame_id"] for f in all_but(r["frames"], places, place)] for r in listed["recordings"]}
        assert fed == ids_of(without_frame(listed, place))


def one_result_run(folder, **run):
    from tests.cpp_run_folder import entry, frame_times, write_run
    return write_run(folder, {"day": [entry(3, emitted_at=0)]}, [frame_times()], **run)


def test_existing_cpp_results_are_read_from_their_folder(tmp_path):
    from tools.cpp.compare import existing_cpp_results
    results = existing_cpp_results(one_result_run(tmp_path / "run"), "fp32", None)
    assert [r.frame_id for r in results["day"]] == [3]


@pytest.mark.parametrize("made_with, asked, said", [(100, None, "--limit 100"), (100, 50, "--limit 100"),
                                                    (None, 50, "without --limit")])
def test_existing_cpp_results_over_other_frames_are_refused(tmp_path, made_with, asked, said):
    """Python must play the same frames, or every frame only one side played shows as a difference."""
    from tools.cpp.compare import existing_cpp_results
    options = {"backend": "tensorrt", "limit": made_with}
    with pytest.raises(SystemExit, match=said):
        existing_cpp_results(one_result_run(tmp_path / "run", options=options), "fp32", asked)


def test_existing_cpp_results_of_another_precision_are_refused(tmp_path):
    """Comparing an fp16 run with Python's fp32 results would report differences that are none."""
    from tools.cpp.compare import existing_cpp_results
    with pytest.raises(SystemExit, match="fp16.*--precision fp32"):
        existing_cpp_results(one_result_run(tmp_path / "run", precision="fp16"), "fp32", None)


def test_a_folder_without_cpp_results_is_refused_and_not_created(tmp_path):
    from tools.cpp.compare import existing_cpp_results
    with pytest.raises(SystemExit, match="run.json"):
        existing_cpp_results(tmp_path / "nothing", "fp32", None)
    assert not (tmp_path / "nothing").exists()


def test_the_command_line_names_the_folder_of_existing_cpp_results():
    from pathlib import Path

    from tools.cpp.compare import parse_arguments
    args = parse_arguments(["bundle", "--existing-cpp-results", "trial/run"])
    assert args.existing_cpp_results == Path("trial/run") and args.cpp_build is None
    assert parse_arguments(["bundle", "--cpp-build", "build"]).existing_cpp_results is None


@pytest.mark.parametrize("arguments, said", [
    ([], "one of the arguments --cpp-build --existing-cpp-results is required"),
    (["--cpp-build", "build", "--existing-cpp-results", "run"], "not allowed with"),
    # the existing results were made without leaving a frame out, so Python must not leave one out
    (["--existing-cpp-results", "run", "--drop-frame", "3"], "--drop-frame needs --cpp-build"),
])
def test_the_command_line_takes_one_source_of_cpp_results(arguments, said, capsys):
    from tools.cpp.compare import parse_arguments
    with pytest.raises(SystemExit):
        parse_arguments(["bundle", *arguments])
    assert said in capsys.readouterr().err


def test_without_a_place_every_frame_is_fed():
    import itertools

    from tools.cpp.compare import all_but
    assert list(all_but([1, 2, 3], itertools.count(), None)) == [1, 2, 3]
