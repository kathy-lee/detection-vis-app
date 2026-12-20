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
# removes the other. Python's sort leaves that order open, the C++ library takes the later row.
TIED = [[10.0, 0.0, 0.9], [10.5, 0.0, 0.9], [40.0, 10.0, 0.5]]
EARLIER, LATER = [TIED[0], TIED[2]], [TIED[1], TIED[2]]


def test_overlapping_tie_is_recognised():
    assert has_overlapping_tie(np.array(TIED), **NMS)
    apart = np.array([[10.0, 0.0, 0.9], [60.0, 0.0, 0.9]])        # equal scores, no overlap
    unequal = np.array([[10.0, 0.0, 0.9], [10.5, 0.0, 0.8]])      # overlap, different scores
    low = np.array([[10.0, 0.0, 0.1], [10.5, 0.0, 0.1]])          # tied under the score threshold
    assert not has_overlapping_tie(apart, **NMS) and not has_overlapping_tie(unequal, **NMS)
    assert not has_overlapping_tie(low, **NMS) and not has_overlapping_tie(np.zeros((0, 3)), **NMS)


def test_a_tie_python_decided_the_other_way_is_no_difference():
    python = {"test": [result(1, EARLIER, candidates=TIED)]}
    cpp = {"test": [result(1, LATER, candidates=TIED)]}
    assert compare(python, cpp, nms=NMS) == []
    # without the rule the comparison knows nothing of ties
    plain = compare(python, cpp)
    assert plain and all("frame 1" in d and "detection 0" in d for d in plain)


def test_cpp_must_take_the_later_row_of_a_tie():
    python = {"test": [result(1, LATER, candidates=TIED)]}
    cpp = {"test": [result(1, EARLIER, candidates=TIED)]}
    difference = only(compare(python, cpp, nms=NMS))
    assert "frame 1" in difference and "later first" in difference


def test_equal_scores_that_do_not_overlap_may_come_in_either_order():
    # both boxes are kept whichever comes first, but Python's sort leaves their order open too
    apart = [[46.8, -6.2, 0.9], [64.3, -1.2, 0.9], [20.0, 30.0, 0.5]]
    assert not has_overlapping_tie(np.array(apart), **NMS)
    python = {"test": [result(1, [apart[0], apart[1], apart[2]], candidates=apart)]}
    cpp = {"test": [result(1, [apart[1], apart[0], apart[2]], candidates=apart)]}
    assert compare(python, cpp, nms=NMS) == []
    # the C++ order itself is still held to the rule
    assert "later first" in only(compare(cpp, python, nms=NMS))
    # and a different score order is a difference
    wrong = {"test": [result(1, [apart[2], apart[1], apart[0]], candidates=apart)]}
    assert compare(python, wrong, nms=NMS)
    assert compare(python, cpp)   # without the rule, order counts


def test_frames_without_a_tie_must_equal_python_also_with_the_rule():
    python, cpp = run(), run()
    cpp["test"][0].detections[0]["score"] += 1e-3
    differences = compare(python, cpp, nms=NMS)
    assert differences and all("frame 1" in d for d in differences)


def test_inputs_are_not_changed(both):
    python, cpp = both
    before = copy.deepcopy(python)
    compare(python, cpp, nms=NMS)
    assert [r.detections for r in python["test"]] == [r.detections for r in before["test"]]
