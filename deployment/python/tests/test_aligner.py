import numpy as np
import pytest

from radar_detector.temporal.aligner import Aligner
from radar_detector.temporal.contract import contract_from
from radar_detector.temporal.scheduler import Scheduler

EVAL = contract_from({"window": 16, "stride": 8, "covers": "all", "combine": "mean", "fill": "none"})
STREAM = contract_from({"window": 16, "stride": 1, "covers": [15], "fill": "none"})
MIDDLE = contract_from({"window": 16, "stride": 1, "covers": [11], "fill": "none"})
REPEAT = contract_from({"window": 4, "stride": 1, "covers": [3], "fill": "repeat_first"})


def call_values(contract, end, as_list=False):
    """Each call's value for every covered position: the call's end index, so a combined value
    shows which calls contributed."""
    return {p: [float(end)] if as_list else {"m": np.array([float(end)])} for p in contract.covers}


def drive(contract, n, aligner=None, as_list=False):
    """Pushes n frames; returns {call end: indices emitted by that call} and the aligner."""
    scheduler, aligner = Scheduler(contract), aligner or Aligner(contract)
    emitted, results = {}, []
    for _ in range(n):
        end = scheduler.push()
        if end is not None:
            out = aligner.add_call(end, call_values(contract, end, as_list))
            emitted[end] = [r.index for r in out]
            results += out
    return emitted, results, aligner


def run(contract, n, as_list=False):
    _, results, aligner = drive(contract, n, as_list=as_list)
    return results


def emitted_per_call(contract, n, at_gap=False):
    emitted, _, aligner = drive(contract, n)
    emitted["flush"] = [r.index for r in aligner.flush(at_gap=at_gap)]
    return emitted


def test_eval_setting_alignment():
    results = run(EVAL, 32)
    assert [r.index for r in results] == list(range(24))
    assert [r.n_predictions for r in results] == [1] * 8 + [2] * 16
    assert results[8].value["m"] == pytest.approx((15 + 23) / 2)
    assert not any(r.partial for r in results)


def test_eval_emission_times_and_flush():
    assert emitted_per_call(EVAL, 32) == {15: list(range(0, 8)), 23: list(range(8, 16)),
                                          31: list(range(16, 24)), "flush": list(range(24, 32))}


def test_stream_setting():
    assert emitted_per_call(STREAM, 18) == {15: [15], 16: [16], 17: [17], "flush": []}


def test_middle_position():
    # covers [11]: each frame comes out 4 frames after it arrived
    assert emitted_per_call(MIDDLE, 18) == {15: [11], 16: [12], 17: [13], "flush": []}


def test_shorter_than_window():
    assert emitted_per_call(EVAL, 15) == {"flush": []}


def test_sources_name_the_contributing_windows():
    results = run(EVAL, 32)
    assert (results[8].first_source, results[8].last_source) == (0, 23)
    assert (results[0].first_source, results[0].last_source) == (0, 15)


def test_repeat_first_marks_padded_frames_partial():
    results = run(REPEAT, 6)
    assert [r.index for r in results] == list(range(6))
    assert [r.partial for r in results] == [True, True, True, False, False, False]
    assert [r.first_source for r in results[:4]] == [0, 0, 0, 0]


def test_end_of_recording_is_not_partial():
    _, _, aligner = drive(EVAL, 32)
    flushed = aligner.flush(at_gap=False)
    assert [r.index for r in flushed] == list(range(24, 32))
    assert not any(r.partial for r in flushed)


def test_gap_marks_pending_partial():
    _, _, aligner = drive(EVAL, 32)
    flushed = aligner.flush(at_gap=True)
    assert [r.index for r in flushed] == list(range(24, 32))
    assert all(r.partial for r in flushed)


def test_first_frames_after_gap_are_partial():
    aligner = Aligner(EVAL)
    aligner.reset(after_gap=True)
    _, results, _ = drive(EVAL, 32, aligner)
    assert [r.partial for r in results[:16]] == [True] * 8 + [False] * 8


def test_reset_drops_pending():
    _, _, aligner = drive(EVAL, 32)
    aligner.reset()
    assert aligner.flush(at_gap=False) == []


def test_flush_clears():
    _, _, aligner = drive(EVAL, 32)
    aligner.flush(at_gap=False)
    assert aligner.flush(at_gap=False) == []


def test_max_latest_and_list_concatenation():
    for combine, expected in (("max", 23.0), ("latest", 23.0)):
        contract = contract_from({"window": 16, "stride": 8, "covers": "all", "combine": combine, "fill": "none"})
        assert run(contract, 32)[8].value["m"] == pytest.approx(expected)
    nms = contract_from({"window": 16, "stride": 8, "covers": "all", "combine": "nms", "fill": "none"})
    assert run(nms, 32, as_list=True)[8].value == [15.0, 23.0]


def test_backend_buffers_may_be_overwritten():
    # the backend reuses its output arrays: values must be copied, not referenced
    aligner = Aligner(EVAL)
    shared = {"m": np.array([1.0])}
    aligner.add_call(15, {p: shared for p in EVAL.covers})
    shared["m"][0] = 100.0
    out = aligner.add_call(23, {p: {"m": np.array([3.0])} for p in EVAL.covers})
    assert out[0].value["m"] == pytest.approx(2.0)
