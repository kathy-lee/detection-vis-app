from radar_detector.temporal.contract import contract_from
from radar_detector.temporal.scheduler import Scheduler


def calls(block, n):
    scheduler = Scheduler(contract_from(block))
    return [i for i in (scheduler.push() for _ in range(n)) if i is not None]


def test_fill_none_waits_for_a_full_window():
    assert calls({"window": 16, "stride": 8, "covers": "all", "combine": "mean", "fill": "none"}, 40) == [15, 23, 31, 39]


def test_repeat_first_runs_from_the_first_frame():
    assert calls({"window": 4, "stride": 2, "covers": [3], "fill": "repeat_first"}, 7) == [0, 2, 4, 6]


def test_single_frame_runs_every_frame():
    assert calls({"window": 1, "stride": 1, "covers": [0], "fill": "none"}, 3) == [0, 1, 2]


def test_reset_starts_counting_again():
    scheduler = Scheduler(contract_from({"window": 2, "stride": 1, "covers": [1], "fill": "none"}))
    assert [scheduler.push(), scheduler.push()] == [None, 1]
    scheduler.reset()
    assert [scheduler.push(), scheduler.push()] == [None, 1]
