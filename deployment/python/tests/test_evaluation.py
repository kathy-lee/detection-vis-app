from pathlib import Path

from tools.evaluation import calibration_ids_path
from tools.export import select_calibration


def test_select_calibration_even_and_deterministic():
    chosen = select_calibration(list(range(1000)))
    assert len(chosen) == 256
    assert chosen == sorted(set(chosen))
    assert chosen[0] == 0 and chosen[-1] == 999
    assert max(b - a for a, b in zip(chosen, chosen[1:])) <= 5
    assert select_calibration(list(range(1000))) == chosen


def test_select_calibration_short_split():
    assert select_calibration(list(range(100))) == list(range(100))


def test_select_calibration_follows_split_order_not_position():
    assert select_calibration([30, 10, 20], n=2) == [10, 30]


def test_calibration_ids_beside_the_bundle():
    path = calibration_ids_path(Path("/m/bundles/run"))
    assert path == Path("/m/bundles/run_evaluation/calibration_sample_ids.csv")
