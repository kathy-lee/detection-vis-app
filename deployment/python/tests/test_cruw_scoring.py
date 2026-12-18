"""CRUW accuracy as the app scores it: average precision (AP) and recall (AR) over object
location similarity (OLS) thresholds 0.5-0.9."""
import json
from pathlib import Path

import numpy as np
import pytest

from tools.scoring.cruw_scoring import CLASSES, cruw_scores, grids
from tools.sources.cruw_source import TEST_SEQUENCES, load_annotations

RANGE_GRID = np.linspace(0.5, 26.0, 128)
AZIMUTH_GRID = np.linspace(-1.3, 1.3, 128)
# cells inside the scored region (1-25 m, +-60 degrees)
CELLS = [(10, 40), (30, 60), (50, 80), (70, 50), (90, 70)]


def labelled(frames=10):
    """One sequence: in each frame one object per cell, classes in turn."""
    objects = [[f, float(RANGE_GRID[r]), float(AZIMUTH_GRID[a]), i % 3]
               for f in range(frames) for i, (r, a) in enumerate(CELLS)]
    return {"frames": frames, "objects": objects}


def detections_on(annotations, frames=None):
    """Detections on the labels' own cells, score 0.9, for the given frames (default all)."""
    out = {}
    for f, rng, agl, c in annotations["objects"]:
        if frames is None or f in frames:
            r, a = int(np.argmin(abs(RANGE_GRID - rng))), int(np.argmin(abs(AZIMUTH_GRID - agl)))
            out.setdefault(f, []).append([c, r, a, 0.9])
    return {f: np.array(rows, np.float64) for f, rows in out.items()}


def test_perfect_detections_score_100():
    gt = labelled()
    scores = cruw_scores({"A": detections_on(gt)}, {"A": gt}, RANGE_GRID, AZIMUTH_GRID)
    assert scores["AP"] == pytest.approx(100)
    assert scores["AR"] == pytest.approx(100)


def test_missing_frames_count_as_misses():
    gt = labelled(10)
    scores = cruw_scores({"A": detections_on(gt, frames=range(5))}, {"A": gt}, RANGE_GRID, AZIMUTH_GRID)
    assert scores["AR"] == pytest.approx(50)
    # precision 1 at the 51 recall thresholds 0.00-0.50 that are reached, 0 at the other 50
    assert scores["AP"] == pytest.approx(100 * 51 / 101)


def test_sequence_without_a_detection_left_out():
    gt = labelled()
    alone = cruw_scores({"A": detections_on(gt)}, {"A": gt}, RANGE_GRID, AZIMUTH_GRID)
    both = cruw_scores({"A": detections_on(gt), "B": {}}, {"A": gt, "B": labelled()}, RANGE_GRID, AZIMUTH_GRID)
    assert both == alone


def test_detection_outside_the_region_still_counts_the_sequence():
    # a sequence whose only detection lies beyond 25 m is kept: its labels become misses
    gt = labelled()
    far = {0: np.array([[0, 127, 64, 0.9]])}
    scores = cruw_scores({"A": detections_on(gt), "B": far}, {"A": gt, "B": labelled()}, RANGE_GRID, AZIMUTH_GRID)
    assert scores["AR"] == pytest.approx(50)


def test_grids_follow_the_radar_configuration():
    radar = {"sample_freq": 4e6, "sweep_slope": 21.0017e12, "crop_num": 3, "ramap_rsize": 128,
             "ramap_asize": 128, "ra_min": -90, "ra_max": 90}
    rng, agl = grids(radar)
    assert len(rng) == len(agl) == 128
    assert rng[0] == pytest.approx(3 * 4e6 / 134 * 299792458.0 / 21.0017e12 / 2)
    assert agl[0] == pytest.approx(-np.pi / 2) and agl[-1] == pytest.approx(np.pi / 2)


def read_results(path):
    """A run's <sequence>_rod_res.txt: per frame, rows [class, range index, azimuth index, score]."""
    out = {}
    for line in Path(path).read_text().splitlines():
        frame, name, r, a, score = line.split()
        out.setdefault(int(frame), []).append([CLASSES.index(name), int(r), int(a), float(score)])
    return {f: np.array(rows, np.float64) for f, rows in out.items()}


@pytest.mark.dataset
def test_scores_of_the_training_runs_detections():
    from tools.env import repo_env
    env = repo_env()
    run_dir = Path(env["MODEL_ROOTDIR"]) / "T_RODNet_CRUW_Oct-21-2026_10:04:46"
    root = Path(env["DATASET_ROOTDIR"]) / "CRUW"
    if not run_dir.is_dir():
        pytest.skip("training run not on this machine")
    radar = json.loads((root / "sensor_config_rod2021.json").read_text())["radar_cfg"]
    rng, agl = grids(radar)
    candidates = {s: read_results(run_dir / f"{s}_rod_res.txt") for s in TEST_SEQUENCES}
    ground_truth = {s: load_annotations(root, s) for s in TEST_SEQUENCES}
    scores = cruw_scores(candidates, ground_truth, rng, agl)
    print(f"\ntraining run's detections: AP {scores['AP']:.3f}, AR {scores['AR']:.3f}")
    assert scores["AP"] == pytest.approx(81.179, abs=0.01)
    assert scores["AR"] == pytest.approx(85.994, abs=0.01)
