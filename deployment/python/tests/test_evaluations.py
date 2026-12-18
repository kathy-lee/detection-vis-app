"""Per-dataset evaluation: which recordings a benchmark feeds, and how their results are scored."""
import json

import numpy as np
import pytest

from radar_detector.results import DetectionResult, StageTimes
from tools.evaluations import cruw_evaluation, evaluation_for, radial_evaluation
from tools.evaluations.paths import calibration_ids_path, cruw_ground_truth_path
from tools.sources import cruw_source


def test_calibration_ids_beside_the_bundle(tmp_path):
    path = calibration_ids_path(tmp_path / "bundles" / "run")
    assert path == tmp_path / "bundles" / "run_evaluation" / "calibration_sample_ids.csv"


def test_evaluation_for_known():
    assert evaluation_for("T_FFTRadNet", "RADIal") is radial_evaluation
    assert evaluation_for("T_RODNet", "CRUW") is cruw_evaluation


def test_evaluation_for_unknown_refused():
    with pytest.raises(SystemExit, match="RADIal"):
        evaluation_for("T_RODNet", "RADDet")


def chirp_zero_tree(root, lengths):
    """Empty chirp 0 files only: enough for the source to count frames."""
    for sequence, n in lengths.items():
        folder = root / "TRAIN_RAD_H" / sequence / "RADAR_RA_H"
        folder.mkdir(parents=True)
        for k in range(n):
            (folder / f"{k:06d}_0000.npy").write_bytes(b"")


@pytest.fixture
def cruw_bundle(tmp_path, monkeypatch):
    """A bundle folder with grids, ground truth for two sequences (897 and 900 frames, one car
    on cell (40, 64) in every frame), and a fake CRUW tree."""
    root = tmp_path / "CRUW"
    chirp_zero_tree(root, {"A": 897, "B": 900})
    monkeypatch.setattr(cruw_source, "default_root", lambda: root)
    rng, agl = np.linspace(0.5, 26.0, 128), np.linspace(-1.3, 1.3, 128)
    bundle = tmp_path / "run_eval"
    bundle.mkdir()
    (bundle / "bundle.json").write_text(json.dumps(
        {"postprocessing": {"range_grid_m": rng.tolist(), "azimuth_grid_rad": agl.tolist()}}))
    truth = {s: {"frames": n, "objects": [[f, float(rng[40]), float(agl[64]), 2] for f in range(n)]}
             for s, n in {"A": 897, "B": 900}.items()}
    path = cruw_ground_truth_path(bundle)
    path.parent.mkdir()
    path.write_text(json.dumps(truth))
    return bundle


def test_limit_spans_recordings(cruw_bundle):
    recordings = cruw_evaluation.recordings(cruw_bundle, 900)
    assert [(name, len(frames)) for name, frames in recordings] == [("A", 897), ("B", 3)]
    assert [(name, len(frames)) for name, frames in cruw_evaluation.recordings(cruw_bundle, None)] == \
        [("A", 897), ("B", 900)]


def result(frame_id):
    return DetectionResult(frame_id=frame_id, timestamp=None, detections=[], maps={},
                           stage_times=StageTimes(0.0, 0.0, 0.0), candidates=np.array([[2, 40, 64, 0.9]]),
                           source_frame_ids=[frame_id])


def test_cruw_calibration_shape(tmp_path, monkeypatch):
    from types import SimpleNamespace
    root = tmp_path / "CRUW"
    folder = root / "TRAIN_RAD_H" / "S" / "RADAR_RA_H"
    folder.mkdir(parents=True)
    for k in range(20):
        np.save(folder / f"{k:06d}_0000.npy", np.full((128, 128, 2), k, np.float32))
    monkeypatch.setattr(cruw_source, "default_root", lambda: root)
    bundle_dir = tmp_path / "run_eval"
    calibration_ids_path(bundle_dir).parent.mkdir(parents=True)
    calibration_ids_path(bundle_dir).write_text("sequence,start_frame\nS,0\nS,4\n")
    bundle = SimpleNamespace(folder=bundle_dir, network="T_RODNet", dataset="CRUW", preprocessing={})
    windows = cruw_evaluation.calibration_inputs(bundle)
    assert windows.shape == (2, 2, 16, 128, 128) and windows.dtype == np.float32
    # window 2 holds frames 4..19 in order, at every cell and both channels
    assert [float(windows[1, c, j].min()) for c in (0, 1) for j in (0, 15)] == [4.0, 19.0, 4.0, 19.0]
    assert float(windows[1, :, 15].max()) == 19.0 and float(windows[0, :, 0].max()) == 0.0


def test_score_counts_only_the_frames_played(cruw_bundle):
    # with limit 900, B's labels after its third frame are not misses
    results = {"A": [result(f) for f in range(897)], "B": [result(f) for f in range(3)]}
    scores = cruw_evaluation.score(cruw_bundle, results, 900)
    assert scores["AR"] == pytest.approx(100)
