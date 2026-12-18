"""The CRUW scorer against the app's evaluate_rodnet_seq, accumulate and summarize, on random
labels and detections written in the app's file formats (repo .venv)."""
import numpy as np
import pytest

from tools.scoring.cruw_scoring import CLASSES, cruw_scores

RANGE_GRID = np.linspace(0.5, 27.0, 128)
AZIMUTH_GRID = np.linspace(-1.25, 1.25, 128)
OLS_THRESHOLDS = np.around(np.linspace(0.5, 0.9, 9), decimals=2)
RECALL_THRESHOLDS = np.around(np.linspace(0.0, 1.0, 101), decimals=2)


def random_sequence(rng, frames, with_detections=True):
    """(annotations, candidates): labels anywhere, some outside 1-25 m or +-60 degrees;
    detections near most labels plus false ones; scores partly tied, partly above 1."""
    objects, candidates = [], {}
    for f in range(frames):
        rows = []
        for _ in range(rng.integers(0, 5)):
            r, a, c = rng.integers(0, 128), rng.integers(0, 128), int(rng.integers(0, 3))
            objects.append([f, float(RANGE_GRID[r] + rng.uniform(-0.1, 0.1)),
                            float(AZIMUTH_GRID[a] + rng.uniform(-0.01, 0.01)), c])
            if rng.random() < 0.8:
                rows.append([c, np.clip(r + rng.integers(-2, 3), 0, 127), np.clip(a + rng.integers(-2, 3), 0, 127),
                             rng.uniform(0.3, 1.3)])
        for _ in range(rng.integers(0, 3)):
            rows.append([int(rng.integers(0, 3)), rng.integers(0, 128), rng.integers(0, 128), rng.uniform(0.3, 1.0)])
        for row in rows:
            if rng.random() < 0.3:
                row[3] = round(row[3], 1)
        if rows and with_detections:
            candidates[f] = np.array(rows, np.float64)
    return {"frames": frames, "objects": objects}, candidates


def app_scores(tmp_path, ground_truth, candidates):
    from detection_vis_backend.train.evaluate import accumulate, evaluate_rodnet_seq, summarize
    from detection_vis_backend.train.evaluate import write_dets_results_single_frame
    all_imgs, all_frames = [], 0
    for sequence, truth in ground_truth.items():
        gt_path, res_path = tmp_path / f"{sequence}_gt.txt", tmp_path / f"{sequence}_rod_res.txt"
        gt_path.write_text("".join(f"{f} {r:.4f} {a:.4f} {CLASSES[c]}\n" for f, r, a, c in truth["objects"]))
        res_path.write_text("")
        for f, rows in sorted(candidates[sequence].items()):
            write_dets_results_single_frame(rows, f, str(res_path), CLASSES)
        imgs = evaluate_rodnet_seq(str(res_path), str(gt_path), truth["frames"], 3, CLASSES, RANGE_GRID,
                                   AZIMUTH_GRID, OLS_THRESHOLDS, RECALL_THRESHOLDS)
        if imgs:
            all_imgs.extend(imgs)
            all_frames += truth["frames"]
    stats = summarize(accumulate(all_imgs, all_frames, OLS_THRESHOLDS, RECALL_THRESHOLDS, 3, CLASSES),
                      OLS_THRESHOLDS, RECALL_THRESHOLDS, 3, gl=False)
    return {"AP": stats[0] * 100, "AR": stats[1] * 100}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scores_equal_the_app(tmp_path, seed):
    rng = np.random.default_rng(seed)
    ground_truth, candidates = {}, {}
    for name, frames, with_detections in (("S1", 60, True), ("S2", 45, True), ("S3", 30, False)):
        ground_truth[name], candidates[name] = random_sequence(rng, frames, with_detections)
    # the scorer sees the labels as the app reads them back: 4 decimals
    ground_truth = {s: {"frames": t["frames"], "objects": [[f, float(f"{r:.4f}"), float(f"{a:.4f}"), c]
                                                         for f, r, a, c in t["objects"]]}
                    for s, t in ground_truth.items()}
    expected = app_scores(tmp_path, ground_truth, candidates)
    assert 0 < expected["AP"] < 100
    scores = cruw_scores(candidates, ground_truth, RANGE_GRID, AZIMUTH_GRID)
    assert scores["AP"] == pytest.approx(expected["AP"], abs=1e-9)
    assert scores["AR"] == pytest.approx(expected["AR"], abs=1e-9)


def test_grids_equal_the_app():
    from detection_vis_backend.datasets.utils import confmap2ra
    from tools.scoring.cruw_scoring import grids
    radar = {"sample_freq": 4e6, "sweep_slope": 21.0017e12, "crop_num": 3, "ramap_rsize": 128,
             "ramap_asize": 128, "ra_min": -90, "ra_max": 90}
    rng, agl = grids(radar)
    np.testing.assert_allclose(rng, confmap2ra(radar, name="range"), rtol=0, atol=1e-12)
    np.testing.assert_allclose(agl, confmap2ra(radar, name="angle"), rtol=0, atol=1e-12)
