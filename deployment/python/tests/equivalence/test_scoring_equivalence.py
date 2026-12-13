"""The benchmark's NumPy scorer against GetFullMetrics and the freespace mIoU of the app's
FFTRadNet evaluation (repo .venv)."""
import numpy as np

from tools.scoring.radial_scoring import radial_scores


def random_frames(seed, n=30):
    rng = np.random.default_rng(seed)
    candidates, labels, pred_free, true_free = [], [], [], []
    for k in range(n):
        n_gt = int(rng.integers(0, 4)) if k % 7 else 0
        gt = np.column_stack([rng.uniform(3, 105, n_gt), rng.uniform(-40, 40, n_gt)])
        rows = []
        for r, a in gt:  # near-hits on some objects
            rows += [[r + rng.normal(0, 0.5), a + rng.normal(0, 1), rng.uniform(0.05, 1)] for _ in range(rng.integers(0, 3))]
        n_fp = int(rng.integers(0, 4)) if k % 5 else 0
        rows += [[rng.uniform(3, 105), rng.uniform(-40, 40), rng.uniform(0.05, 1)] for _ in range(n_fp)]
        candidates.append(np.asarray(rows, np.float64).reshape(-1, 3))
        labels.append(gt.astype(np.float32))
        true_free.append(rng.random((256, 224)) > 0.5)
        pred_free.append(rng.random((256, 224)) > 0.4)
    return candidates, labels, pred_free, true_free


def reference(candidates, labels, pred_free, true_free):
    from detection_vis_backend.train.evaluate import GetFullMetrics
    ap, ar, _ = GetFullMetrics(candidates, labels, range_min=5, range_max=100, IOU_threshold=0.5)
    ious = []
    for pred, label in zip(pred_free, true_free):
        pred, label = pred[:124].reshape(-1), label[:124].reshape(-1)
        inter = np.abs(pred * label).sum()
        ious.append(inter / (np.sum(label) + np.sum(pred) - inter))
    return {"AP": ap * 100, "AR": ar * 100, "freespace_mIoU": float(np.mean(ious)) * 100}


def test_scores_equal_the_app():
    for seed in range(3):
        frames = random_frames(seed)
        ours, theirs = radial_scores(*frames), reference(*frames)
        for key in theirs:
            assert abs(ours[key] - theirs[key]) < 1e-9, (seed, key, ours[key], theirs[key])
        assert 0 < theirs["AP"] < 100 and 0 < theirs["AR"] < 100
