"""CRUW accuracy as the app scores it (train/evaluate.py: read_gt_txt, read_rodnet_res,
evaluate_img, accumulate, summarize with gl=False), without PyTorch or the app; tested equal
to the app's code.

Average precision (AP) over object location similarity (OLS) thresholds 0.5:0.05:0.9 and
recall thresholds 0:0.01:1, and average recall (AR), each averaged per class and weighted by
the class's label count. As in the app:
- detection scores are rounded to 4 decimals (the app writes them so to a text file) and
  capped at 1;
- detections and labels outside 1-25 m or +-60 degrees are dropped;
- a frame without a result counts as no detections;
- a sequence without a single detection is left out, its labels too."""
import math

import numpy as np

from tools.sources.cruw_source import CLASSES

OLS_THRESHOLDS = np.around(np.linspace(0.5, 0.9, int(np.round((0.9 - 0.5) / 0.05) + 1), endpoint=True), decimals=2)
RECALL_THRESHOLDS = np.around(np.linspace(0.0, 1.0, int(np.round((1.0 - 0.0) / 0.01) + 1), endpoint=True),
                              decimals=2)
OBJECT_SIZES = (0.5, 1.0, 3.0)   # metres, per class, as the app's get_ols_btw_objects
RANGE_MIN_M, RANGE_MAX_M = 1, 25
AZIMUTH_LIMIT_RAD = math.radians(60)
SPEED_OF_LIGHT = 299792458.0


def grids(radar: dict) -> tuple:
    """(range_grid_m, azimuth_grid_rad), 128 each, from sensor_config_rod2021.json's radar_cfg,
    by the app's confmap2ra."""
    crop = radar["crop_num"]
    fft_range = radar["ramap_rsize"] + 2 * crop
    freq_res = radar["sample_freq"] / fft_range
    rng = np.arange(fft_range) * freq_res * SPEED_OF_LIGHT / radar["sweep_slope"] / 2
    w = np.linspace(math.sin(math.radians(radar["ra_min"])), math.sin(math.radians(radar["ra_max"])),
                    radar["ramap_asize"])
    return rng[crop:fft_range - crop], np.arcsin(w)


def _inside(rng, agl) -> bool:
    return not (rng > RANGE_MAX_M or rng < RANGE_MIN_M or agl > AZIMUTH_LIMIT_RAD or agl < -AZIMUTH_LIMIT_RAD)


def _ols(gt, dt, kappa) -> float:
    """The app's get_ols_btw_objects(gt, dt): obj1 is the label, whose range scales the distance."""
    x1, y1 = gt[0] * np.sin(gt[1]), gt[0] * np.cos(gt[1])
    x2, y2 = dt[0] * np.sin(dt[1]), dt[0] * np.cos(dt[1])
    dx, dy = x1 - x2, y1 - y2
    e = (dx ** 2 + dy ** 2) / 2 / ((x1 ** 2 + y1 ** 2) * kappa)
    return math.exp(-e)


def _labels(annotations) -> dict:
    """(frame, class) -> [(range, azimuth)], inside the scored region."""
    gts = {}
    for frame, rng, agl, c in annotations["objects"]:
        if _inside(rng, agl):
            gts.setdefault((frame, c), []).append((rng, agl))
    return gts


def _detections(per_frame, range_grid, azimuth_grid) -> dict | None:
    """(frame, class) -> [(range, azimuth, score)] in result order, inside the scored region;
    None when the sequence has no detection at all."""
    if not any(len(rows) for rows in per_frame.values()):
        return None
    dts = {}
    for frame in sorted(per_frame):
        for c, r, a, score in np.asarray(per_frame[frame]).tolist():
            score = min(float(f"{score:.4f}"), 1)
            rng, agl = range_grid[int(r)], azimuth_grid[int(a)]
            if _inside(rng, agl):
                dts.setdefault((frame, int(c)), []).append((rng, agl, score))
    return dts


def _evaluate_img(gts, dts, kappa):
    """Matches of one frame and class at each OLS threshold: (dt matched (T, D), gt matched
    (T, G), dt scores), detections in descending score order."""
    if not gts and not dts:
        return None
    dts = [dts[i] for i in np.argsort([-d[2] for d in dts], kind="mergesort")]
    T, G, D = len(OLS_THRESHOLDS), len(gts), len(dts)
    gtm, dtm = np.zeros((T, G)), np.zeros((T, D))
    if G and D:
        olss = np.array([[_ols(g, d, kappa) for g in gts] for d in dts])
        for tind, t in enumerate(OLS_THRESHOLDS):
            for dind in range(D):
                best, m = min(t, 1 - 1e-10), -1
                for gind in range(G):
                    if gtm[tind, gind] > 0 or olss[dind, gind] < best:
                        continue
                    best, m = olss[dind, gind], gind
                if m != -1:
                    dtm[tind, dind] = gtm[tind, m] = 1
    return dtm, gtm, [d[2] for d in dts]


def _accumulate(images: list) -> tuple:
    """images: per class, the non-empty frame results in frame order. Returns (precision
    (T, R, K), recall (T, K), label counts (K,)); -1 marks a class without any result."""
    T, R, K = len(OLS_THRESHOLDS), len(RECALL_THRESHOLDS), len(CLASSES)
    precision, recall, n_objects = -np.ones((T, R, K)), -np.ones((T, K)), np.zeros(K)
    for c in range(K):
        E = images[c]
        if not E:
            continue
        scores = np.concatenate([e[2] for e in E])
        inds = np.argsort(-scores, kind="mergesort")
        dtm = np.concatenate([e[0] for e in E], axis=1)[:, inds]
        gtm = np.concatenate([e[1] for e in E], axis=1)
        nd, ng = dtm.shape[1], gtm.shape[1]
        n_objects[c] = ng
        tp_sum = np.cumsum(np.array(dtm, dtype=bool), axis=1).astype(float)
        fp_sum = np.cumsum(np.logical_not(dtm), axis=1).astype(float)
        for t, (tp, fp) in enumerate(zip(tp_sum, fp_sum)):
            rc = tp / (ng + np.spacing(1))
            pr = (tp / (fp + tp + np.spacing(1))).tolist()
            recall[t, c] = rc[-1] if nd else 0
            for i in range(nd - 1, 0, -1):
                if pr[i] > pr[i - 1]:
                    pr[i - 1] = pr[i]
            q = np.zeros(R)
            for ri, pi in enumerate(np.searchsorted(rc, RECALL_THRESHOLDS, side="left")):
                if pi >= nd:
                    break
                q[ri] = pr[pi]
            precision[t, :, c] = q
    return precision, recall, n_objects


def _weighted_mean(values, n_objects) -> float:
    """Per class mean of the values > -1, weighted by the class's share of the labels."""
    total, mean = np.sum(n_objects), 0
    for c in range(len(CLASSES)):
        v = values[..., c]
        if len(v[v > -1]):
            mean += n_objects[c] / total * np.mean(v[v > -1])
    return mean


def cruw_scores(candidates: dict, ground_truth: dict, range_grid, azimuth_grid) -> dict:
    """candidates: {sequence: {frame: rows [class, range index, azimuth index, score]}};
    ground_truth: {sequence: {"frames": n, "objects": [[frame, range_m, azimuth_rad, class], ...]}}.
    Returns AP and AR in percent."""
    images = [[] for _ in CLASSES]
    for sequence, annotations in ground_truth.items():
        dts = _detections(candidates.get(sequence, {}), range_grid, azimuth_grid)
        if dts is None:
            continue
        gts = _labels(annotations)
        for frame in range(annotations["frames"]):
            for c in range(len(CLASSES)):
                image = _evaluate_img(gts.get((frame, c), []), dts.get((frame, c), []), OBJECT_SIZES[c] / 100)
                if image is not None:
                    images[c].append(image)
    if not any(images):
        return {"AP": 0.0, "AR": 0.0}
    precision, recall, n_objects = _accumulate(images)
    return {"AP": float(_weighted_mean(precision, n_objects)) * 100,
            "AR": float(_weighted_mean(recall, n_objects)) * 100}
