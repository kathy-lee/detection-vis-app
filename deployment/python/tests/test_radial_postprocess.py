import math

import numpy as np
import pytest

from radar_detector.networks.t_fftradnet import radial
from radar_detector.networks.t_fftradnet.common import box_nms

REG_MEAN = [0.4048094369863972, 0.3997392847799934]
REG_STD = [0.6968599580482511, 0.6942950877813826]
CONSTANTS = {
    "candidate_threshold": 0.05, "score_threshold": 0.2, "nms_iou": 0.05, "freespace_threshold": 0.5,
    "grid": {"range_resolution_m": 0.201171875, "azimuth_resolution_deg": 0.2, "stride": 4,
             "reg_mean": REG_MEAN, "reg_std": REG_STD},
}


def outputs_with(peaks=()):
    det = np.zeros((1, 3, 128, 224), np.float32)
    for r, a, score in peaks:
        det[0, 0, r, a] = score
    seg = np.zeros((1, 1, 256, 224), np.float32)
    return {"detection": det, "segmentation": seg}


def test_empty_map_gives_no_detections():
    detections, maps, candidates = radial.postprocess(outputs_with(), CONSTANTS)
    assert detections == [] and candidates.shape == (0, 3)
    assert maps["freespace"].shape == (256, 224) and maps["freespace"].dtype == bool


def test_single_peak_position():
    detections, _, _ = radial.postprocess(outputs_with([(10, 112, 0.9)]), CONSTANTS)
    (d,) = detections
    range_m = 10 * 4 * 0.201171875 + REG_MEAN[0]
    azimuth = 0 * 4 * 0.2 + REG_MEAN[1]
    assert d["class_id"] == 0 and d["score"] == pytest.approx(0.9)
    assert d["range_m"] == pytest.approx(range_m) and d["azimuth_deg"] == pytest.approx(azimuth)
    assert d["x_m"] == pytest.approx(range_m * math.sin(math.radians(azimuth)))
    assert d["y_m"] == pytest.approx(range_m * math.cos(math.radians(azimuth)))


def test_nms_keeps_highest_of_overlapping():
    # neighbouring range cells are 0.8 m apart: their 4 x 1.8 m boxes overlap
    detections, _, candidates = radial.postprocess(outputs_with([(10, 112, 0.8), (11, 112, 0.9)]), CONSTANTS)
    assert len(candidates) == 2
    assert [d["score"] for d in detections] == [pytest.approx(0.9)]


def test_score_threshold_is_strict():
    # float64 rows: float32 0.2 is slightly above 0.2 and would rightly pass
    points = np.array([[10.0, 0.0, 0.2], [30.0, 0.0, 0.3]])
    assert box_nms(points, 0.2, 0.05)[:, 2].tolist() == [0.3]


def test_equal_scores_come_later_row_first():
    """300 boxes 5 m apart in range, so none overlaps another, with only five different scores.
    All are kept; among equal scores the row that came later in the input stands first."""
    rng = np.random.default_rng(0)
    count = 300
    ranges = 5.0 * np.arange(1, count + 1)
    scores = rng.choice([0.3, 0.4, 0.5, 0.6, 0.7], size=count)
    points = np.stack((ranges, np.zeros(count), scores), axis=1)

    kept = box_nms(points, 0.2, 0.05)

    expected = sorted(range(count), key=lambda row: (-scores[row], -row))
    assert kept[:, 0].tolist() == ranges[expected].tolist()
    assert kept[:, 2].tolist() == scores[expected].tolist()


def test_freespace_is_sigmoid_at_half():
    out = outputs_with()
    out["segmentation"][0, 0, 0, 0] = -0.1
    _, maps, _ = radial.postprocess(out, CONSTANTS)
    assert not maps["freespace"][0, 0] and maps["freespace"][0, 1]
