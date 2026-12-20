"""Small invented cases for the C++ tests, kept in the repository: inputs made up here and the
results the Python functions give for them, so those tests need no dataset and no bundle.

    uv run python -m tools.cpp.npy_cases        writes deployment/cpp/tests/data/cases

cases.json: {"cases": {name: {"about", "inputs": {key: file}, "constants", "expected": {key: file}}}}

The maps are much smaller than the real ones (16 x 16 and 16 x 20 cells), so the processing
must take its sizes from the arrays and the constants. Writing twice gives the same bytes."""
import json
from pathlib import Path

import numpy as np

from radar_detector.networks.t_fftradnet import radial
from radar_detector.networks.t_fftradnet.common import _iou, boxes_of
from radar_detector.networks.t_rodnet import cruw
from tools.cpp.reference import DETECTION_FIELDS, detections_array

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "cpp" / "tests" / "data" / "cases"

RADIAL_CONSTANTS = {
    "candidate_threshold": 0.1, "score_threshold": 0.2, "nms_iou": 0.05, "freespace_threshold": 0.5,
    "grid": {"range_resolution_m": 0.5, "azimuth_resolution_deg": 1.0, "stride": 4,
             "reg_mean": [0.4, 0.4], "reg_std": [0.7, 0.7]}}
CRUW_PEAK_THRESHOLD = 0.3


def box_nms_stable(points: np.ndarray, score_threshold: float, iou_threshold: float) -> np.ndarray:
    """box_nms with the order of equal scores defined: the later row first, which is box_nms's
    own sort made stable. box_nms itself leaves that order to an unstable sort; where no scores
    are equal the two agree."""
    points = points[points[:, 2] > score_threshold]
    points = points[np.argsort(points[:, 2], kind="stable")[::-1]]
    boxes = boxes_of(points)
    i = 0
    while i < len(points) - 1:
        keep = np.ones(len(points), bool)
        keep[i + 1:] = _iou(boxes[i], boxes[i + 1:]) < iou_threshold
        points, boxes = points[keep], boxes[keep]
        i += 1
    return points


def _radial_postprocess():
    """Six cells over the candidate threshold: three become detections, two overlap a stronger
    one, one stays under the score threshold."""
    rng = np.random.default_rng(11)
    detection = np.zeros((1, 3, 16, 16), np.float32)
    detection[0, 0] = rng.random((16, 16), dtype=np.float32) * 0.05
    detection[0, 1:] = rng.standard_normal((2, 16, 16)).astype(np.float32) * 0.1
    for (r, a), score in {(2, 3): 0.9, (2, 4): 0.8, (10, 12): 0.7, (10, 13): 0.35, (14, 2): 0.6, (6, 8): 0.15}.items():
        detection[0, 0, r, a] = score
    segmentation = rng.standard_normal((1, 1, 16, 16)).astype(np.float32)
    inputs = {"detection": detection, "segmentation": segmentation}
    detections, maps, candidates = radial.postprocess(inputs, RADIAL_CONSTANTS)
    return {"about": "T-FFTRadNet post-processing of one frame's outputs",
            "inputs": inputs, "constants": RADIAL_CONSTANTS,
            "expected": {"detections": detections_array(detections), "candidates": candidates,
                         "freespace": maps["freespace"]}}


def _radial_nms_equal_scores():
    points = np.array([[10.0, 0.0, 0.9], [10.5, 1.0, 0.9], [30.0, 10.0, 0.5], [30.2, 10.5, 0.4],
                       [50.0, -20.0, 0.3], [20.0, 5.0, 0.1]])
    constants = {"score_threshold": 0.2, "nms_iou": 0.05}
    return {"about": "two overlapping candidates share the top score: the later row is kept",
            "inputs": {"points": points}, "constants": constants,
            "expected": {"kept": box_nms_stable(points, constants["score_threshold"], constants["nms_iou"])}}


def _cruw_postprocess():
    """Seven peaks in three classes; one is suppressed by a stronger one of its class, the six
    left are cut to the four highest, two of which share a score across classes."""
    rng = np.random.default_rng(12)
    confmaps = rng.random((3, 16, 20), dtype=np.float32) * 0.05
    peaks = {0: {(3, 4): 0.9, (10, 14): 0.8}, 1: {(5, 10): 0.8, (12, 3): 0.65},
             2: {(8, 6): 0.7, (10, 6): 0.6, (4, 15): 0.5}}
    for c, cells in peaks.items():
        for (r, a), score in cells.items():
            confmaps[c, r, a] = score
    constants = {"peak_threshold": CRUW_PEAK_THRESHOLD, "ols_threshold": 0.3, "max_detections": 4,
                 "object_sizes": [0.5, 1.0, 8.0],
                 "range_grid_m": np.linspace(1.0, 25.0, 16).tolist(),
                 "azimuth_grid_rad": np.linspace(-0.8, 0.8, 20).tolist()}
    inputs = {"confmaps": confmaps}
    detections, _, candidates = cruw.postprocess(inputs, constants)
    return {"about": "T-RODNet post-processing of one frame's confidence maps",
            "inputs": inputs, "constants": constants,
            "expected": {"detections": detections_array(detections), "candidates": candidates}}


def _cruw_peaks():
    """Three peaks, and four cells that are none: two equal neighbours, one in the border
    columns, one exactly at the threshold. The map is float32 and so is the comparison: the
    float32 nearest to 0.3 is a little over 0.3, yet it does not count as over the threshold."""
    rng = np.random.default_rng(13)
    confmap = rng.random((16, 20), dtype=np.float32) * 0.05
    for (r, a), value in {(2, 3): 0.9, (7, 10): 0.6, (13, 16): 0.4,           # peaks
                          (10, 4): 0.7, (10, 5): 0.7,                         # equal neighbours
                          (5, 1): 0.95,                                       # border column
                          (12, 8): CRUW_PEAK_THRESHOLD}.items():              # at the threshold
        confmap[r, a] = value
    rows, cols = cruw.find_peaks(confmap, CRUW_PEAK_THRESHOLD)
    return {"about": "T-RODNet peak finding on one confidence map",
            "inputs": {"confmap": confmap}, "constants": {"peak_threshold": CRUW_PEAK_THRESHOLD},
            "expected": {"peaks": np.stack((rows, cols), axis=1).astype(np.int64)}}


CASES = {"radial_postprocess": _radial_postprocess, "radial_nms_equal_scores": _radial_nms_equal_scores,
         "cruw_postprocess": _cruw_postprocess, "cruw_peaks": _cruw_peaks}


def write(folder=DEFAULT_DIR) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    listed = {}
    for name, make in CASES.items():
        case = make()
        entry = {"about": case["about"], "constants": case["constants"]}
        for part in ("inputs", "expected"):
            entry[part] = {}
            for key, value in case[part].items():
                entry[part][key] = f"{name}.{part}.{key}.npy"
                np.save(folder / entry[part][key], np.ascontiguousarray(value))
        listed[name] = entry
    text = json.dumps({"detection_fields": list(DETECTION_FIELDS), "cases": listed}, indent=1)
    (folder / "cases.json").write_text(text + "\n")
    return folder


if __name__ == "__main__":
    print(write())
