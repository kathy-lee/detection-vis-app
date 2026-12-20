"""Helpers shared by T-FFTRadNet's dataset modules: decoding the detection map into points and
the non-maximum suppression the evaluation uses (axis-aligned 4 m x 1.8 m boxes)."""
import numpy as np


def decode(det_map: np.ndarray, threshold: float, grid: dict) -> np.ndarray:
    """det_map (3, range cells, azimuth cells): score, range and azimuth regression.
    Returns float64 rows [range_m, azimuth_deg, score] of the cells scoring >= threshold, in
    row-major cell order. The arithmetic follows the app's decode term for term, including
    the float64 casts, so the values are bit-equal to it."""
    stride = grid["stride"]
    range_res, azimuth_res = grid["range_resolution_m"], grid["azimuth_resolution_deg"]
    reg_mean, reg_std = grid["reg_mean"], grid["reg_std"]
    range_bins, angle_bins = np.where(det_map[0] >= threshold)
    reg_r = det_map[1, range_bins, angle_bins].astype(np.float64)
    reg_a = det_map[2, range_bins, angle_bins].astype(np.float64)
    r = range_bins * stride * range_res + reg_r * reg_std[0] + reg_mean[0]
    a = (angle_bins - det_map.shape[2] / 2) * stride * azimuth_res + reg_a * reg_std[1] + reg_mean[1]
    c = det_map[0, range_bins, angle_bins].astype(np.float64)
    return np.stack((r, a, c), axis=1) if len(r) else np.zeros((0, 3))


def boxes_of(points: np.ndarray, box_length_m: float = 4.0, box_width_m: float = 1.8) -> np.ndarray:
    """[range, azimuth, ...] rows -> (x1, y1, x2, y2): a box of the given width centred on the
    point laterally, starting at the point and extending box_length_m away from the sensor."""
    rad = np.radians(points[:, 1])
    x = np.sin(rad) * points[:, 0]
    y = np.cos(rad) * points[:, 0]
    return np.stack((x - box_width_m / 2, y, x + box_width_m / 2, y + box_length_m), axis=1)


def _iou(box, boxes):
    inter = (np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
             * np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None))
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter)


def box_nms(points: np.ndarray, score_threshold: float, iou_threshold: float,
            box_length_m: float = 4.0, box_width_m: float = 1.8) -> np.ndarray:
    """Rows [range, azimuth, score] with score > score_threshold, sorted by score (highest
    first; of equal scores the later input row first); each kept box removes the later ones
    overlapping it with IoU >= iou_threshold."""
    points = points[points[:, 2] > score_threshold]
    # A stable sort, so that the order of equal scores does not depend on NumPy's sorting method.
    points = points[np.argsort(points[:, 2], kind="stable")[::-1]]
    boxes = boxes_of(points, box_length_m, box_width_m)
    i = 0
    while i < len(points) - 1:
        keep = np.ones(len(points), bool)
        keep[i + 1:] = _iou(boxes[i], boxes[i + 1:]) < iou_threshold
        points, boxes = points[keep], boxes[keep]
        i += 1
    return points
