"""T-RODNet on CRUW: chirp 0 of each range-azimuth frame in, 16 frames per window; per frame,
three raw confidence maps (pedestrian, cyclist, car) out, turned into points.

The post-processing is a rewrite of the app's post_process_single_frame (detect_peaks, lnms),
tested equal to it: same peaks, same suppression order, same top 20. The app examines every
pixel in Python; this examines only the pixels over the threshold."""
import math

import numpy as np

from radar_detector.errors import BundleError

NETWORK_INPUT_SHAPE = (1, 2, 16, 128, 128)
FRAME_SHAPE, FRAME_DTYPE = (128, 128, 2), "float32"
WINDOW = NETWORK_INPUT_SHAPE[2]
N_CLASSES = 3
GRID_SIZE = 128
OUTPUT_KIND = "maps"   # per-frame maps, combined across windows before post-processing
WINDOW_AXIS = 2
POSTPROCESSING_KEYS = ("peak_threshold", "ols_threshold", "max_detections", "object_sizes",
                       "range_grid_m", "azimuth_grid_rad")
# a peak is the only maximum of its 3 x 5 (range x azimuth) neighbourhood
NEIGHBOURS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-2, -1, 0, 1, 2) if (dr, dc) != (0, 0)]


def validate(bundle) -> None:
    """Refuse a bundle whose input, window or constants this module cannot use."""
    if tuple(bundle.input["shape"]) != FRAME_SHAPE:
        raise BundleError(f"input shape {bundle.input['shape']} is not a CRUW range-azimuth frame {list(FRAME_SHAPE)}")
    if bundle.input["dtype"] != FRAME_DTYPE:
        raise BundleError(f"input dtype {bundle.input['dtype']} is not {FRAME_DTYPE}")
    if bundle.temporal.window != WINDOW:
        raise BundleError(f"temporal window {bundle.temporal.window} is not T-RODNet's {WINDOW} frames")
    if bundle.preprocessing.get("in_graph"):
        raise BundleError("preprocessing in_graph must be empty: T-RODNet's graph holds no preprocessing")
    post = bundle.postprocessing
    missing = [key for key in POSTPROCESSING_KEYS if key not in post]
    if missing:
        raise BundleError(f"postprocessing lacks {', '.join(missing)}")
    for key in ("range_grid_m", "azimuth_grid_rad"):
        if len(post[key]) != GRID_SIZE:
            raise BundleError(f"postprocessing {key} must list {GRID_SIZE} numbers, not {len(post[key])}")
    if len(post["object_sizes"]) != N_CLASSES:
        raise BundleError(f"postprocessing object_sizes must list {N_CLASSES} numbers, one per class")


def network_input_shape(preprocessing: dict) -> tuple:
    return NETWORK_INPUT_SHAPE


def preprocess(frame: np.ndarray, constants: dict, out: np.ndarray) -> np.ndarray:
    """frame: float32 (128 range, 128 azimuth, 2 real/imaginary) as stored. Fills out,
    the frame's slot (1, 2, 128, 128), with real and imaginary in front; no normalisation."""
    np.copyto(out[0], frame.transpose(2, 0, 1))
    return out


def frame_outputs(outputs: dict, position: int) -> dict:
    """One window position's confidence maps, (3, 128, 128)."""
    return {"confmaps": outputs["confmaps"][0, :, position]}


_CACHE = {}


def _geometry(constants):
    """Per grid cell: range, azimuth, Cartesian x, y and x^2 + y^2, built once per constants dict."""
    key = id(constants)
    if key not in _CACHE:
        rng = np.asarray(constants["range_grid_m"], np.float64)
        agl = np.asarray(constants["azimuth_grid_rad"], np.float64)
        x = rng[:, None] * np.sin(agl)[None, :]
        y = rng[:, None] * np.cos(agl)[None, :]
        _CACHE[key] = (constants, rng.tolist(), agl.tolist(), x.tolist(), y.tolist(), (x ** 2 + y ** 2).tolist())
    return _CACHE[key][1:]


def find_peaks(confmap: np.ndarray, threshold: float) -> tuple:
    """(rows, columns) in row-major order of the pixels over threshold, rows 1..126 and
    columns 2..125, strictly greater than the other 14 pixels of their neighbourhood."""
    rows, cols = np.nonzero(confmap[1:-1, 2:-2] > threshold)
    rows += 1
    cols += 2
    center = confmap[rows, cols]
    keep = np.ones(len(rows), bool)
    for dr, dc in NEIGHBOURS:
        keep &= center > confmap[rows + dr, cols + dc]
    return rows[keep], cols[keep]


def _class_nms(rows, cols, scores, kappa, x, y, s2, ols_threshold, max_detections):
    """The app's lnms: highest score first; each kept point deletes the remaining points whose
    object location similarity (OLS) with it exceeds the threshold. Deleting while iterating
    skips the point after each deletion, as in the app, whose accuracy includes it."""
    order = np.argsort(-scores, kind="mergesort")
    remaining = [(int(rows[i]), int(cols[i]), float(scores[i])) for i in order]
    kept = []
    while remaining and len(kept) < max_detections:
        star = remaining.pop(0)
        kept.append(star)
        r1, a1 = star[0], star[1]
        x1, y1, area = x[r1][a1], y[r1][a1], s2[r1][a1] * kappa
        for i, (r2, a2, _) in enumerate(remaining):
            dx, dy = x1 - x[r2][a2], y1 - y[r2][a2]
            if math.exp(-((dx ** 2 + dy ** 2) / 2 / area)) > ols_threshold:
                del remaining[i]
    return kept


def postprocess(outputs: dict, constants: dict) -> tuple:
    """outputs: "confmaps" (3, 128, 128), raw (no sigmoid). Returns (detections, {}, candidates):
    detections highest score first, at most max_detections over all classes; candidates the
    same points as float64 rows [class, range index, azimuth index, score], which scoring needs."""
    confmaps = outputs["confmaps"]
    rng, agl, x, y, s2 = _geometry(constants)
    max_detections = constants["max_detections"]
    table = -np.ones((N_CLASSES * max_detections, 4))
    for c in range(N_CLASSES):
        rows, cols = find_peaks(confmaps[c], constants["peak_threshold"])
        kept = _class_nms(rows, cols, confmaps[c][rows, cols], constants["object_sizes"][c] / 100,
                          x, y, s2, constants["ols_threshold"], max_detections)
        for k, (r, a, score) in enumerate(kept):
            table[c * max_detections + k] = (c, r, a, score)
    # the app's order: stable ascending sort by score, reversed, so equal scores come last row first
    table = table[table[:, 3].argsort(kind="mergesort")[::-1]][:max_detections]
    candidates = table[table[:, 0] != -1]
    detections = []
    for c, r, a, score in candidates.tolist():
        r, a = int(r), int(a)
        detections.append({"score": score, "class_id": int(c), "range_m": rng[r],
                           "azimuth_deg": math.degrees(agl[a]), "x_m": x[r][a], "y_m": y[r][a]})
    return detections, {}, candidates
