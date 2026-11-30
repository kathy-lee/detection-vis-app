"""T-FFTRadNet on RADIal, RD input: the stored complex range-Doppler matrix in, detections in
metres and degrees plus the freespace map out.

Rewrites of the app's TFFTRadNetOnRADIal (RD mode) input and DetectionMapPipeline output,
tested equal to them."""
import math

import numpy as np

from radar_detector.networks.t_fftradnet.common import box_nms, decode

NETWORK_INPUT_SHAPE = (1, 32, 512, 256)

_CACHE = {}


def _channel_constants(constants):
    """(mean, std) as (32, 1, 1) float32 arrays, built once per constants dict."""
    key = id(constants)
    if key not in _CACHE:
        mean = np.asarray(constants["input_mean"], np.float32).reshape(32, 1, 1)
        std = np.asarray(constants["input_std"], np.float32).reshape(32, 1, 1)
        _CACHE[key] = (constants, mean, std)
    return _CACHE[key][1:]


def preprocess(frame: np.ndarray, constants: dict, out: np.ndarray) -> np.ndarray:
    """frame: complex64 (512 range, 256 Doppler, 16 receivers) as stored in radar_FFT.
    out: float32 (1, 32, 512, 256), filled in place: real parts in channels 0-15, imaginary
    parts in 16-31, each channel as (x - mean) / std."""
    mean, std = _channel_constants(constants)
    dst = out[0]
    dst[:16] = frame.real.transpose(2, 0, 1)
    dst[16:] = frame.imag.transpose(2, 0, 1)
    np.subtract(dst, mean, out=dst)
    np.divide(dst, std, out=dst)
    return out


def postprocess(outputs: dict, constants: dict) -> tuple:
    """outputs: "detection" (1, 3, 128, 224) and "segmentation" (1, 1, 256, 224) logits.
    Returns (detections, maps, candidates): detections after the score threshold and NMS,
    highest score first; maps["freespace"] bool (256, 224); candidates the decoded points
    [range_m, azimuth_deg, score] at the candidate threshold, before thresholding and NMS,
    which accuracy scoring needs."""
    candidates = decode(outputs["detection"][0], constants["candidate_threshold"], constants["grid"])
    kept = box_nms(candidates, constants["score_threshold"], constants["nms_iou"])
    detections = []
    for range_m, azimuth_deg, score in kept.tolist():
        rad = math.radians(azimuth_deg)
        detections.append({"score": score, "class_id": 0, "range_m": range_m, "azimuth_deg": azimuth_deg,
                           "x_m": range_m * math.sin(rad), "y_m": range_m * math.cos(rad)})
    # sigmoid(logit) >= t  <=>  logit >= log(t / (1 - t)); no exponentials over the whole map
    t = constants["freespace_threshold"]
    freespace = outputs["segmentation"][0, 0] >= math.log(t / (1 - t))
    return detections, {"freespace": freespace}, candidates
