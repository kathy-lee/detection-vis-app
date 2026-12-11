"""The library's RADIal post-processing against DetectionMapPipeline and decode (repo .venv)."""
import numpy as np
import torch

from radar_detector.networks.t_fftradnet import common, radial
from tests.test_radial_postprocess import CONSTANTS


def random_outputs(seed):
    rng = np.random.default_rng(seed)
    det = rng.standard_normal((1, 3, 128, 224)).astype(np.float32)
    # peak heights vary by seed: none above the candidate threshold, a few, or many
    scale = (0.04, 0.3, 1.0)[seed % 3]
    det[0, 0] = (scale * rng.random((128, 224)) ** 40).astype(np.float32)
    seg = rng.standard_normal((1, 1, 256, 224)).astype(np.float32)
    return {"detection": det, "segmentation": seg}


def test_decode_equals_the_app():
    from detection_vis_backend.train.utils import decode
    for seed in range(20):
        det = random_outputs(seed)["detection"][0]
        expected = np.asarray(decode(det, 0.05)).reshape(-1, 3)
        np.testing.assert_array_equal(common.decode(det, 0.05, CONSTANTS["grid"]), expected)


def test_postprocess_equals_the_pipeline():
    from detection_vis_backend.train.inference_cost import DetectionMapPipeline
    from detection_vis_backend.train.utils import RA_to_cartesian_box
    pipeline = DetectionMapPipeline()
    counts = []
    for seed in range(20):
        out = random_outputs(seed)
        (objects, freespace), = pipeline.postprocess(
            {"Detection": torch.from_numpy(out["detection"]), "Segmentation": torch.from_numpy(out["segmentation"])},
            None)
        detections, maps, _ = radial.postprocess(out, CONSTANTS)
        counts.append(len(detections))
        objects = np.asarray(objects).reshape(-1, 9)
        assert len(detections) == len(objects)
        if len(objects):
            ours = np.array([[d["score"]] + RA_to_cartesian_box([[d["range_m"], d["azimuth_deg"]]])[0]
                             for d in detections])
            np.testing.assert_allclose(ours, objects, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(maps["freespace"], freespace)
    assert min(counts) == 0 and max(counts) > 5, counts
