"""The library's RADIal RD preprocessing against the training adapter (repo .venv)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from radar_detector.networks.t_fftradnet import radial

REPO = Path(__file__).resolve().parents[4]
STATISTICS = REPO / "detection_vis_backend" / "datasets" / "adapters" / "tfftradnet_statistics.json"


def rd_constants():
    stats = json.loads(STATISTICS.read_text())["RADIal"]["RD"]
    return {"input_mean": stats["input_mean"], "input_std": stats["input_std"], "in_graph": []}


def test_statistics_equal_the_adapter_constants():
    from detection_vis_backend.datasets.adapters.radial import RD_INPUT_MEAN, RD_INPUT_STD
    c = rd_constants()
    np.testing.assert_allclose(c["input_mean"], RD_INPUT_MEAN, rtol=1e-6)
    np.testing.assert_allclose(c["input_std"], RD_INPUT_STD, rtol=1e-6)


@pytest.mark.dataset
def test_preprocess_equals_the_adapter():
    from detection_vis_backend.datasets.adapters.radial import TFFTRadNetOnRADIal
    from detection_vis_backend.datasets.dataset import RADIal
    from tools.env import repo_env

    parser = RADIal()
    parser.parse(1, os.path.join(repo_env()["DATASET_ROOTDIR"], "radial"), "RADIal-labeled", "")
    adapter = TFFTRadNetOnRADIal(parser, ["RD"], {"input_mode": "RD"}, {})
    out = np.empty((1, 32, 512, 256), np.float32)
    for i in (0, 100, 500, 1000, 8000):
        expected = np.transpose(adapter._input(i), (2, 0, 1))
        radial.preprocess(np.load(parser.RD_filenames[i]), rd_constants(), out)
        np.testing.assert_allclose(out[0], expected, rtol=1e-6, atol=1e-6)
