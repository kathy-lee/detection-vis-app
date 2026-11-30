import numpy as np
import pytest

from radar_detector.errors import BundleError
from radar_detector.networks import module_for
from radar_detector.networks.t_fftradnet import radial

UNIT = {"input_mean": [0.0] * 32, "input_std": [1.0] * 32, "in_graph": []}


def test_preprocess_fills_out_in_place():
    out = np.empty((1, 32, 512, 256), np.float32)
    frame = np.zeros((512, 256, 16), np.complex64)
    result = radial.preprocess(frame, UNIT, out)
    assert result is out and result.dtype == np.float32 and result.shape == (1, 32, 512, 256)


def test_channel_layout():
    out = np.empty((1, 32, 512, 256), np.float32)
    frame = np.full((512, 256, 16), 1 + 2j, np.complex64)
    radial.preprocess(frame, UNIT, out)
    assert np.all(out[0, :16] == 1) and np.all(out[0, 16:] == 2)


def test_normalization_per_channel():
    constants = {"input_mean": list(range(32)), "input_std": [2.0] * 32, "in_graph": []}
    out = np.empty((1, 32, 512, 256), np.float32)
    frame = np.full((512, 256, 16), 10 + 20j, np.complex64)
    radial.preprocess(frame, constants, out)
    assert out[0, 3, 0, 0] == pytest.approx((10 - 3) / 2) and out[0, 20, 0, 0] == pytest.approx((20 - 20) / 2)


def test_module_for_pilot():
    assert module_for("T_FFTRadNet", "RADIal") is radial


def test_unknown_network_refused():
    with pytest.raises(BundleError, match="NoNet"):
        module_for("NoNet", "RADIal")
