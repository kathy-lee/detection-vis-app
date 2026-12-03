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


def bundle_with(**changes):
    from types import SimpleNamespace
    from tests.test_radial_postprocess import CONSTANTS
    fields = {"input": {"shape": [512, 256, 16], "dtype": "complex64", "layout": "range,doppler,receiver"},
              "preprocessing": {"in_graph": [], "input_mean": [0.0] * 32, "input_std": [1.0] * 32},
              "postprocessing": CONSTANTS}
    fields.update(changes)
    return SimpleNamespace(**fields)


def test_validate_accepts_the_pilot_layout():
    radial.validate(bundle_with())


@pytest.mark.parametrize("changes, message", [
    ({"input": {"shape": [512, 256, 8], "dtype": "complex64", "layout": "x"}}, "shape"),
    ({"input": {"shape": [512, 256, 16], "dtype": "float32", "layout": "x"}}, "dtype"),
    ({"preprocessing": {"in_graph": [], "input_mean": [0.0] * 31, "input_std": [1.0] * 32}}, "input_mean"),
    ({"preprocessing": {"in_graph": [], "input_mean": [0.0] * 32}}, "input_std"),
    ({"preprocessing": {"in_graph": [], "input_mean": [0.0] * 32, "input_std": [0.0] * 32}}, "input_std"),
    ({"postprocessing": {"candidate_threshold": 0.05}}, "score_threshold"),
])
def test_validate_refuses_a_foreign_bundle(changes, message):
    with pytest.raises(BundleError, match=message):
        radial.validate(bundle_with(**changes))


LAYOUT_IN_GRAPH = {"in_graph": ["layout", "normalize"]}
NORMALIZE_IN_GRAPH = {"in_graph": ["normalize"]}


def random_frame(seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((512, 256, 16)) + 1j * rng.standard_normal((512, 256, 16))).astype(np.complex64)


def test_layout_in_graph_hands_frame_over_without_copy():
    frame = random_frame()
    result = radial.preprocess(frame, LAYOUT_IN_GRAPH, np.empty((1, 32, 512, 256), np.float32))
    assert result.shape == (1, 512, 256, 16, 2) and result.dtype == np.float32
    assert np.shares_memory(result, frame)
    assert result[0, 3, 4, 5, 0] == frame[3, 4, 5].real and result[0, 3, 4, 5, 1] == frame[3, 4, 5].imag


def test_normalize_in_graph_skips_numpy_normalization():
    frame = random_frame()
    out = np.empty((1, 32, 512, 256), np.float32)
    radial.preprocess(frame, NORMALIZE_IN_GRAPH, out)
    np.testing.assert_array_equal(out[0, :16], frame.real.transpose(2, 0, 1))
    np.testing.assert_array_equal(out[0, 16:], frame.imag.transpose(2, 0, 1))


@pytest.mark.parametrize("preprocessing, message", [
    ({"in_graph": ["normalise"]}, "normalise"),
    ({"in_graph": ["layout"]}, "layout"),
    ({"in_graph": ["normalize"], "input_mean": [0.0] * 32, "input_std": [1.0] * 32}, "input_mean"),
    ({"in_graph": []}, "input_mean"),
], ids=["unknown_step", "layout_without_normalize", "normalize_in_graph_with_constants", "no_normalization_anywhere"])
def test_in_graph_combination_refused(preprocessing, message):
    with pytest.raises(BundleError, match=message):
        radial.validate(bundle_with(preprocessing=preprocessing))


@pytest.mark.parametrize("preprocessing", [LAYOUT_IN_GRAPH, NORMALIZE_IN_GRAPH])
def test_in_graph_combination_accepted(preprocessing):
    radial.validate(bundle_with(preprocessing=preprocessing))


def test_network_input_shape_follows_in_graph():
    assert radial.network_input_shape(LAYOUT_IN_GRAPH) == (1, 512, 256, 16, 2)
    assert radial.network_input_shape(NORMALIZE_IN_GRAPH) == (1, 32, 512, 256)
    assert radial.network_input_shape(UNIT) == (1, 32, 512, 256)


def test_module_for_pilot():
    assert module_for("T_FFTRadNet", "RADIal") is radial


def test_unknown_network_refused():
    with pytest.raises(BundleError, match="NoNet"):
        module_for("NoNet", "RADIal")
