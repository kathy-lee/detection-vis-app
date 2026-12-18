"""T-RODNet's processing for CRUW: per-frame layout, peak finding, location-based NMS."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from radar_detector.errors import BundleError
from radar_detector.networks import module_for
from radar_detector.networks.t_rodnet import cruw
from radar_detector.temporal.contract import TemporalContract

RANGE_GRID = np.linspace(0.8, 25.0, 128).tolist()
AZIMUTH_GRID = np.linspace(-1.5, 1.5, 128).tolist()


def constants(**changes):
    base = {"peak_threshold": 0.3, "ols_threshold": 0.3, "max_detections": 20,
            "object_sizes": [0.5, 1.0, 3.0], "range_grid_m": RANGE_GRID, "azimuth_grid_rad": AZIMUTH_GRID}
    base.update(changes)
    return base


def maps(*peaks):
    """(3, 128, 128) zeros with (class, row, column, score) peaks."""
    m = np.zeros((3, 128, 128), np.float32)
    for c, r, a, s in peaks:
        m[c, r, a] = s
    return m


def run(m, consts=None):
    return cruw.postprocess({"confmaps": m}, consts or constants())


def test_single_peak():
    detections, extra, candidates = run(maps((2, 40, 64, 0.9)))
    assert extra == {}
    (d,) = detections
    assert d["class_id"] == 2 and d["score"] == pytest.approx(0.9)
    assert d["range_m"] == RANGE_GRID[40]
    assert d["azimuth_deg"] == pytest.approx(math.degrees(AZIMUTH_GRID[64]))
    assert d["x_m"] == pytest.approx(RANGE_GRID[40] * math.sin(AZIMUTH_GRID[64]))
    assert d["y_m"] == pytest.approx(RANGE_GRID[40] * math.cos(AZIMUTH_GRID[64]))
    assert candidates.dtype == np.float64
    np.testing.assert_array_equal(candidates[:, :3], [[2, 40, 64]])


def test_plateau_is_not_a_peak():
    detections, _, candidates = run(maps((0, 40, 64, 0.9), (0, 40, 65, 0.9)))
    assert detections == [] and candidates.shape == (0, 4)


def test_border_ignored():
    detections, _, _ = run(maps((0, 0, 64, 0.9), (1, 40, 1, 0.9), (2, 40, 126, 0.9)))
    assert detections == []


def test_threshold_is_strict():
    assert run(maps((0, 40, 64, 0.3)))[0] == []


def test_scores_above_one_kept():
    (d,), _, _ = run(maps((1, 40, 64, 1.7)))
    assert d["score"] == pytest.approx(1.7)


def test_at_most_twenty():
    peaks = [(c, r, a, 0.4 + 0.01 * (10 * c + i))
             for c in range(3) for i, (r, a) in enumerate((r, a) for r in (10, 30, 50, 70, 90) for a in (20, 100))]
    detections, _, candidates = run(maps(*peaks))
    assert len(detections) == 20 and candidates.shape == (20, 4)
    scores = [d["score"] for d in detections]
    assert scores == sorted(scores, reverse=True)


def test_nms_skips_the_entry_after_a_deletion():
    # four car peaks on one row, 5 columns apart: neighbours overlap (OLS about 0.79), two apart
    # still overlap (about 0.39), three apart do not (about 0.12). The first peak deletes the
    # second; the loop then skips the third and keeps the fourth; the third, next in line,
    # deletes the fourth. A plain NMS would keep the first and the fourth instead.
    m = maps((2, 40, 50, 0.9), (2, 40, 55, 0.8), (2, 40, 60, 0.7), (2, 40, 65, 0.6))
    _, _, candidates = run(m)
    np.testing.assert_array_equal(candidates[:, :3], [[2, 40, 50], [2, 40, 60]])


def test_preprocess_layout():
    frame = np.random.default_rng(0).standard_normal((128, 128, 2)).astype(np.float32)
    out = np.empty((1, 2, 128, 128), np.float32)
    result = cruw.preprocess(frame, {}, out)
    assert result is out
    np.testing.assert_array_equal(out[0], frame.transpose(2, 0, 1))


def test_frame_outputs_picks_one_position():
    confmaps = np.random.default_rng(1).random((1, 3, 16, 128, 128), dtype=np.float32)
    share = cruw.frame_outputs({"confmaps": confmaps}, 5)
    np.testing.assert_array_equal(share["confmaps"], confmaps[0, :, 5])


def test_module_registered():
    module = module_for("T_RODNet", "CRUW")
    assert module is cruw
    assert module.OUTPUT_KIND == "maps" and module.WINDOW_AXIS == 2
    assert module.network_input_shape({}) == (1, 2, 16, 128, 128)


def bundle(**changes):
    b = SimpleNamespace(input={"shape": [128, 128, 2], "dtype": "float32"}, preprocessing={},
                        postprocessing=constants(), temporal=TemporalContract(window=16, stride=8, covers=tuple(range(16)),
                                                                              combine="mean"))
    for key, value in changes.items():
        setattr(b, key, value)
    return b


def test_validate_accepts_the_eval_bundle():
    cruw.validate(bundle())


def without(key):
    c = constants()
    del c[key]
    return c


@pytest.mark.parametrize("changes", [
    {"input": {"shape": [128, 128, 4], "dtype": "float32"}},
    {"input": {"shape": [128, 128, 2], "dtype": "float16"}},
    {"temporal": TemporalContract(window=8, stride=8, covers=tuple(range(8)), combine="mean")},
    *({"postprocessing": without(key)} for key in cruw.POSTPROCESSING_KEYS),
    {"postprocessing": constants(range_grid_m=RANGE_GRID[:127])},
    {"postprocessing": constants(azimuth_grid_rad=AZIMUTH_GRID + [1.6])},
    {"postprocessing": constants(object_sizes=[0.5, 1.0])},
    {"preprocessing": {"in_graph": ["layout"]}},
], ids=lambda changes: next(iter(changes)))
def test_validate_refuses(changes):
    with pytest.raises(BundleError):
        cruw.validate(bundle(**changes))
