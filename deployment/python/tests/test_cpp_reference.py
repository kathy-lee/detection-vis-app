"""Reference files for the C++ tests: what the Python processing gives for real frames, and the
small invented cases kept in the repository."""
import json

import numpy as np
import pytest

from radar_detector.networks.t_fftradnet import radial
from radar_detector.networks.t_fftradnet.common import box_nms, decode
from radar_detector.networks.t_rodnet import cruw
from tests.test_detector import frame as radial_frame
from tests.test_detector import radial_bundle
from tests.window_model import frame as window_frame
from tests.window_model import identity_bundle, make_module
from tools.cpp import npy_cases, reference
from tools.sources.frame import Frame


class FakeEvaluation:
    def __init__(self, frames):
        self.frames, self.limits = frames, []

    def recordings(self, bundle_folder, limit):
        self.limits.append(limit)
        return [("test", self.frames[:limit])]


def frames_of(arrays, first_id=100):
    return [Frame(frame_id=first_id + k, timestamp=None, data=a, read_s=0.0, seq=k) for k, a in enumerate(arrays)]


def load(folder, case, item):
    return np.load(folder / case["files"][item])


@pytest.fixture
def radial_reference(tmp_path):
    (tmp_path / "bundle").mkdir()
    bundle = radial_bundle(tmp_path / "bundle")
    evaluation = FakeEvaluation(frames_of([radial_frame(0), radial_frame(1), radial_frame(2)]))
    folder = reference.write(bundle, frames=2, out_dir=tmp_path / "reference", evaluation=evaluation)
    return bundle, folder, json.loads((folder / "cases.json").read_text()), evaluation


def test_reference_lists_one_case_per_frame(radial_reference):
    _, folder, listed, evaluation = radial_reference
    assert evaluation.limits == [2]
    assert listed["network"] == "T_FFTRadNet" and listed["dataset"] == "RADIal"
    assert [(c["recording"], c["frame_id"], c["position"]) for c in listed["cases"]] == [("test", 100, 0), ("test", 101, 0)]
    for case in listed["cases"]:
        assert all((folder / name).is_file() for name in case["files"].values())


def test_reference_round_trips_through_numpy(radial_reference):
    bundle_folder, folder, listed, _ = radial_reference
    constants = json.loads((bundle_folder / "bundle.json").read_text())["postprocessing"]
    assert listed["postprocessing"] == constants
    for k, case in enumerate(listed["cases"]):
        np.testing.assert_array_equal(load(folder, case, "frame"), radial_frame(k))
        assert load(folder, case, "preprocessed").shape == (1, 32, 512, 256)
        outputs = {"detection": load(folder, case, "output.detection"),
                   "segmentation": load(folder, case, "output.segmentation")}
        assert outputs["detection"].shape == (1, 3, 128, 224) and outputs["detection"].dtype == np.float32
        detections, maps, candidates = radial.postprocess(outputs, constants)
        np.testing.assert_array_equal(load(folder, case, "candidates"), candidates)
        np.testing.assert_array_equal(load(folder, case, "map.freespace"), maps["freespace"])
        assert load(folder, case, "map.freespace").dtype == np.bool_
        stored = load(folder, case, "detections")
        assert stored.shape == (len(detections), 6) and stored.dtype == np.float64
        for row, detection in zip(stored, detections):
            assert list(row) == [detection[key] for key in reference.DETECTION_FIELDS]
        # the steps inside the post-processing
        decoded = decode(outputs["detection"][0], constants["candidate_threshold"], constants["grid"])
        np.testing.assert_array_equal(load(folder, case, "decode"), decoded)
        np.testing.assert_array_equal(load(folder, case, "box_nms"),
                                      box_nms(decoded, constants["score_threshold"], constants["nms_iou"]))


def test_reference_of_a_window_model_takes_positions_of_one_window(tmp_path):
    temporal = {"window": 4, "stride": 4, "covers": "all", "fill": "none"}
    bundle = identity_bundle(tmp_path, temporal)
    evaluation = FakeEvaluation(frames_of([window_frame(k) for k in range(1, 7)]))
    folder = reference.write(bundle, frames=3, out_dir=tmp_path / "reference", evaluation=evaluation,
                             module=make_module())
    listed = json.loads((folder / "cases.json").read_text())
    assert evaluation.limits == [4]   # one whole window is fed, although three frames are kept
    assert [(c["frame_id"], c["position"]) for c in listed["cases"]] == [(100, 0), (101, 1), (102, 2)]
    for k, case in enumerate(listed["cases"]):
        np.testing.assert_array_equal(load(folder, case, "frame"), window_frame(k + 1))
        # the frame in its window slot, and the model returns its input
        np.testing.assert_array_equal(load(folder, case, "preprocessed"), window_frame(k + 1)[None, None])
        np.testing.assert_array_equal(load(folder, case, "output.m"), window_frame(k + 1))


def test_reference_refuses_a_recording_shorter_than_the_window(tmp_path):
    temporal = {"window": 4, "stride": 4, "covers": "all", "fill": "none"}
    bundle = identity_bundle(tmp_path, temporal)
    evaluation = FakeEvaluation(frames_of([window_frame(k) for k in range(3)]))
    with pytest.raises(SystemExit, match="window"):
        reference.write(bundle, frames=2, out_dir=tmp_path / "reference", evaluation=evaluation, module=make_module())


def test_cruw_extra_holds_the_peaks_of_each_class():
    rng = np.random.default_rng(3)
    confmaps = rng.random((3, 16, 20), dtype=np.float32)
    extra = reference.cruw_steps({"confmaps": confmaps}, {"peak_threshold": 0.5})
    for c in range(3):
        rows, cols = cruw.find_peaks(confmaps[c], 0.5)
        np.testing.assert_array_equal(extra[f"peaks.{c}"], np.stack((rows, cols), axis=1))
        assert extra[f"peaks.{c}"].dtype == np.int64


# ---- the invented cases kept in the repository


def test_invented_cases_are_reproducible(tmp_path):
    npy_cases.write(tmp_path / "one")
    npy_cases.write(tmp_path / "two")
    names = sorted(p.name for p in (tmp_path / "one").iterdir())
    assert names == sorted(p.name for p in (tmp_path / "two").iterdir()) and "cases.json" in names
    for name in names:
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes(), name


def test_invented_cases_are_small(tmp_path):
    npy_cases.write(tmp_path)
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) < 40_000


def test_invented_cases_hold_what_the_python_functions_give(tmp_path):
    npy_cases.write(tmp_path)
    cases = json.loads((tmp_path / "cases.json").read_text())["cases"]

    def arrays(case, part):
        return {key: np.load(tmp_path / name) for key, name in case[part].items()}

    case = cases["radial_postprocess"]
    detections, maps, candidates = radial.postprocess(arrays(case, "inputs"), case["constants"])
    expected = arrays(case, "expected")
    np.testing.assert_array_equal(expected["candidates"], candidates)
    np.testing.assert_array_equal(expected["freespace"], maps["freespace"])
    assert expected["detections"].shape == (len(detections), 6) and len(detections) >= 2

    case = cases["cruw_postprocess"]
    detections, _, candidates = cruw.postprocess(arrays(case, "inputs"), case["constants"])
    expected = arrays(case, "expected")
    np.testing.assert_array_equal(expected["candidates"], candidates)
    assert len(detections) == case["constants"]["max_detections"]   # the cut to the top scores is exercised

    case = cases["cruw_peaks"]
    rows, cols = cruw.find_peaks(arrays(case, "inputs")["confmap"], case["constants"]["peak_threshold"])
    np.testing.assert_array_equal(arrays(case, "expected")["peaks"], np.stack((rows, cols), axis=1))
    assert len(rows) >= 3


def test_equal_scores_case_keeps_the_later_candidate(tmp_path):
    """Python's box_nms leaves the order of equal scores to an unstable sort; the C++ library
    defines it: the later candidate first. The stored expectation is the defined one."""
    npy_cases.write(tmp_path)
    case = json.loads((tmp_path / "cases.json").read_text())["cases"]["radial_nms_equal_scores"]
    points = np.load(tmp_path / case["inputs"]["points"])
    kept = np.load(tmp_path / case["expected"]["kept"])
    tied = points[points[:, 2] == points[:, 2].max()]
    assert len(tied) == 2                                   # two candidates share the top score
    np.testing.assert_array_equal(kept[0], tied[1])         # the later one survives
    assert not any((kept == tied[0]).all(axis=1))           # and removes the earlier one, which overlaps it


def test_stable_nms_equals_box_nms_without_ties():
    rng = np.random.default_rng(5)
    points = np.stack((rng.uniform(5, 60, 40), rng.uniform(-30, 30, 40), rng.permutation(40) / 40), axis=1)
    np.testing.assert_array_equal(npy_cases.box_nms_stable(points, 0.2, 0.05), box_nms(points, 0.2, 0.05))


def test_committed_cases_are_current():
    """The files in deployment/cpp/tests/data/cases are what npy_cases writes today."""
    committed = npy_cases.DEFAULT_DIR
    if not committed.is_dir():
        pytest.skip(f"{committed} has not been written yet")
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as fresh:
        npy_cases.write(Path(fresh))
        for path in sorted(Path(fresh).iterdir()):
            assert (committed / path.name).read_bytes() == path.read_bytes(), path.name
        assert sorted(p.name for p in committed.iterdir()) == sorted(p.name for p in Path(fresh).iterdir())
