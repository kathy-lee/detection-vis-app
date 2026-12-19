"""The frame list the C++ tools read: the frames a Python benchmark feeds, in the same order."""
import json

import numpy as np

from tools.cpp import frame_list
from tools.evaluations.paths import cpp_dir
from tools.sources.cruw_source import CruwSource
from tools.sources.radial_source import RadialSource

SEQ = "2019_04_09_BMS1001"


def cruw_tree(root, frames, sequence=SEQ):
    folder = root / "TRAIN_RAD_H" / sequence / "RADAR_RA_H"
    folder.mkdir(parents=True)
    for k in range(frames):
        np.save(folder / f"{k:06d}_0000.npy", np.full((128, 128, 2), k, np.float32))
    return root


class FakeEvaluation:
    """Stands in for an evaluation module: two recordings read from fake trees."""

    def __init__(self, root):
        self.root, self.asked = root, []

    def recordings(self, bundle_folder, limit):
        self.asked.append((bundle_folder, limit))
        lengths, left = [], limit
        for name, n in (("first", 3), ("second", 4)):
            n = n if left is None else min(n, left)
            left = None if left is None else left - n
            if n:
                lengths.append((name, CruwSource(name, root=self.root, limit=n)))
        return lengths


def fake_evaluation(tmp_path):
    cruw_tree(tmp_path, 3, "first")
    cruw_tree(tmp_path, 4, "second")
    return FakeEvaluation(tmp_path)


def test_cpp_dir_is_beside_the_bundle(tmp_path):
    assert cpp_dir(tmp_path / "bundles" / "run") == tmp_path / "bundles" / "run_evaluation" / "cpp"


def test_cruw_source_names_its_files(tmp_path):
    source = CruwSource(SEQ, root=cruw_tree(tmp_path, 3), limit=2)
    folder = tmp_path / "TRAIN_RAD_H" / SEQ / "RADAR_RA_H"
    assert source.frame_files() == [(0, 0, folder / "000000_0000.npy"), (1, 1, folder / "000001_0000.npy")]
    # the same frames, with the same numbers, as iterating the source
    assert [(f.frame_id, f.seq) for f in source] == [(i, s) for i, s, _ in source.frame_files()]


def test_radial_source_names_its_files(tmp_path):
    (tmp_path / "radar_FFT").mkdir()
    for sample in (7, 5):
        np.save(tmp_path / "radar_FFT" / f"fft_{sample:06d}.npy", np.zeros((2, 2), np.complex64))
    source = RadialSource(root=tmp_path, sample_ids=[7, 5])
    assert source.frame_files() == [(7, None, tmp_path / "radar_FFT" / "fft_000007.npy"),
                                    (5, None, tmp_path / "radar_FFT" / "fft_000005.npy")]
    assert [(f.frame_id, f.seq) for f in source] == [(7, None), (5, None)]


def test_frame_list_holds_the_recordings_in_order(tmp_path):
    evaluation = fake_evaluation(tmp_path)
    listed = frame_list.frame_list(tmp_path / "bundle", None, evaluation)
    assert evaluation.asked == [(tmp_path / "bundle", None)]
    assert [r["name"] for r in listed["recordings"]] == ["first", "second"]
    assert [f["frame_id"] for f in listed["recordings"][0]["frames"]] == [0, 1, 2]
    assert [f["seq"] for f in listed["recordings"][1]["frames"]] == [0, 1, 2, 3]
    first = listed["recordings"][0]["frames"][0]
    assert first == {"path": str(tmp_path / "TRAIN_RAD_H" / "first" / "RADAR_RA_H" / "000000_0000.npy"),
                     "frame_id": 0, "seq": 0}
    assert listed["limit"] is None


def test_frame_list_equals_what_the_recordings_yield(tmp_path):
    evaluation = fake_evaluation(tmp_path)
    listed = frame_list.frame_list(tmp_path / "bundle", None, evaluation)
    for (name, source), recording in zip(evaluation.recordings(None, None), listed["recordings"]):
        assert recording["name"] == name
        assert [(f.frame_id, f.seq) for f in source] == [(f["frame_id"], f["seq"]) for f in recording["frames"]]
        for frame, entry in zip(source, recording["frames"]):
            np.testing.assert_array_equal(np.load(entry["path"]), frame.data)


def test_limit_cuts_as_the_benchmark_does(tmp_path):
    listed = frame_list.frame_list(tmp_path / "bundle", 5, fake_evaluation(tmp_path))
    assert [(r["name"], len(r["frames"])) for r in listed["recordings"]] == [("first", 3), ("second", 2)]
    assert listed["limit"] == 5


def test_write_puts_frames_json_beside_the_bundle(tmp_path):
    bundle = tmp_path / "bundles" / "run"
    path = frame_list.write(bundle, None, fake_evaluation(tmp_path))
    assert path == tmp_path / "bundles" / "run_evaluation" / "cpp" / "frames.json"
    assert json.loads(path.read_text()) == frame_list.frame_list(bundle, None, fake_evaluation_again(tmp_path))


def fake_evaluation_again(tmp_path):
    """The trees exist already; only the object is new."""
    return FakeEvaluation(tmp_path)
