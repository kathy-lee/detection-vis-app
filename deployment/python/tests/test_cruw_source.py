"""CRUW frames in recording order, chirp 0, and the annotations beside them."""
import numpy as np

from tools.sources.cruw_source import TEST_SEQUENCES, CruwSource, load_annotations

SEQ = "2019_01_01_TEST001"
CHIRPS = (0, 64, 128, 192)


def fake_tree(root, frames=3, sequence=SEQ):
    folder = root / "TRAIN_RAD_H" / sequence / "RADAR_RA_H"
    folder.mkdir(parents=True)
    for k in range(frames):
        for chirp in CHIRPS:
            np.save(folder / f"{k:06d}_{chirp:04d}.npy", np.full((4, 4, 2), 1000 * k + chirp, np.float32))
    return root


def test_source_order_and_layout(tmp_path):
    source = CruwSource(SEQ, root=fake_tree(tmp_path))
    assert len(source) == 3
    frames = list(source)
    assert [f.frame_id for f in frames] == [0, 1, 2]
    assert [f.seq for f in frames] == [0, 1, 2]
    for k, f in enumerate(frames):
        np.testing.assert_array_equal(f.data, np.full((4, 4, 2), 1000 * k, np.float32))   # chirp 0
        assert f.read_s >= 0 and f.timestamp is None


def test_source_limit(tmp_path):
    source = CruwSource(SEQ, root=fake_tree(tmp_path), limit=2)
    assert len(source) == 2 and [f.frame_id for f in source] == [0, 1]


def test_test_sequences_are_the_apps_four():
    assert TEST_SEQUENCES == ("2019_04_09_BMS1001", "2019_04_30_MLMS001", "2019_05_23_PM1S013",
                              "2019_09_29_ONRD005")


def test_load_annotations(tmp_path):
    (tmp_path / "TRAIN_RAD_H_ANNO").mkdir()
    (tmp_path / "TRAIN_RAD_H_ANNO" / f"{SEQ}.txt").write_text(
        "0 5.1300 -0.6283 cyclist\n0 9.5000 0.1000 car\n2 3.2500 0.2500 pedestrian\n")
    images = tmp_path / "TRAIN_CAM_0" / SEQ / "IMAGES_0"
    images.mkdir(parents=True)
    for k in range(4):
        (images / f"{k:010d}.jpg").write_bytes(b"")
    annotations = load_annotations(tmp_path, SEQ)
    assert annotations == {"frames": 4, "objects": [[0, 5.13, -0.6283, 1], [0, 9.5, 0.1, 2], [2, 3.25, 0.25, 0]]}
