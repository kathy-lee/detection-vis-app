"""Frames of one CRUW recording in order, and its annotations.

Each frame is stored as one file per chirp, TRAIN_RAD_H/<sequence>/RADAR_RA_H/<frame>_<chirp>.npy,
float32 (128 range, 128 azimuth, 2 real/imaginary); the source reads chirp 0, as the app does
for T-RODNet at test time. Reading the file is timed here, so the disk read is its own stage."""
import os
import time
from pathlib import Path

import numpy as np

from tools.env import repo_env
from tools.sources.frame import Frame

# the app's test split (four sequences held out of training), in its order
TEST_SEQUENCES = ("2019_04_09_BMS1001", "2019_04_30_MLMS001", "2019_05_23_PM1S013", "2019_09_29_ONRD005")
CLASSES = ("pedestrian", "cyclist", "car")
CHIRP_SUFFIX = "_0000.npy"


def default_root() -> Path:
    return Path(repo_env()["DATASET_ROOTDIR"]) / "CRUW"


class CruwSource:
    def __init__(self, sequence: str, root: Path | None = None, limit: int | None = None, start: int = 0):
        """start: the position in the recording of the first frame read; limit: how many."""
        self.sequence = sequence
        self.folder = Path(root if root is not None else default_root()) / "TRAIN_RAD_H" / sequence / "RADAR_RA_H"
        if not self.folder.is_dir():
            raise ValueError(f"no CRUW recording at {self.folder}")
        ids = sorted(int(name[:-len(CHIRP_SUFFIX)]) for name in os.listdir(self.folder) if name.endswith(CHIRP_SUFFIX))[start:]
        self.frame_ids = ids[:limit] if limit is not None else ids

    def __len__(self):
        return len(self.frame_ids)

    def frame_files(self) -> list:
        """[(frame_id, seq, path)] in feeding order; a frame's number in the recording is both."""
        return [(k, k, self.folder / f"{k:06d}{CHIRP_SUFFIX}") for k in self.frame_ids]

    def __iter__(self):
        for k, seq, path in self.frame_files():
            start = time.perf_counter()
            data = np.load(path)
            yield Frame(frame_id=k, timestamp=None, data=data, read_s=time.perf_counter() - start, seq=seq)


def load_annotations(root: Path, sequence: str) -> dict:
    """{"frames": n, "objects": [[frame, range_m, azimuth_rad, class_id], ...]} from
    TRAIN_RAD_H_ANNO/<sequence>.txt; n is the number of camera images, as the app counts frames."""
    root = Path(root)
    objects = []
    for line in (root / "TRAIN_RAD_H_ANNO" / f"{sequence}.txt").read_text().splitlines():
        if line.strip():
            frame, rng, agl, name = line.split()
            objects.append([int(frame), float(rng), float(agl), CLASSES.index(name)])
    frames = len(os.listdir(root / "TRAIN_CAM_0" / sequence / "IMAGES_0"))
    return {"frames": frames, "objects": objects}
