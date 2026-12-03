"""Frames of RADIal's labelled release, read from radar_FFT in recording order.

A sequence's frames are the labels.csv rows whose `dataset` column names it, ordered by the
`index` column; a frame with several labelled objects has several rows but is read once.
Reading the file is timed here, so the disk read is its own stage, apart from the library's."""
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.env import repo_env


@dataclass
class Frame:
    frame_id: int
    timestamp: float | None
    data: np.ndarray
    read_s: float
    # time the consumer waited for the frame; set by read_ahead, None when frames are read in line
    wait_s: float | None = None

    @property
    def ready_s(self) -> float:
        """The time the processing loop paid to get this frame."""
        return self.read_s if self.wait_s is None else self.wait_s


def default_root() -> Path:
    return Path(repo_env()["DATASET_ROOTDIR"]) / "radial" / "RADIal-labeled"


def _frames_by_sequence(root: Path) -> dict:
    """sequence -> [(index, numSample)] sorted by index, one entry per frame."""
    sequences = {}
    with open(root / "labels.csv", newline="") as f:
        for r in csv.DictReader(f):
            sequences.setdefault(r["dataset"], set()).add((int(r["index"]), int(r["numSample"])))
    return {name: sorted(frames) for name, frames in sequences.items()}


class RadialSource:
    def __init__(self, root: Path | None = None, sequence: str | None = None, sample_ids: list | None = None):
        self.root = Path(root) if root else default_root()
        if sample_ids is not None:
            self.sample_ids = [int(s) for s in sample_ids]
        else:
            sequences = _frames_by_sequence(self.root)
            if sequence not in sequences:
                raise ValueError(f"sequence {sequence!r} is not in {self.root / 'labels.csv'}")
            self.sample_ids = [sample for _, sample in sequences[sequence]]

    @staticmethod
    def sequences(root: Path | None = None) -> list:
        return sorted(_frames_by_sequence(Path(root) if root else default_root()))

    def __len__(self):
        return len(self.sample_ids)

    def __iter__(self):
        for sample in self.sample_ids:
            start = time.perf_counter()
            data = np.load(self.root / "radar_FFT" / f"fft_{sample:06d}.npy")
            yield Frame(frame_id=sample, timestamp=None, data=data, read_s=time.perf_counter() - start)
