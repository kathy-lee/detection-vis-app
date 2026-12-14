"""Helpers every exporter shares: file hashes, the repository's git state, a training run's
data loaders, and the choice of calibration frames."""
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                            text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True,
                                text=True, check=True).stdout.strip())
    return {"git_commit": commit, "uncommitted_changes": dirty}


def load_run(run_dir: Path):
    """(train_info dict, train loader, test loader), with the run's own split."""
    from detection_vis_backend.jobs.tasks import _parse_datafiles
    from detection_vis_backend.train.inference import relocate_datafile
    from detection_vis_backend.train.train import CreateDataLoaders

    info = json.loads((run_dir / "train_info.txt").read_text())
    datafiles = [relocate_datafile(d, d["id"]) for d in info["datafiles"]]
    _parse_datafiles(datafiles)
    with tempfile.TemporaryDirectory() as split_files:
        train_loader, _, test_loader = CreateDataLoaders(datafiles, info["features"], dict(info["model_config"]),
                                                         info["train_config"], split_files)
    return info, train_loader, test_loader


def select_calibration(indices: list[int], n: int = 256) -> list[int]:
    """n frames spread evenly over the split, so the calibration sees every part of the drive
    rather than one stretch of it; the same split always gives the same frames."""
    ordered = sorted(int(i) for i in indices)
    if len(ordered) <= n:
        return ordered
    positions = np.unique(np.round(np.linspace(0, len(ordered) - 1, n)).astype(int))
    return [ordered[p] for p in positions]


def subset_parser(subset):
    adapter = subset.dataset
    if hasattr(adapter, "datasets"):  # ConcatDataset of one datafile
        (adapter,) = adapter.datasets
    return adapter.parser
