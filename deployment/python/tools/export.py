"""Training run folder -> model bundle(s) with the FP32 PyTorch reference accuracy, plus the
evaluation data the benchmark needs (test ground truth, calibration frames), written beside each
bundle in <bundle>_evaluation/.

Runs in the repository's .venv (it needs the backend and PyTorch):

    .venv/bin/python deployment/python/tools/export.py RUN_NAME --epoch 131

Supported runs:
- T-FFTRadNet on RADIal with RD input: one bundle, MODEL_ROOTDIR/bundles/RUN (or --out).
- T-RODNet on CRUW: two bundles from one model file, RUN_eval (16-frame windows every 8 frames,
  overlaps averaged) and RUN_stream (a window per frame, its newest frame only), in
  MODEL_ROOTDIR/bundles (or --out)."""
import argparse
import hashlib
import importlib
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parents[1]))

from tools.env import repo_env  # noqa: E402

logger = logging.getLogger("export")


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


def exporter_for(model_config: dict):
    """The exporter module for a run's model configuration. T-RODNet's configuration names no
    dataset; its exporter refuses a run whose data is not CRUW."""
    key = (model_config.get("class"), model_config.get("dataset"), model_config.get("input_mode"))
    if key == ("T_FFTRadNet", "RADIal", "RD"):
        return importlib.import_module("tools.exporters.export_t_fftradnet_radial")
    if model_config.get("class") == "T_RODNet":
        return importlib.import_module("tools.exporters.export_t_rodnet_cruw")
    raise SystemExit(f"export supports T-FFTRadNet on RADIal with RD input and T-RODNet on CRUW; "
                     f"this run is {model_config.get('class')} (dataset {model_config.get('dataset')}, "
                     f"input {model_config.get('input_mode')})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="training run folder name under MODEL_ROOTDIR")
    parser.add_argument("--epoch", type=int, help="checkpoint epoch (default: the last)")
    parser.add_argument("--out", help="bundle folder for T-FFTRadNet, folder of both bundles for T-RODNet "
                                      "(default: MODEL_ROOTDIR/bundles[/RUN])")
    parser.add_argument("--skip-reference", action="store_true",
                        help="do not run the FP32 test-set evaluation (reference_accuracy stays null)")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--input-transform", choices=("numpy", "graph"), default="graph",
                        help="T-FFTRadNet only: where the input layout and normalisation run: inside "
                             "model.onnx (default; measured faster) or in the library's NumPy preprocessing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    env = repo_env()
    os.environ.setdefault("DATASET_ROOTDIR", env["DATASET_ROOTDIR"])
    os.environ.setdefault("MODEL_ROOTDIR", env["MODEL_ROOTDIR"])
    os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost/postgres")
    model_root = Path(env["MODEL_ROOTDIR"])
    run_dir = model_root / args.run
    model_config = json.loads((run_dir / "train_info.txt").read_text())["model_config"]
    for folder in exporter_for(model_config).export_from_command_line(run_dir, args, model_root):
        accuracy = json.loads((folder / "bundle.json").read_text())["provenance"]["reference_accuracy"]
        print(f"bundle: {folder}")
        if accuracy:
            print("reference accuracy:", json.dumps(accuracy["metrics"]))


if __name__ == "__main__":
    main()
