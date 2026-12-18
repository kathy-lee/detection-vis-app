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
import importlib
import json
import logging
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1]))

from tools.env import repo_env  # noqa: E402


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
