"""T-FFTRadNet on RADIal (RD input) -> model bundle (bundle.json, model.onnx, model.pth) with the
FP32 eager reference accuracy, plus the test ground truth the benchmark scores against
(radial_test_ground_truth.npz) and the training frames the reduced-precision models are calibrated
on (calibration_sample_ids.csv), written beside the bundle in <bundle>_evaluation/.

Run through tools/export.py."""
import datetime
import json
import logging
import os
import tempfile
from pathlib import Path

import numpy as np

from tools.evaluations.paths import calibration_ids_path, evaluation_dir, ground_truth_path
from tools.exporters.common import REPO, git_state, load_run, select_calibration, sha256, subset_parser

logger = logging.getLogger("export")

ONNX_INPUT_SHAPE = (1, 32, 512, 256)
STATISTICS = REPO / "detection_vis_backend" / "datasets" / "adapters" / "tfftradnet_statistics.json"

# The app's DetectionMapPipeline / FFTRadNet evaluation constants (train/inference_cost.py,
# train/utils.py:decode).
RADIAL_POSTPROCESSING = {
    "candidate_threshold": 0.05, "score_threshold": 0.2, "nms_iou": 0.05, "freespace_threshold": 0.5,
    "grid": {"range_resolution_m": 0.201171875, "azimuth_resolution_deg": 0.2, "stride": 4,
             "reg_mean": [0.4048094369863972, 0.3997392847799934],
             "reg_std": [0.6968599580482511, 0.6942950877813826]},
}

# radial_freespace: the 512 x 900 polar image (range x 180 degrees) cropped to 89.6 degrees and
# halved, so a row is two range bins (2 x 0.201171875 m) and a column 0.4 degrees.
RADIAL_OUTPUTS = {
    "classes": ["vehicle"],
    "detection_fields": ["score", "class_id", "range_m", "azimuth_deg", "x_m", "y_m"],
    "maps": {"freespace": {"axes": ["range", "azimuth"], "shape": [256, 224],
                           "resolution": [0.40234375, 0.4], "extent": [[0.0, 103.0], [-44.8, 44.8]],
                           "values": "boolean, true = free space"}},
}


def write_calibration_ids(train_loader, path: Path):
    import pandas as pd
    parser = subset_parser(train_loader.dataset)
    chosen = select_calibration(list(train_loader.dataset.indices))
    pd.DataFrame({"sample_id": [parser.sample_keys[i] for i in chosen]}).to_csv(path, index=False)


def build_network(model_config, checkpoint):
    import torch
    from detection_vis_backend.networks.network import T_FFTRadNet

    net = T_FFTRadNet(**{k: v for k, v in model_config.items() if k != "class"})
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["net_state_dict"]
    missing = net.load_state_dict(state, strict=False).missing_keys
    if missing:
        raise RuntimeError(f"checkpoint lacks weights for {missing}")
    return net.eval(), state


def export_onnx(net, path: Path, opset: int, input_shape=ONNX_INPUT_SHAPE):
    import torch

    class Outputs(torch.nn.Module):
        """The network's dict output as the (detection, segmentation) pair ONNX needs."""
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            out = self.net(x)
            return out["Detection"], out["Segmentation"]

    with torch.no_grad():
        torch.onnx.export(Outputs(net).eval(), torch.zeros(input_shape), str(path), opset_version=opset,
                          input_names=["input"], output_names=["detection", "segmentation"],
                          do_constant_folding=True)
    import onnx
    onnx.checker.check_model(str(path))


def write_ground_truth(test_loader, run_dir: Path, path: Path):
    """The test frames in the order the run's test_sample_ids.csv lists them: their RD file,
    box labels and freespace label."""
    import pandas as pd
    subset = test_loader.dataset
    parser = subset_parser(subset)
    frames = pd.read_csv(run_dir / "test_sample_ids.csv")["original sample id in the file"].tolist()
    if [int(i) for i in subset.indices] != frames:
        raise RuntimeError("the rebuilt test split differs from the run's test_sample_ids.csv")
    boxes, freespace = [], []
    for k in range(len(subset)):
        item = subset[k]
        boxes.append(np.asarray(item["box_label"], np.float32))
        freespace.append(np.asarray(item["seg_label"], bool))
    box_labels = np.empty(len(boxes), object)
    box_labels[:] = boxes
    np.savez_compressed(path, frame_index=np.asarray(frames), sample_ids=np.asarray([parser.sample_keys[i] for i in frames]),
                        rd_files=np.asarray([os.path.basename(parser.RD_filenames[i]) for i in frames]),
                        box_labels=box_labels, freespace=np.stack(freespace))


def reference_accuracy(net, test_loader, info):
    import torch
    from detection_vis_backend.train.evaluate import TFFTRadNet_radial_evaluation
    net = net.to("cuda")
    # the reference is FP32: without this, cuDNN convolutions run in TF32 on Ampere GPUs
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with tempfile.TemporaryDirectory() as out, torch.no_grad():
        r = TFFTRadNet_radial_evaluation(net, test_loader, info["train_config"], info["features"], out, "test", "cuda")
    return {"split": "test", "frames": len(test_loader.dataset), "backend": "torch_eager", "precision": "fp32",
            "metrics": {"AP": float(r["mAP"]) * 100, "AR": float(r["mAR"]) * 100,
                        "freespace_mIoU": float(r["mIoU"]) * 100}}


def export_bundle(run_dir: Path, epoch: int | None, out_dir: Path, reference: bool, opset: int = 17,
                  input_transform: str = "graph") -> Path:
    """input_transform "graph" (default): the input layout and normalisation are exported inside
    model.onnx, which then takes the stored frame as a float32 view; "numpy": the library lays out
    and normalises each frame. On the RTX 3090 PC (2026-12-04, 1035 test frames, TensorRT FP16)
    the graph form cut preprocess + inference from 18.4 to 7.2 ms median, at equal accuracy."""
    import onnx
    import torch
    from detection_vis_backend.train.inference_cost import find_checkpoint

    run_dir, out_dir = Path(run_dir), Path(out_dir)
    info = json.loads((run_dir / "train_info.txt").read_text())
    model_config = info["model_config"]
    if (model_config.get("class"), model_config.get("dataset"), model_config.get("input_mode")) != \
            ("T_FFTRadNet", "RADIal", "RD"):
        raise SystemExit("export supports T-FFTRadNet on RADIal with RD input only")
    checkpoint = Path(find_checkpoint(str(run_dir), epoch))
    epoch = int(checkpoint.name.split("_epoch")[1].split("_")[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir(out_dir).mkdir(exist_ok=True)

    net, state = build_network(model_config, checkpoint)
    logger.info("exporting %s epoch %d to %s", run_dir.name, epoch, out_dir)
    stats = json.loads(STATISTICS.read_text())["RADIal"]["RD"]
    if input_transform == "graph":
        from tools.exporters.t_fftradnet_radial_transforms import with_input_transform
        export_onnx(with_input_transform(net, stats, layout=True).eval(), out_dir / "model.onnx", opset,
                    input_shape=(1, 512, 256, 16, 2))
        preprocessing = {"in_graph": ["layout", "normalize"]}
    else:
        export_onnx(net, out_dir / "model.onnx", opset)
        preprocessing = {"in_graph": [], "input_mean": stats["input_mean"], "input_std": stats["input_std"]}
    torch.save({"net_state_dict": state, "epoch": epoch}, out_dir / "model.pth")

    info, train_loader, test_loader = load_run(run_dir)
    write_ground_truth(test_loader, run_dir, ground_truth_path(out_dir))
    write_calibration_ids(train_loader, calibration_ids_path(out_dir))
    accuracy = reference_accuracy(net, test_loader, info) if reference else None

    bundle = {
        "bundle_format_version": 1,
        "network": "T_FFTRadNet",
        "dataset": "RADIal",
        "provenance": {
            "training_run": run_dir.name,
            "checkpoint": {"file": checkpoint.name, "epoch": epoch, "sha256": sha256(checkpoint)},
            "code": git_state(),
            "export": {"date": datetime.datetime.now().isoformat(timespec="seconds"),
                       "tools": {"torch": torch.__version__, "onnx": onnx.__version__, "opset": opset}},
            "reference_accuracy": accuracy,
        },
        "files": {name: {"sha256": sha256(out_dir / name)} for name in ("model.onnx", "model.pth")},
        "input": {"shape": [512, 256, 16], "dtype": "complex64", "layout": "range,doppler,receiver",
                  "representation": "RADIal radar_FFT matrix as stored (fft_*.npy)"},
        "preprocessing": preprocessing,
        "postprocessing": RADIAL_POSTPROCESSING,
        "precision": {"artifacts": {}},
        "outputs": RADIAL_OUTPUTS,
    }
    (out_dir / "bundle.json").write_text(json.dumps(bundle, indent=2))
    return out_dir


def export_from_command_line(run_dir: Path, args, model_root: Path) -> list:
    out = Path(args.out) if args.out else model_root / "bundles" / run_dir.name
    return [export_bundle(run_dir, args.epoch, out, not args.skip_reference, args.opset, args.input_transform)]
