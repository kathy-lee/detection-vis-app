"""T-RODNet on CRUW -> two bundles from one model file: 16 consecutive frames in, one confidence
map per class and frame out.

- <run>_eval: windows every 8 frames, overlapping predictions averaged; the setting the app's
  test accuracy was measured with.
- <run>_stream: a window per frame, its newest frame only; no delay.

Each gets the CRUW test ground truth and the calibration windows in <bundle>_evaluation/, and its
reference accuracy measured with the PyTorch network through the library's own window handling.
Run through tools/export.py."""
import datetime
import json
import logging
import shutil
from pathlib import Path

import pandas as pd

from tools.evaluations.paths import calibration_ids_path, cruw_ground_truth_path, evaluation_dir
from tools.exporters.common import git_state, select_calibration, sha256

logger = logging.getLogger("export")

RUN = "T_RODNet_CRUW_Oct-21-2026_10:04:46"
# (batch, real and imaginary part, frames, range, azimuth)
NETWORK_INPUT_SHAPE = (1, 2, 16, 128, 128)
WINDOW = NETWORK_INPUT_SHAPE[2]
FRAME_PERIOD_S = 1 / 30   # CRUW's radar runs at 30 frames per second

TEMPORAL = {
    "eval": {"window": WINDOW, "stride": 8, "covers": "all", "combine": "mean", "fill": "none",
             "frame_period_s": FRAME_PERIOD_S},
    "stream": {"window": WINDOW, "stride": 1, "covers": [WINDOW - 1], "fill": "none",
               "frame_period_s": FRAME_PERIOD_S},
}
PUBLISHED_ACCURACY = {"metrics": {"AP": 83.27, "AR": 86.98}, "source": "T-RODNet paper, Table I", "reproduced": True}
OUTPUTS = {"classes": ["pedestrian", "cyclist", "car"],
           "detection_fields": ["score", "class_id", "range_m", "azimuth_deg", "x_m", "y_m"], "maps": {}}


def build_network(model_config, checkpoint):
    import torch
    from detection_vis_backend.networks.network import T_RODNet

    net = T_RODNet(**{k: v for k, v in model_config.items() if k != "class"})
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["net_state_dict"]
    net.load_state_dict(state)
    return net.eval(), state


def export_onnx(net, path: Path, opset: int = 17) -> None:
    """The raw confidence maps are exported as they are: the network was trained with mean squared
    error on them, so no sigmoid belongs after it."""
    import onnx
    import torch

    x = torch.zeros(NETWORK_INPUT_SHAPE)
    with torch.no_grad():
        output_shape = net.eval()(x).shape
        torch.onnx.export(net, x, str(path), opset_version=opset,
                          input_names=["input"], output_names=["confmaps"], do_constant_folding=True)
    # The exporter cannot infer the output's size and leaves most of it open; the backends
    # allocate their output buffers from the size in the file.
    model = onnx.load(str(path))
    for dim, size in zip(model.graph.output[0].type.tensor_type.shape.dim, output_shape, strict=True):
        dim.dim_value = size
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def pytorch_pipeline(net, bundle):
    """The bundle's window handling (store, call rhythm, combine, post-processing) around the
    PyTorch network instead of a backend; net is on the GPU."""
    import numpy as np
    import torch
    from radar_detector.networks import module_for
    from radar_detector.pipeline import Pipeline
    from radar_detector.temporal.window_store import HostStore

    module = module_for(bundle.network, bundle.dataset)
    store = HostStore(module.network_input_shape(bundle.preprocessing), module.WINDOW_AXIS)

    def run(window):
        with torch.no_grad():
            out = net(torch.from_numpy(np.ascontiguousarray(window)).cuda())
        return {"confmaps": out.cpu().numpy()}

    return Pipeline(module, bundle.preprocessing, bundle.postprocessing, bundle.temporal, store, run)


def reference_accuracy(net, bundle) -> dict:
    """FP32 PyTorch over the test recordings through the bundle's own temporal setting, each
    recording reset before and flushed after; frames never predicted count as empty."""
    import torch
    from tools.evaluations import cruw_evaluation as evaluation

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    pipeline = pytorch_pipeline(net, bundle)
    results, frames = {}, 0
    for name, recording in evaluation.recordings(bundle.folder, None):
        logger.info("reference %s: %s, %d frames", bundle.folder.name, name, len(recording))
        pipeline.reset()
        out = []
        for frame in recording:
            out += pipeline.detect(frame.data, frame.frame_id, seq=frame.seq, keep_candidates=True)
        results[name] = out + pipeline.flush(keep_candidates=True)
        frames += len(recording)
    return {"split": "test", "frames": frames, "backend": "torch_eager", "precision": "fp32",
            "metrics": evaluation.score(bundle.folder, results, None)}


def _check_run(info) -> list:
    """The run's training sequences; refuses a run whose data is not CRUW."""
    from tools.sources.cruw_source import TEST_SEQUENCES
    other = sorted({d.get("parse") for d in info["datafiles"]} - {"CRUW"})
    if other:
        raise SystemExit(f"the T-RODNet exporter supports CRUW runs only; this run's data is parsed as {other}")
    return [d["name"] for d in info["datafiles"] if d["name"] not in TEST_SEQUENCES]


def write_calibration_windows(sequences: list, root: Path, path: Path) -> None:
    """256 window starts spread evenly over every possible window of the training sequences:
    columns sequence, start_frame."""
    from tools.sources.cruw_source import CruwSource
    starts = [(s, k) for s in sequences for k in range(len(CruwSource(s, root=root)) - WINDOW + 1)]
    chosen = [starts[i] for i in select_calibration(list(range(len(starts))))]
    pd.DataFrame(chosen, columns=["sequence", "start_frame"]).to_csv(path, index=False)


def postprocessing(train_config: dict, root: Path) -> dict:
    from tools.scoring.cruw_scoring import OBJECT_SIZES, grids
    radar = json.loads((root / "sensor_config_rod2021.json").read_text())["radar_cfg"]
    rng, agl = grids(radar)
    return {"peak_threshold": train_config["peak_thres"], "ols_threshold": train_config["ols_thres"],
            "max_detections": train_config["max_dets"], "object_sizes": list(OBJECT_SIZES),
            "range_grid_m": rng.tolist(), "azimuth_grid_rad": agl.tolist()}


def export_bundles(run_dir: Path, epoch: int | None, out_root: Path, reference: bool, opset: int = 17) -> list:
    """[<out_root>/<run>_eval, <out_root>/<run>_stream]."""
    import onnx
    import torch
    from detection_vis_backend.train.inference_cost import find_checkpoint
    from radar_detector.bundle import load_bundle
    from tools.sources.cruw_source import TEST_SEQUENCES, default_root, load_annotations

    run_dir, out_root = Path(run_dir), Path(out_root)
    info = json.loads((run_dir / "train_info.txt").read_text())
    training_sequences = _check_run(info)
    root = default_root()
    checkpoint = Path(find_checkpoint(str(run_dir), epoch))
    epoch = int(checkpoint.name.split("_epoch")[1].split("_")[0])
    folders = {which: out_root / f"{run_dir.name}_{which}" for which in TEMPORAL}
    for folder in folders.values():
        evaluation_dir(folder).mkdir(parents=True, exist_ok=True)
        folder.mkdir(exist_ok=True)

    net, _ = build_network(info["model_config"], checkpoint)
    logger.info("exporting %s epoch %d to %s", run_dir.name, epoch, ", ".join(str(f) for f in folders.values()))
    export_onnx(net, folders["eval"] / "model.onnx", opset)
    shutil.copyfile(folders["eval"] / "model.onnx", folders["stream"] / "model.onnx")

    ground_truth = {s: load_annotations(root, s) for s in TEST_SEQUENCES}
    for folder in folders.values():
        cruw_ground_truth_path(folder).write_text(json.dumps(ground_truth))
        write_calibration_windows(training_sequences, root, calibration_ids_path(folder))

    model_sha = sha256(folders["eval"] / "model.onnx")
    for which, folder in folders.items():
        manifest = {
            "bundle_format_version": 1,
            "network": "T_RODNet",
            "dataset": "CRUW",
            "provenance": {
                "training_run": run_dir.name,
                "checkpoint": {"file": checkpoint.name, "epoch": epoch, "sha256": sha256(checkpoint)},
                "code": git_state(),
                "export": {"date": datetime.datetime.now().isoformat(timespec="seconds"),
                           "tools": {"torch": torch.__version__, "onnx": onnx.__version__, "opset": opset}},
                "reference_accuracy": None,
                "published_accuracy": PUBLISHED_ACCURACY,
            },
            "files": {"model.onnx": {"sha256": model_sha}},
            "input": {"shape": [128, 128, 2], "dtype": "float32", "layout": "range,azimuth,real_imag",
                      "representation": "CRUW RADAR_RA_H frame, chirp 0, as stored (<frame>_0000.npy)"},
            "preprocessing": {"in_graph": []},
            "postprocessing": postprocessing(info["train_config"], root),
            "precision": {"artifacts": {}},
            "outputs": OUTPUTS,
            "temporal": TEMPORAL[which],
        }
        (folder / "bundle.json").write_text(json.dumps(manifest, indent=2))

    if reference:
        net = net.cuda()
        for folder in folders.values():
            accuracy = reference_accuracy(net, load_bundle(folder))
            manifest = json.loads((folder / "bundle.json").read_text())
            manifest["provenance"]["reference_accuracy"] = accuracy
            (folder / "bundle.json").write_text(json.dumps(manifest, indent=2))
            logger.info("%s reference: %s", folder.name, accuracy["metrics"])
    return [folders["eval"], folders["stream"]]


def export_from_command_line(run_dir: Path, args, model_root: Path) -> list:
    out_root = Path(args.out) if args.out else model_root / "bundles"
    return export_bundles(run_dir, args.epoch, out_root, not args.skip_reference, args.opset)
