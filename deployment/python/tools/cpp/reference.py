"""Bundle -> <bundle>_evaluation/cpp/reference/: what the Python processing gives for the first
test frames, step by step. The C++ processing is tested against these files.

    uv run python -m tools.cpp.reference BUNDLE [--frames N]

The folder holds cases.json and, per frame, <case>.<item>.npy:
    frame                the frame as stored
    preprocessed         the frame's slot of the network input (the whole input for a
                         single-frame model)
    output.<name>        the frame's share of the network outputs
    detections           float64 (n, 6), columns as DETECTION_FIELDS
    candidates           as the module returns them, when it returns any
    map.<name>           each map of the result
    <step>               results inside the post-processing, per network (see STEPS)

The FP32 model runs with ONNX Runtime on the CPU: the outputs only have to be real inputs for
the post-processing, so no GPU is needed. For a window model the frames are those of the first
window of the first recording, each at its own position."""
import argparse
import json
from pathlib import Path

import numpy as np

from radar_detector.bundle import load_bundle
from radar_detector.networks import module_for
from radar_detector.networks.t_fftradnet.common import box_nms, decode
from radar_detector.networks.t_rodnet import cruw
from radar_detector.precision_artifacts import artifact_for
from tools.evaluations import evaluation_for
from tools.evaluations.paths import cpp_dir

FOLDER_NAME = "reference"
DETECTION_FIELDS = ("score", "class_id", "range_m", "azimuth_deg", "x_m", "y_m")
# as in the library's ONNX backend: ONNX Runtime cannot load T-RODNet with this optimisation on
DISABLED_OPTIMIZERS = ["MatMulScaleFusion"]


def detections_array(detections: list) -> np.ndarray:
    """A result's detections as float64 (n, 6), columns as DETECTION_FIELDS."""
    rows = [[d[key] for key in DETECTION_FIELDS] for d in detections]
    return np.asarray(rows, np.float64).reshape(len(rows), len(DETECTION_FIELDS))


def radial_steps(outputs: dict, constants: dict) -> dict:
    """decode: the points at the candidate threshold; box_nms: those kept."""
    decoded = decode(outputs["detection"][0], constants["candidate_threshold"], constants["grid"])
    return {"decode": decoded, "box_nms": box_nms(decoded, constants["score_threshold"], constants["nms_iou"])}


def cruw_steps(outputs: dict, constants: dict) -> dict:
    """peaks.<class>: int64 (n, 2) rows [range index, azimuth index] before suppression."""
    steps = {}
    for c, confmap in enumerate(outputs["confmaps"]):
        rows, cols = cruw.find_peaks(confmap, constants["peak_threshold"])
        steps[f"peaks.{c}"] = np.stack((rows, cols), axis=1).astype(np.int64)
    return steps


STEPS = {("T_FFTRadNet", "RADIal"): radial_steps, ("T_RODNet", "CRUW"): cruw_steps}


def _session(onnx_path: Path):
    import onnxruntime
    return onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"],
                                        disabled_optimizers=DISABLED_OPTIMIZERS)


def _run(session, network_input: np.ndarray) -> dict:
    names = [o.name for o in session.get_outputs()]
    return dict(zip(names, session.run(names, {session.get_inputs()[0].name: network_input})))


def write(bundle_folder, frames: int = 2, out_dir=None, evaluation=None, module=None) -> Path:
    """evaluation, module: the bundle's evaluation and processing modules; found from the
    bundle when not given."""
    bundle = load_bundle(bundle_folder)
    module = module or module_for(bundle.network, bundle.dataset)
    module.validate(bundle)
    evaluation = evaluation or evaluation_for(bundle.network, bundle.dataset)
    axis = module.WINDOW_AXIS
    shape = module.network_input_shape(bundle.preprocessing)
    window = 1 if axis is None else shape[axis]
    if axis is not None and frames > window:
        raise SystemExit(f"--frames {frames} is more than one window of {window} frames")
    recording, source = evaluation.recordings(bundle_folder, frames if axis is None else window)[0]
    fed = list(source)
    if axis is not None and len(fed) < window:
        raise SystemExit(f"{recording} has {len(fed)} frames, one window needs {window}")

    session = _session(artifact_for(bundle, "fp32"))
    slots, outputs = [], []
    if axis is None:
        for frame in fed:
            slot = module.preprocess(frame.data, bundle.preprocessing, np.empty(shape, np.float32))
            slots.append(np.array(slot, copy=True))
            outputs.append(module.frame_outputs(_run(session, slot), 0))
    else:
        network_input = np.empty(shape, np.float32)
        for j, frame in enumerate(fed):
            # the frame's slot as a view into the window, as in the library
            slot = network_input[(slice(None),) * axis + (j,)]
            module.preprocess(frame.data, bundle.preprocessing, slot)
            slots.append(np.array(slot, copy=True))
        window_outputs = _run(session, network_input)
        outputs = [module.frame_outputs(window_outputs, j) for j in range(window)]

    out_dir = Path(out_dir) if out_dir else cpp_dir(bundle_folder) / FOLDER_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_of = STEPS.get((bundle.network, bundle.dataset))
    cases = []
    for k, frame in enumerate(fed[:frames]):
        detections, maps, candidates = module.postprocess(outputs[k], bundle.postprocessing)
        items = {"frame": frame.data, "preprocessed": slots[k], "detections": detections_array(detections)}
        items.update({f"output.{name}": value for name, value in outputs[k].items()})
        items.update({f"map.{name}": value for name, value in maps.items()})
        if candidates is not None:
            items["candidates"] = candidates
        if steps_of:
            items.update(steps_of(outputs[k], bundle.postprocessing))
        files = {}
        for item, value in items.items():
            files[item] = f"{k:03d}.{item}.npy"
            np.save(out_dir / files[item], np.ascontiguousarray(value))
        cases.append({"recording": recording, "frame_id": frame.frame_id, "seq": frame.seq,
                      "position": 0 if axis is None else k, "files": files})
    listed = {"network": bundle.network, "dataset": bundle.dataset, "detection_fields": list(DETECTION_FIELDS),
              "preprocessing": bundle.preprocessing, "postprocessing": bundle.postprocessing, "cases": cases}
    (out_dir / "cases.json").write_text(json.dumps(listed, indent=1))
    return out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--frames", type=int, default=2)
    args = parser.parse_args()
    folder = write(args.bundle, args.frames)
    print(f"{folder}: {args.frames} frames")


if __name__ == "__main__":
    main()
