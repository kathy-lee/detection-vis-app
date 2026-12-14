"""Bundle -> its FP16 and INT8 models (model_fp16.onnx, model_int8.onnx), each listed under files in
bundle.json with a precision record of how it was made.

    uv run python -m tools.make_precision_models BUNDLE [--precisions fp16,int8] [--keep-calibration]

The process:
1. Build the calibration .npz from the bundle's calibration frames.
2. Run ModelOpt for FP16: AutoCast keeps in FP32 the nodes whose values are too large for FP16.
3. Run ModelOpt for INT8, leaving in FP32 the nodes FP16 kept in FP32.
4. After each model, list it under files in bundle.json and add its precision record.
5. Delete the calibration .npz, also when a step fails, unless --keep-calibration is given.

The calibration frames are the training frames the export chose (<bundle>_evaluation/
calibration_sample_ids.csv), preprocessed as the library does and written as one .npz under
TMP_ROOTDIR/calibration/. The models themselves are made by deployment/modelopt/modelopt_convert.py
in its own environment, because ModelOpt pins an ONNX Runtime and an onnx this library does not use.
INT8 needs the FP16 record for its FP32 nodes: made in the same run or present already."""
import argparse
import csv
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import onnx

from radar_detector.bundle import load_bundle
from radar_detector.networks import module_for
from tools.env import repo_env
from tools.evaluations.paths import calibration_ids_path

MODELOPT_DIR = Path(__file__).resolve().parents[2] / "modelopt"
FILES = {"fp16": "model_fp16.onnx", "int8": "model_int8.onnx"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def calibration_path(bundle_dir: Path) -> Path:
    return Path(repo_env()["TMP_ROOTDIR"]) / "calibration" / f"{Path(bundle_dir).name}.npz"


def calibration_frames(bundle) -> np.ndarray:
    """The calibration frames read from the dataset and preprocessed into network input:
    float32 (frames, *network input shape without its batch axis)."""
    from tools.sources.radial_source import RadialSource
    with open(calibration_ids_path(bundle.folder), newline="") as f:
        ids = [int(row["sample_id"]) for row in csv.DictReader(f)]
    module = module_for(bundle.network, bundle.dataset)
    frames = np.empty((len(ids), *module.network_input_shape(bundle.preprocessing)[1:]), np.float32)
    for k, frame in enumerate(RadialSource(sample_ids=ids)):
        # fills frames[k] in place, or returns a view of the frame when the layout is in the graph
        frames[k:k + 1] = module.preprocess(frame.data, bundle.preprocessing, frames[k:k + 1])
    return frames


def run_maker(precision: str, onnx_in: Path, calibration: Path, onnx_out: Path, keep_fp32: list[str]) -> dict:
    """Runs modelopt_convert.py in the ModelOpt environment; its progress goes to this terminal,
    and its last printed line is the record."""
    command = ["uv", "run", "--project", str(MODELOPT_DIR), "python", str(MODELOPT_DIR / "modelopt_convert.py"),
               precision, "--onnx", str(onnx_in), "--calibration", str(calibration), "--out", str(onnx_out)]
    if keep_fp32:
        command += ["--keep-fp32", *keep_fp32]
    # this library's active environment is not the ModelOpt one; uv would only warn and ignore it
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True, env=env)
    return json.loads(result.stdout.strip().splitlines()[-1])


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def make(bundle_dir: Path, precisions: list[str] = ["fp16", "int8"], keep_calibration: bool = False) -> dict:
    bundle_dir = Path(bundle_dir)
    unknown = [p for p in precisions if p not in FILES]
    if unknown:
        raise SystemExit(f"unknown precision {', '.join(unknown)}; choose from {', '.join(FILES)}")
    bundle = load_bundle(bundle_dir)
    data = json.loads((bundle_dir / "bundle.json").read_text())
    artifacts = data["precision"]["artifacts"]
    if "int8" in precisions and "fp16" not in precisions and "fp16" not in artifacts:
        raise SystemExit("int8 leaves in FP32 the nodes the fp16 conversion kept, so it needs fp16: "
                         "add fp16 to --precisions")

    model = bundle_dir / "model.onnx"
    source = data["files"]["model.onnx"]["sha256"]
    calibration = calibration_path(bundle_dir)
    calibration.parent.mkdir(parents=True, exist_ok=True)
    try:
        frames = calibration_frames(bundle)
        input_name = onnx.load(str(model), load_external_data=False).graph.input[0].name
        np.savez(calibration, **{input_name: frames})
        for precision in ("fp16", "int8"):
            if precision not in precisions:
                continue
            name = FILES[precision]
            keep = artifacts["fp16"]["fp32_nodes"] if precision == "int8" else []
            # written beside the final name and moved in only with its record, so the bundle never
            # lists a file whose checksum it does not hold
            partial = bundle_dir / f"{name}.tmp-{os.getpid()}"
            try:
                record = run_maker(precision, model, calibration, partial, keep)
                # a converter that rewrites its input would leave model.onnx failing its checksum
                if sha256(model) != source:
                    raise SystemExit(f"the {precision} conversion changed model.onnx; the bundle no longer "
                                     f"matches bundle.json: export it again")
                os.replace(partial, bundle_dir / name)
            finally:
                partial.unlink(missing_ok=True)
            data["files"][name] = {"sha256": sha256(bundle_dir / name)}
            artifacts[precision] = {"file": name, "source_sha256": source, **record,
                                    "calibration_frames": len(frames),
                                    "date": datetime.datetime.now().isoformat(timespec="seconds")}
            if precision == "fp16" and "int8" not in precisions and "int8" in artifacts:
                # INT8 keeps FP16's FP32 nodes; made from the previous FP16 list it no longer matches
                del artifacts["int8"]
                data["files"].pop(FILES["int8"], None)
                print(f"{FILES['int8']} was made with the previous FP16 model's FP32 nodes and is no "
                      f"longer listed in bundle.json; make it again with --precisions int8")
            write_json_atomic(bundle_dir / "bundle.json", data)
    finally:
        if not keep_calibration:
            calibration.unlink(missing_ok=True)
    return data["precision"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--precisions", default="fp16,int8", help="comma-separated, from fp16,int8")
    parser.add_argument("--keep-calibration", action="store_true",
                        help="keep the calibration .npz (about 4.3 GB for 256 RADIal frames)")
    args = parser.parse_args()
    block = make(args.bundle, args.precisions.split(","), args.keep_calibration)
    for precision, record in block["artifacts"].items():
        print(f"{precision}: {record['file']}, FP32 nodes {record['fp32_nodes'] or 'none'}, "
              f"measured {record['measured'] or '{}'}")


if __name__ == "__main__":
    main()
