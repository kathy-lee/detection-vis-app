"""FP32 ONNX model -> FP16 or INT8 ONNX model, with NVIDIA Model Optimizer (ModelOpt).

    python modelopt_convert.py fp16 --onnx model.onnx --calibration frames.npz --out model_fp16.onnx
    python modelopt_convert.py int8 --onnx model.onnx --calibration frames.npz --out model_int8.onnx \\
        --keep-fp32 NODE ...

FP16: the FP32 model runs on the calibration frames, one at a time; every node whose float inputs
or outputs exceed DATA_MAX there stays FP32, and AutoCast turns the rest into FP16.
INT8: entropy calibration inserts QuantizeLinear/DequantizeLinear pairs; the nodes named in
--keep-fp32 are neither quantized nor turned into FP16.

The graph input and outputs stay FP32 in both. The last line printed is a JSON record of how the
file was made. The calibration file is a .npz with one array, keyed by the graph input name,
of shape (frames, ...)."""
import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import modelopt
import numpy as np
import onnx
from onnx import TensorProto

# AutoCast's defaults. DATA_MAX sits far below FP16's 65,504 because a value near the limit can
# still overflow in the next sum; INIT_MAX is FP16's largest value.
DATA_MAX = 512
INIT_MAX = 65504
PROVIDERS = ["cuda:0", "cpu"]


def node_patterns(names: list[str]) -> list[str]:
    """ModelOpt matches node names as regular expressions; exported names contain '/' and '.'."""
    return [f"^{re.escape(name)}$" for name in names]


def fp32_nodes(model: onnx.ModelProto) -> list[str]:
    """The compute nodes that still produce FLOAT tensors: those AutoCast kept in FP32. Casts are
    the boundaries between precisions, not computation."""
    typed = onnx.shape_inference.infer_shapes(model)
    types = {v.name: v.type.tensor_type.elem_type
             for v in (*typed.graph.input, *typed.graph.value_info, *typed.graph.output)}
    return [node.name for node in typed.graph.node
            if node.op_type != "Cast" and any(types.get(t) == TensorProto.FLOAT for t in node.output)]


def reference_absmax(onnx_in: str, calibration_npz: str) -> dict[str, float]:
    """{float tensor: largest absolute value over the calibration frames}, for the graph input and
    every float tensor the FP32 model computes.

    The frames run one at a time and only the running maximum is kept. AutoCast's own reference
    run holds every intermediate tensor of every frame until the end, which for a full-size radar
    network on 256 frames runs out of memory."""
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    model = onnx.load(onnx_in)
    typed = onnx.shape_inference.infer_shapes(model)
    listed = {o.name for o in model.graph.output}
    model.graph.output.extend(v for v in typed.graph.value_info
                              if v.type.tensor_type.elem_type == TensorProto.FLOAT and v.name not in listed)
    session = ort.InferenceSession(model.SerializeToString(),
                                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    with np.load(calibration_npz) as data:
        (input_name,) = data.files
        frames = data[input_name]
    stats = {input_name: float(np.abs(frames).max())}
    for k in range(len(frames)):
        for name, value in zip(names, session.run(names, {input_name: frames[k:k + 1]})):
            stats[name] = max(stats.get(name, 0.0), float(np.abs(value).max()) if value.size else 0.0)
    return stats


def nodes_over(model: onnx.ModelProto, stats: dict[str, float], limit: float) -> dict[str, float]:
    """{node: its largest float input or output} for the nodes where that exceeds limit: AutoCast's
    range rule, over float tensors only (integer shape tensors hold sizes like 512, not data)."""
    over = {}
    for node in model.graph.node:
        values = [stats[t] for t in (*node.input, *node.output) if t in stats]
        if values and max(values) > limit:
            over[node.name] = max(values)
    return over


def make_fp16(onnx_in: str, calibration_npz: str, onnx_out: str) -> dict:
    """Writes the FP16 model: runs the FP32 model on the calibration frames, keeps in FP32 every
    node whose float inputs or outputs exceed DATA_MAX there, and lets AutoCast turn the rest into
    FP16 (AutoCast also keeps in FP32 a node whose weights exceed INIT_MAX). Returns the record,
    with the kept nodes and their measured largest values."""
    from modelopt.onnx.autocast.convert import convert_to_mixed_precision
    stats = reference_absmax(onnx_in, calibration_npz)
    over = nodes_over(onnx.load(onnx_in, load_external_data=False), stats, DATA_MAX)
    # data_max=inf switches off AutoCast's own reference run; the nodes it would find are passed in
    model = convert_to_mixed_precision(onnx_in, low_precision_type="fp16", data_max=np.inf,
                                       init_max=INIT_MAX, keep_io_types=True,
                                       nodes_to_exclude=node_patterns(list(over)), providers=PROVIDERS)
    onnx.save(model, onnx_out)
    kept = fp32_nodes(model)
    return {"tool": "modelopt.autocast", "tool_version": modelopt.__version__,
            "settings": {"low_precision_type": "fp16", "data_max": DATA_MAX, "init_max": INIT_MAX,
                         "keep_io_types": True, "range_measured_on": "float tensors, frame by frame"},
            "fp32_nodes": kept, "measured": {name: over[name] for name in kept if name in over}}


def make_int8(onnx_in: str, calibration_npz: str, onnx_out: str, keep_fp32: list[str]) -> dict:
    """Writes the INT8 model: entropy calibration on the calibration frames sets the INT8 scales,
    and every quantizable node except those in keep_fp32 reads INT8-quantized inputs and weights
    through QuantizeLinear/DequantizeLinear pairs. What is not quantized runs in FP16, except the
    keep_fp32 nodes, which stay FP32. Returns the record.

    quantize() is told to leave the rest in FP32, and the FP16 conversion is done here: quantize()'s
    own FP16 step can protect only whole op types, and would turn the keep_fp32 nodes into FP16.
    quantize() reads a copy: it writes shape annotations back into the file it is given."""
    from modelopt.onnx.autocast.convert import convert_to_f16
    from modelopt.onnx.quantization import quantize
    with np.load(calibration_npz) as frames:
        data = {name: frames[name] for name in frames.files}
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.onnx"
        shutil.copyfile(onnx_in, source)
        quantized = Path(tmp) / "quantized.onnx"
        quantize(str(source), quantize_mode="int8", calibration_data=data, calibration_method="entropy",
                 calibration_eps=PROVIDERS, nodes_to_exclude=node_patterns(keep_fp32),
                 high_precision_dtype="fp32", output_path=str(quantized))
        model = onnx.load(str(quantized))
    model = convert_to_f16(model, low_precision_type="fp16", keep_io_types=True,
                           nodes_to_exclude=node_patterns(keep_fp32))
    onnx.save(model, onnx_out)
    return {"tool": "modelopt.quantization", "tool_version": modelopt.__version__,
            "settings": {"quantize_mode": "int8", "calibration_method": "entropy",
                         "high_precision_dtype": "fp16", "calibration_eps": PROVIDERS},
            "fp32_nodes": list(keep_fp32), "measured": {}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("precision", choices=["fp16", "int8"])
    parser.add_argument("--onnx", required=True, help="the FP32 model")
    parser.add_argument("--calibration", required=True, help=".npz of calibration frames")
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep-fp32", nargs="*", default=[], help="int8: node names to leave in FP32")
    args = parser.parse_args()
    if args.precision == "fp16":
        record = make_fp16(args.onnx, args.calibration, args.out)
    else:
        record = make_int8(args.onnx, args.calibration, args.out, args.keep_fp32)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
