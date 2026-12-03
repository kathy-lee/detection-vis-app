"""FP32 ONNX model -> FP16 or INT8 ONNX model, with NVIDIA Model Optimizer (ModelOpt).

    python modelopt_convert.py fp16 --onnx model.onnx --calibration frames.npz --out model_fp16.onnx
    python modelopt_convert.py int8 --onnx model.onnx --calibration frames.npz --out model_int8.onnx \\
        --keep-fp32 NODE ...

FP16: AutoCast runs the FP32 model on the calibration frames and keeps in FP32 every node whose
inputs or outputs exceed DATA_MAX there; the rest becomes FP16.
INT8: entropy calibration inserts QuantizeLinear/DequantizeLinear pairs; the nodes named in
--keep-fp32 are neither quantized nor turned into FP16.

The graph input and outputs stay FP32 in both. The last line printed is a JSON record of how the
file was made. The calibration file is a .npz with one array, keyed by the graph input name,
of shape (frames, ...)."""
import argparse
import json
import re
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


def absmax(stat) -> float:
    return float(stat.absmax) if hasattr(stat, "absmax") else float(np.max(np.abs(stat)))


def measure(onnx_in: str, calibration_npz: str, nodes: list[str]) -> dict:
    """{node: largest absolute value over its inputs and outputs on the calibration frames}.
    AutoCast only logs these numbers, so the FP32 model is run once more to record them."""
    if not nodes:
        return {}
    from modelopt.onnx.autocast.referencerunner import ReferenceRunner
    model = onnx.load(onnx_in)
    stats = ReferenceRunner(model, PROVIDERS).run(calibration_npz)
    by_name = {node.name: node for node in model.graph.node}
    return {name: max(absmax(stats[t]) for t in (*by_name[name].input, *by_name[name].output) if t in stats)
            for name in nodes}


def make_fp16(onnx_in: str, calibration_npz: str, onnx_out: str) -> dict:
    """Writes the FP16 model: AutoCast runs the FP32 model on the calibration frames, keeps in
    FP32 every node whose inputs or outputs exceed DATA_MAX there, and turns the rest into FP16.
    Returns the record, with the kept nodes and their measured largest values."""
    from modelopt.onnx.autocast.convert import convert_to_mixed_precision
    model = convert_to_mixed_precision(onnx_in, low_precision_type="fp16", data_max=DATA_MAX,
                                       init_max=INIT_MAX, keep_io_types=True,
                                       calibration_data=calibration_npz, providers=PROVIDERS)
    onnx.save(model, onnx_out)
    kept = fp32_nodes(model)
    return {"tool": "modelopt.autocast", "tool_version": modelopt.__version__,
            "settings": {"low_precision_type": "fp16", "data_max": DATA_MAX, "init_max": INIT_MAX,
                         "keep_io_types": True, "providers": PROVIDERS},
            "fp32_nodes": kept, "measured": measure(onnx_in, calibration_npz, kept)}


def make_int8(onnx_in: str, calibration_npz: str, onnx_out: str, keep_fp32: list[str]) -> dict:
    """Writes the INT8 model: entropy calibration on the calibration frames sets the INT8 scales,
    and every quantizable node except those in keep_fp32 reads INT8-quantized inputs and weights
    through QuantizeLinear/DequantizeLinear pairs. What is not quantized runs in FP16, except the
    keep_fp32 nodes, which stay FP32. Returns the record.

    quantize() is told to leave the rest in FP32, and the FP16 conversion is done here: quantize()'s
    own FP16 step can protect only whole op types, and would turn the keep_fp32 nodes into FP16."""
    from modelopt.onnx.autocast.convert import convert_to_f16
    from modelopt.onnx.quantization import quantize
    with np.load(calibration_npz) as frames:
        data = {name: frames[name] for name in frames.files}
    with tempfile.TemporaryDirectory() as tmp:
        quantized = Path(tmp) / "quantized.onnx"
        quantize(onnx_in, quantize_mode="int8", calibration_data=data, calibration_method="entropy",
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
