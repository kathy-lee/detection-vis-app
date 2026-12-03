import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto

from modelopt_convert import make_fp16, make_int8, reference_absmax
from tiny_models import make_two_conv, write_calibration

HERE = Path(__file__).resolve().parent
RECORD_KEYS = {"tool", "tool_version", "settings", "fp32_nodes", "measured"}


@pytest.fixture
def calibration(tmp_path):
    path = tmp_path / "calibration.npz"
    write_calibration(path)
    return path


def initializer_types(model):
    return {init.name: init.data_type for init in model.graph.initializer}


def io_types(model):
    return [v.type.tensor_type.elem_type for v in (*model.graph.input, *model.graph.output)]


def conv_weight_type(model, conv_name):
    """The element type of the weight the named Conv finally reads, following Cast and
    DequantizeLinear back to an initializer."""
    producers = {out: node for node in model.graph.node for out in node.output}
    inits = initializer_types(model)
    (conv,) = [n for n in model.graph.node if n.name == conv_name]
    tensor = conv.input[1]
    while tensor not in inits:
        tensor = producers[tensor].input[0]
    return inits[tensor]


def test_fp16_model_types(tmp_path, calibration):
    make_two_conv(tmp_path / "in.onnx")
    record = make_fp16(str(tmp_path / "in.onnx"), str(calibration), str(tmp_path / "out.onnx"))
    out = onnx.load(tmp_path / "out.onnx")
    assert io_types(out) == [TensorProto.FLOAT, TensorProto.FLOAT]
    assert conv_weight_type(out, "conv1") == TensorProto.FLOAT16
    assert conv_weight_type(out, "conv2") == TensorProto.FLOAT16
    assert record["fp32_nodes"] == [] and record["measured"] == {}
    assert record["settings"]["data_max"] == 512


def test_fp16_keeps_large_node_fp32(tmp_path, calibration):
    make_two_conv(tmp_path / "in.onnx", conv2_weight=10.0)
    record = make_fp16(str(tmp_path / "in.onnx"), str(calibration), str(tmp_path / "out.onnx"))
    out = onnx.load(tmp_path / "out.onnx")
    assert record["fp32_nodes"] == ["conv2"]
    assert record["measured"]["conv2"] > 512
    assert conv_weight_type(out, "conv2") == TensorProto.FLOAT
    assert conv_weight_type(out, "conv1") == TensorProto.FLOAT16


def test_reference_absmax_covers_every_float_tensor(tmp_path, calibration):
    make_two_conv(tmp_path / "in.onnx", conv2_weight=10.0)
    stats = reference_absmax(str(tmp_path / "in.onnx"), str(calibration))
    with np.load(calibration) as frames:
        assert stats["input"] == pytest.approx(float(np.abs(frames["input"]).max()))
    assert set(stats) == {"input", "a", "b", "output"}
    assert stats["a"] < 10 and stats["output"] > 512


def test_int8_has_qdq_and_excludes(tmp_path, calibration):
    make_two_conv(tmp_path / "in.onnx", conv2_weight=10.0)
    record = make_int8(str(tmp_path / "in.onnx"), str(calibration), str(tmp_path / "out.onnx"),
                       keep_fp32=["conv2"])
    out = onnx.load(tmp_path / "out.onnx")
    ops = [n.op_type for n in out.graph.node]
    assert "QuantizeLinear" in ops
    producers = {o: n.op_type for n in out.graph.node for o in n.output}
    (conv2,) = [n for n in out.graph.node if n.name == "conv2"]
    assert "DequantizeLinear" not in {producers.get(t) for t in conv2.input}
    assert io_types(out) == [TensorProto.FLOAT, TensorProto.FLOAT]
    assert record["fp32_nodes"] == ["conv2"]


def test_int8_keeps_excluded_node_fp32(tmp_path, calibration):
    make_two_conv(tmp_path / "in.onnx", conv2_weight=10.0)
    make_int8(str(tmp_path / "in.onnx"), str(calibration), str(tmp_path / "out.onnx"),
              keep_fp32=["conv2"])
    assert conv_weight_type(onnx.load(tmp_path / "out.onnx"), "conv2") == TensorProto.FLOAT


@pytest.mark.parametrize("precision", ["fp16", "int8"])
def test_input_model_left_untouched(tmp_path, calibration, precision):
    # the input is the bundle's model.onnx, whose checksum bundle.json holds
    make_two_conv(tmp_path / "in.onnx")
    before = (tmp_path / "in.onnx").read_bytes()
    if precision == "fp16":
        make_fp16(str(tmp_path / "in.onnx"), str(calibration), str(tmp_path / "out.onnx"))
    else:
        make_int8(str(tmp_path / "in.onnx"), str(calibration), str(tmp_path / "out.onnx"), keep_fp32=[])
    assert (tmp_path / "in.onnx").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["calibration.npz", "in.onnx", "out.onnx"]


def test_cli_prints_record(tmp_path, calibration):
    make_two_conv(tmp_path / "in.onnx")
    result = subprocess.run(
        [sys.executable, str(HERE / "modelopt_convert.py"), "fp16", "--onnx", str(tmp_path / "in.onnx"),
         "--calibration", str(calibration), "--out", str(tmp_path / "out.onnx")],
        capture_output=True, text=True, check=True)
    record = json.loads(result.stdout.strip().splitlines()[-1])
    assert set(record) == RECORD_KEYS
