"""Small ONNX models for the conversion tests: conv1 -> relu -> conv2, 16 channels, so ModelOpt
quantizes the convolutions instead of skipping them as too narrow."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

CHANNELS = 16
INPUT_SHAPE = (1, CHANNELS, 8, 8)


def make_two_conv(path, conv2_weight: float = 0.01) -> None:
    """Constant weights keep the activations predictable: for inputs in [0, 1), conv1's outputs
    stay below about 7, and conv2's reach about 520 * conv2_weight."""
    w1 = np.full((CHANNELS, CHANNELS, 3, 3), 0.05, np.float32)
    w2 = np.full((CHANNELS, CHANNELS, 3, 3), conv2_weight, np.float32)
    nodes = [
        helper.make_node("Conv", ["input", "w1"], ["a"], name="conv1", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["a"], ["b"], name="relu"),
        helper.make_node("Conv", ["b", "w2"], ["output"], name="conv2", pads=[1, 1, 1, 1]),
    ]
    graph = helper.make_graph(
        nodes, "two_conv",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, INPUT_SHAPE)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, INPUT_SHAPE)],
        [numpy_helper.from_array(w1, "w1"), numpy_helper.from_array(w2, "w2")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def make_shape_branch(path) -> None:
    """conv1 -> reshape to its own (computed) shape -> If(last axis has size 1: Squeeze it, else Identity)
    -> relu -> conv2: the pattern PyTorch exports for x.squeeze(-1) when it cannot tell the axis
    size, which ModelOpt's FP16 conversion cannot handle. The reshape to a computed shape hides
    the size from shape inference, as T-RODNet's computed reshapes do; only folding the shape
    computation reveals it. Here the axis has size 8, so the If always takes Identity."""
    w1 = np.full((CHANNELS, CHANNELS, 3, 3), 0.05, np.float32)
    w2 = np.full((CHANNELS, CHANNELS, 3, 3), 0.01, np.float32)
    then_branch = helper.make_graph(
        [helper.make_node("Constant", [], ["axes"], value=numpy_helper.from_array(np.array([-1], np.int64))),
         helper.make_node("Squeeze", ["r", "axes"], ["squeezed"])],
        "then", [], [helper.make_tensor_value_info("squeezed", TensorProto.FLOAT, None)])
    else_branch = helper.make_graph(
        [helper.make_node("Identity", ["r"], ["kept"])],
        "else", [], [helper.make_tensor_value_info("kept", TensorProto.FLOAT, None)])
    nodes = [
        helper.make_node("Conv", ["input", "w1"], ["a"], name="conv1", pads=[1, 1, 1, 1]),
        helper.make_node("Shape", ["a"], ["a_shape"], name="a_shape"),
        # shape inference does not carry values through Max, as it does not through T-RODNet's chains
        helper.make_node("Max", ["a_shape", "a_shape"], ["target"], name="max"),
        helper.make_node("Reshape", ["a", "target"], ["r"], name="reshape"),
        helper.make_node("Shape", ["r"], ["shape"], name="shape"),
        helper.make_node("Gather", ["shape", "last"], ["size"], name="gather", axis=0),
        helper.make_node("Equal", ["size", "one"], ["is_one"], name="equal"),
        helper.make_node("If", ["is_one"], ["c"], name="if", then_branch=then_branch, else_branch=else_branch),
        helper.make_node("Relu", ["c"], ["b"], name="relu"),
        helper.make_node("Conv", ["b", "w2"], ["output"], name="conv2", pads=[1, 1, 1, 1]),
    ]
    graph = helper.make_graph(
        nodes, "shape_branch",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, INPUT_SHAPE)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, INPUT_SHAPE)],
        [numpy_helper.from_array(w1, "w1"), numpy_helper.from_array(w2, "w2"),
         numpy_helper.from_array(np.array(-1, np.int64), "last"), numpy_helper.from_array(np.array(1, np.int64), "one")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def write_calibration(path, frames: int = 16, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    np.savez(path, input=rng.random((frames, *INPUT_SHAPE[1:]), dtype=np.float32))
