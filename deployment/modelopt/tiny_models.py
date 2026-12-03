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


def write_calibration(path, frames: int = 16, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    np.savez(path, input=rng.random((frames, *INPUT_SHAPE[1:]), dtype=np.float32))
