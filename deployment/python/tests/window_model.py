"""A fake window model, so the temporal path can be tested without a real network.

Frames are (2, 2) float32; the network input is (1, 1, 4, 2, 2) with the window on axis 2,
and the network returns its input. Frame k filled with the value k therefore gives back k at
every position it occupies, so each result shows which frame it came from."""
import hashlib
import json
import types

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

FRAME_SHAPE, INPUT_SHAPE = (2, 2), (1, 1, 4, 2, 2)


def make_module():
    """A fresh module object, so each test counts its own preprocess calls."""
    module = types.SimpleNamespace(OUTPUT_KIND="maps", WINDOW_AXIS=2, preprocess_calls=0)

    def preprocess(frame, constants, out):
        module.preprocess_calls += 1
        out[0, 0] = frame
        return out

    module.validate = lambda bundle: None
    module.network_input_shape = lambda preprocessing: INPUT_SHAPE
    module.preprocess = preprocess
    module.frame_outputs = lambda outputs, position: {"m": outputs["output"][0, 0, position]}
    module.postprocess = lambda outputs, constants: ([], {"m": outputs["m"]}, None)
    return module


def identity_run(x):
    return {"output": np.array(x, copy=True)}


def frame(k):
    return np.full(FRAME_SHAPE, float(k), np.float32)


def identity_bundle(tmp_path, temporal):
    """A bundle whose model.onnx returns its input plus 0, for network "Window" on "Test"."""
    from tests.test_bundle import minimal_bundle_json
    graph = helper.make_graph(
        [helper.make_node("Add", ["input", "zero"], ["output"])], "identity",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, list(INPUT_SHAPE))],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, list(INPUT_SHAPE))],
        [numpy_helper.from_array(np.zeros(1, np.float32), "zero")])
    path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    data = minimal_bundle_json(hashlib.sha256(path.read_bytes()).hexdigest())
    data.update(network="Window", dataset="Test", temporal=temporal,
                input={"shape": list(FRAME_SHAPE), "dtype": "float32", "layout": "x,y"})
    (tmp_path / "bundle.json").write_text(json.dumps(data))
    return tmp_path
