"""Small ONNX models built in the tests, so the backend and the Detector can be tested
without an exported network.

tests/data/ holds a two-convolution model (tiny_fp32.onnx, input and output (1, 16, 8, 8)) and
its FP16 and INT8 versions, made once with deployment/modelopt/make_test_models.py so these tests
never need the ModelOpt environment."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

DATA = Path(__file__).resolve().parent / "data"
PRECISION_FILES = {"fp16": "model_fp16.onnx", "int8": "model_int8.onnx"}


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tiny_bundle(tmp_path, fp32_model, fp16_model=None, int8_model=None) -> Path:
    """A minimal valid bundle in tmp_path/bundle holding copies of the given models, each
    listed under files with its checksum and, for fp16 and int8, a precision record."""
    from tests.test_bundle import minimal_bundle_json
    folder = Path(tmp_path) / "bundle"
    folder.mkdir()
    shutil.copy(fp32_model, folder / "model.onnx")
    source = _sha256(folder / "model.onnx")
    data = minimal_bundle_json(source)
    for precision, model in (("fp16", fp16_model), ("int8", int8_model)):
        if model is None:
            continue
        name = PRECISION_FILES[precision]
        shutil.copy(model, folder / name)
        data["files"][name] = {"sha256": _sha256(folder / name)}
        data["precision"]["artifacts"][precision] = {
            "file": name, "source_sha256": source, "tool": "test", "tool_version": "0", "settings": {},
            "fp32_nodes": [], "measured": {}, "calibration_frames": 16, "date": "2026-12-03T12:00:00"}
    (folder / "bundle.json").write_text(json.dumps(data))
    return folder


def tiny_conv_model(path, seed=0):
    """input (1, 1, 8, 8) -> Conv 3x3, 2 channels, pad 1 -> outputs detection and
    segmentation (the same tensor through Identity). Returns (path, weight, bias)."""
    rng = np.random.default_rng(seed)
    weight = rng.standard_normal((2, 1, 3, 3)).astype(np.float32)
    bias = rng.standard_normal(2).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "w", "b"], ["y"], pads=[1, 1, 1, 1]),
         helper.make_node("Identity", ["y"], ["detection"]),
         helper.make_node("Identity", ["y"], ["segmentation"])],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 8, 8])],
        [helper.make_tensor_value_info("detection", TensorProto.FLOAT, [1, 2, 8, 8]),
         helper.make_tensor_value_info("segmentation", TensorProto.FLOAT, [1, 2, 8, 8])],
        [numpy_helper.from_array(weight, "w"), numpy_helper.from_array(bias, "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))
    return path, weight, bias


def radial_shaped_model(path, seed=0, input_transform=None):
    """input (1, 32, 512, 256) -> detection (1, 3, 128, 224) and segmentation (1, 1, 256, 224):
    a Conv with range stride 4 then a crop for the detection map, a 1x1 Conv, 2x2 average pool and crop for
    the segmentation map. Weights are small so the scores stay mostly below the thresholds.

    input_transform=(mean, std), 32 values each: the model instead takes the stored frame as a
    float32 view (1, 512, 256, 16, 2) and does the layout and (x - mean) / std itself."""
    rng = np.random.default_rng(seed)
    if input_transform is not None:
        transformed = radial_shaped_model(path, seed)
        model = onnx.load(str(transformed))
        mean, std = (np.asarray(v, np.float32).reshape(1, 32, 1, 1) for v in input_transform)
        prefix = [helper.make_node("Transpose", ["frame"], ["t"], perm=[0, 4, 3, 1, 2]),
                  helper.make_node("Reshape", ["t", "shape32"], ["laid_out"]),
                  helper.make_node("Sub", ["laid_out", "mean"], ["centred"]),
                  helper.make_node("Div", ["centred", "std"], ["input"])]
        graph = model.graph
        nodes = prefix + list(graph.node)
        initializers = list(graph.initializer) + [
            numpy_helper.from_array(np.array([1, 32, 512, 256], np.int64), "shape32"),
            numpy_helper.from_array(mean, "mean"), numpy_helper.from_array(std, "std")]
        new_graph = helper.make_graph(
            nodes, "radial_shaped_input_transform",
            [helper.make_tensor_value_info("frame", TensorProto.FLOAT, [1, 512, 256, 16, 2])],
            list(graph.output), initializers)
        onnx.save(helper.make_model(new_graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))
        return path
    w_det = (rng.standard_normal((3, 32, 4, 1)) * 0.01).astype(np.float32)
    w_seg = (rng.standard_normal((1, 32, 1, 1)) * 0.1).astype(np.float32)
    starts = numpy_helper.from_array(np.array([0, 0], np.int64), "starts")
    det_ends = numpy_helper.from_array(np.array([128, 224], np.int64), "det_ends")
    seg_ends = numpy_helper.from_array(np.array([256, 224], np.int64), "seg_ends")
    axes = numpy_helper.from_array(np.array([2, 3], np.int64), "axes")
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "w_det"], ["d"], strides=[4, 1]),
         helper.make_node("Slice", ["d", "starts", "det_ends", "axes"], ["detection"]),
         helper.make_node("Conv", ["input", "w_seg"], ["s1"]),
         helper.make_node("AveragePool", ["s1"], ["s2"], kernel_shape=[2, 1], strides=[2, 1]),
         helper.make_node("Slice", ["s2", "starts", "seg_ends", "axes"], ["segmentation"])],
        "radial_shaped",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 32, 512, 256])],
        [helper.make_tensor_value_info("detection", TensorProto.FLOAT, [1, 3, 128, 224]),
         helper.make_tensor_value_info("segmentation", TensorProto.FLOAT, [1, 1, 256, 224])],
        [numpy_helper.from_array(w_det, "w_det"), numpy_helper.from_array(w_seg, "w_seg"),
         starts, det_ends, seg_ends, axes])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))
    return path


def device_copy(x: np.ndarray):
    """A float32 array copied into new GPU memory, as a DeviceTensor; free it with free_device."""
    from cuda.bindings import runtime as cudart

    from radar_detector.backends.tensors import DeviceTensor
    x = np.ascontiguousarray(x, np.float32)
    err, pointer = cudart.cudaMalloc(x.nbytes)
    assert err == cudart.cudaError_t.cudaSuccess, err
    (err,) = cudart.cudaMemcpy(pointer, x.ctypes.data, x.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
    assert err == cudart.cudaError_t.cudaSuccess, err
    return DeviceTensor(pointer, x.shape)


def to_host(t) -> np.ndarray:
    """A DeviceTensor's contents as a new float32 array."""
    from cuda.bindings import runtime as cudart
    out = np.empty(t.shape, np.float32)
    (err,) = cudart.cudaMemcpy(out.ctypes.data, t.pointer, out.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
    assert err == cudart.cudaError_t.cudaSuccess, err
    return out


def free_device(t) -> None:
    from cuda.bindings import runtime as cudart
    cudart.cudaFree(t.pointer)


def conv2d_numpy(x, weight, bias):
    """Reference 3x3 convolution, padding 1, for one image (1, 1, H, W)."""
    _, _, h, w = x.shape
    padded = np.pad(x[0, 0], 1)
    out = np.empty((1, weight.shape[0], h, w), np.float64)
    for c in range(weight.shape[0]):
        for i in range(h):
            for j in range(w):
                out[0, c, i, j] = np.sum(padded[i:i + 3, j:j + 3] * weight[c, 0]) + bias[c]
    return out.astype(np.float32)
