"""Small ONNX models built in the tests, so the backend and the Detector can be tested
without an exported network."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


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


def radial_shaped_model(path, seed=0):
    """input (1, 32, 512, 256) -> detection (1, 3, 128, 224) and segmentation (1, 1, 256, 224):
    a Conv with range stride 4 then a crop for the detection map, a 1x1 Conv, 2x2 average pool and crop for
    the segmentation map. Weights are small so the scores stay mostly below the thresholds."""
    rng = np.random.default_rng(seed)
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
