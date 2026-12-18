import hashlib
import json

import numpy as np
import pytest

from radar_detector import Detector, DetectionResult
from radar_detector.errors import BackendError, InputError
from tests.helpers import radial_shaped_model
from tests.test_bundle import minimal_bundle_json
from tests.test_radial_postprocess import CONSTANTS


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    return radial_bundle(tmp_path_factory.mktemp("bundle"))


def radial_bundle(folder):
    """A bundle around radial_shaped_model, with only model.onnx."""
    onnx_path = radial_shaped_model(folder / "model.onnx")
    data = minimal_bundle_json(hashlib.sha256(onnx_path.read_bytes()).hexdigest())
    data["preprocessing"] = {"in_graph": [], "input_mean": [0.0] * 32, "input_std": [1e4] * 32}
    data["postprocessing"] = CONSTANTS
    (folder / "bundle.json").write_text(json.dumps(data))
    return folder


@pytest.fixture(scope="module")
def detector(bundle_dir):
    return Detector(bundle_dir, warmup_frames=2)


def frame(seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((512, 256, 16)) * 3e4 + 1j * rng.standard_normal((512, 256, 16)) * 3e4
            ).astype(np.complex64)


@pytest.mark.gpu
def test_detect_returns_contract(detector):
    (result,) = detector.detect(frame(), frame_id="f7", timestamp=1.5, keep_candidates=True)
    assert isinstance(result, DetectionResult)
    assert result.frame_id == "f7" and result.timestamp == 1.5
    assert isinstance(result.detections, list) and result.maps["freespace"].shape == (256, 224)
    assert result.candidates is not None and result.candidates.shape[1] == 3
    t = result.stage_times
    assert t.preprocess_s > 0 and t.inference_s > 0 and t.postprocess_s > 0
    assert t.library_total_s == pytest.approx(t.preprocess_s + t.inference_s + t.postprocess_s)


@pytest.mark.gpu
def test_candidates_absent_by_default(detector):
    (result,) = detector.detect(frame(), frame_id=1)
    assert result.candidates is None


@pytest.mark.gpu
def test_wrong_shape_refused(detector):
    with pytest.raises(InputError, match="shape"):
        detector.detect(np.zeros((512, 256, 8), np.complex64), frame_id=1)


@pytest.mark.gpu
def test_wrong_dtype_refused(detector):
    with pytest.raises(InputError, match="dtype"):
        detector.detect(np.zeros((512, 256, 16), np.complex128), frame_id=1)


@pytest.mark.gpu
def test_nan_refused(detector):
    bad = frame()
    bad[3, 4, 5] = np.nan
    with pytest.raises(InputError, match="NaN"):
        detector.detect(bad, frame_id=1)


@pytest.mark.gpu
def test_results_do_not_alias(detector):
    (first,) = detector.detect(frame(0), frame_id=1)
    kept = first.maps["freespace"].copy()
    detector.detect(frame(1), frame_id=2)
    np.testing.assert_array_equal(first.maps["freespace"], kept)


@pytest.mark.gpu
def test_non_finite_network_output_refused(bundle_dir, monkeypatch):
    detector = Detector(bundle_dir, warmup_frames=0)
    real_run = detector._backend.run

    def overflowing_run(inputs, outputs_on="host"):
        outputs = real_run(inputs, outputs_on)
        outputs["detection"][0, 0, 5, 5] = np.nan
        return outputs

    monkeypatch.setattr(detector._backend, "run", overflowing_run)
    with pytest.raises(BackendError, match="non-finite"):
        detector.detect(frame(), frame_id=1)


def test_foreign_bundle_refused_before_the_backend(tmp_path, monkeypatch):
    from radar_detector.backends import onnx_backend
    from radar_detector.errors import BundleError

    onnx_path = radial_shaped_model(tmp_path / "model.onnx")
    data = minimal_bundle_json(hashlib.sha256(onnx_path.read_bytes()).hexdigest())
    data["preprocessing"] = {"in_graph": [], "input_mean": [0.0] * 32, "input_std": [1.0] * 32}
    data["postprocessing"] = {}  # thresholds missing
    (tmp_path / "bundle.json").write_text(json.dumps(data))

    def no_backend(*args, **kwargs):
        raise AssertionError("the backend must not be created for an invalid bundle")

    monkeypatch.setattr(onnx_backend, "OnnxBackend", no_backend)
    with pytest.raises(BundleError, match="score_threshold"):
        Detector(tmp_path)


def test_unknown_backend_refused(bundle_dir):
    with pytest.raises(BackendError, match="tensorrt"):
        Detector(bundle_dir, backend="tpu")


def test_int8_refused_on_onnx(bundle_dir):
    with pytest.raises(BackendError, match="int8") as e:
        Detector(bundle_dir, backend="onnx", precision="int8", warmup_frames=0)
    assert "fp16" in str(e.value)


def test_fp16_without_file_names_make_precision_models(bundle_dir):
    with pytest.raises(BackendError, match="tools.make_precision_models"):
        Detector(bundle_dir, precision="fp16", warmup_frames=0)


def test_conv_algo_search_refused_on_tensorrt(bundle_dir):
    with pytest.raises(BackendError, match="conv_algo_search"):
        Detector(bundle_dir, backend="tensorrt", conv_algo_search="DEFAULT", warmup_frames=0)


@pytest.mark.gpu
def test_detector_runs_layout_in_graph_bundle(bundle_dir, tmp_path):
    folder = tmp_path / "in_graph"
    folder.mkdir()
    onnx_path = radial_shaped_model(folder / "model.onnx", input_transform=([0.0] * 32, [1e4] * 32))
    data = minimal_bundle_json(hashlib.sha256(onnx_path.read_bytes()).hexdigest())
    data["preprocessing"] = {"in_graph": ["layout", "normalize"]}
    data["postprocessing"] = CONSTANTS
    (folder / "bundle.json").write_text(json.dumps(data))
    (in_graph,) = Detector(folder, warmup_frames=0).detect(frame(), frame_id=1, keep_candidates=True)
    (numpy_side,) = Detector(bundle_dir, warmup_frames=0).detect(frame(), frame_id=1, keep_candidates=True)
    np.testing.assert_allclose(in_graph.candidates, numpy_side.candidates, atol=1e-4)
    np.testing.assert_array_equal(in_graph.maps["freespace"], numpy_side.maps["freespace"])


@pytest.mark.gpu
def test_detector_on_tensorrt_matches_onnx(bundle_dir, tmp_path_factory):
    trt = Detector(bundle_dir, backend="tensorrt", warmup_frames=0)
    onnx = Detector(bundle_dir, backend="onnx", warmup_frames=0)
    (a,), (b,) = trt.detect(frame(), frame_id=1, keep_candidates=True), onnx.detect(frame(), frame_id=1,
                                                                                    keep_candidates=True)
    np.testing.assert_allclose(a.candidates, b.candidates, atol=1e-4)
    assert len(a.detections) == len(b.detections)
    np.testing.assert_array_equal(a.maps["freespace"], b.maps["freespace"])
    assert trt.backend_options["tf32"] is False and trt.backend_name == "tensorrt"


@pytest.mark.gpu
def test_load_seconds_recorded(detector):
    assert detector.load_seconds > 0 and detector.precision == "fp32" and detector.backend_name == "onnx"


@pytest.mark.gpu
def test_backend_options_reported(detector, bundle_dir):
    assert detector.backend_options["cudnn_conv_algo_search"] == "DEFAULT"
    overridden = Detector(bundle_dir, warmup_frames=0, conv_algo_search="HEURISTIC")
    assert overridden.backend_options["cudnn_conv_algo_search"] == "HEURISTIC"


W4 = dict(window=4, stride=2, covers="all", combine="mean", fill="none")


@pytest.fixture
def window_module(monkeypatch):
    from radar_detector import detector as detector_module
    from tests.window_model import make_module
    module = make_module()
    monkeypatch.setattr(detector_module, "module_for", lambda network, dataset: module)
    return module


def window_feed(detector, ids):
    from tests.window_model import frame as window_frame
    out = []
    for k in ids:
        out += detector.detect(window_frame(k), frame_id=k)
    return out


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["onnx", "tensorrt"])
@pytest.mark.parametrize("store", ["host", "device"])
def test_window_model_end_to_end(tmp_path, window_module, backend, store):
    from tests.window_model import identity_bundle
    detector = Detector(identity_bundle(tmp_path, W4), backend=backend, window_store=store, warmup_frames=0)
    results = window_feed(detector, range(10)) + detector.flush()
    assert [r.frame_id for r in results] == list(range(10))
    assert all((r.maps["m"] == r.frame_id).all() for r in results)


@pytest.mark.gpu
def test_single_frame_bundle_returns_one_result(detector):
    (result,) = detector.detect(frame(), frame_id="f7", seq=1)
    assert (result.source_frame_ids, result.delay_frames, result.n_predictions, result.partial) == (["f7"], 0, 1, False)


@pytest.mark.gpu
def test_warmup_leaves_nothing(tmp_path, window_module):
    from tests.window_model import identity_bundle
    detector = Detector(identity_bundle(tmp_path, W4), warmup_frames=2)
    results = window_feed(detector, range(4)) + detector.flush()
    assert [r.frame_id for r in results] == [0, 1, 2, 3]


@pytest.mark.gpu
def test_rejected_frame_breaks_the_window(tmp_path, window_module):
    from tests.window_model import frame as window_frame
    from tests.window_model import identity_bundle
    detector = Detector(identity_bundle(tmp_path, W4), warmup_frames=0)
    results = window_feed(detector, range(6))
    bad = window_frame(6)
    bad[0, 0] = np.nan
    with pytest.raises(InputError):
        detector.detect(bad, frame_id=6)
    after = window_feed(detector, range(7, 11))
    assert [(r.frame_id, r.partial) for r in after[:2]] == [(4, True), (5, True)]
    for r in results + after:
        assert all(s <= 5 for s in r.source_frame_ids) or all(s >= 7 for s in r.source_frame_ids)


class IdentityBackend:
    """Stands in for OnnxBackend without a GPU: returns its input, or raises `error` if set."""
    options, input_names = {}, ["input"]

    def __init__(self, *args):
        self.error = None

    def run(self, inputs):
        from tests.window_model import identity_run
        if self.error is not None:
            raise self.error
        return identity_run(inputs["input"])


@pytest.fixture
def identity_detector(tmp_path, window_module, monkeypatch):
    from radar_detector.backends import onnx_backend
    from tests.window_model import identity_bundle
    monkeypatch.setattr(onnx_backend, "OnnxBackend", IdentityBackend)
    return lambda: Detector(identity_bundle(tmp_path, W4), warmup_frames=0)


def fail_inference(detector, error):
    """Frames 0-5 succeed; the call on the window ending at frame 7 raises."""
    results = window_feed(detector, range(7))
    detector._backend.error = error
    with pytest.raises(type(error)):
        window_feed(detector, [7])
    detector._backend.error = None
    return results


@pytest.mark.parametrize("error", [BackendError("run failed"), RuntimeError("unexpected")])
def test_failed_inference_breaks_the_window(identity_detector, error):
    detector = identity_detector()
    fail_inference(detector, error)
    after = window_feed(detector, range(8, 14))
    assert [(r.frame_id, r.partial) for r in after[:2]] == [(4, True), (5, True)]
    assert all(min(r.source_frame_ids) >= 8 for r in after[2:])
    assert all((r.maps["m"] == r.frame_id).all() for r in after)


@pytest.mark.parametrize("error", [BackendError("run failed"), RuntimeError("unexpected")])
def test_flush_after_failed_inference_is_partial(identity_detector, error):
    detector = identity_detector()
    fail_inference(detector, error)
    assert [(r.frame_id, r.partial) for r in detector.flush()] == [(4, True), (5, True)]


def test_unexpected_preprocessing_error_keeps_frames_and_results_together(identity_detector, window_module,
                                                                          monkeypatch):
    detector = identity_detector()
    window_feed(detector, range(5))

    def failing_preprocess(frame, constants, out):
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(window_module, "preprocess", failing_preprocess)
        with pytest.raises(MemoryError):
            window_feed(detector, [5])
    results = window_feed(detector, range(6, 14)) + detector.flush()
    assert [r.frame_id for r in results if r.frame_id >= 6] == list(range(6, 14))
    assert all((r.maps["m"] == r.frame_id).all() for r in results)


def test_deleting_the_detector_frees_the_backend_at_once(identity_detector):
    import gc
    import weakref
    detector = identity_detector()
    backend = weakref.ref(detector._backend)
    gc.disable()  # a reference cycle would keep the model in GPU memory until a collection
    try:
        del detector
        assert backend() is None
    finally:
        gc.enable()


@pytest.mark.gpu
def test_frame_check_counts_as_preprocessing(bundle_dir, monkeypatch):
    # the check scans the whole frame for NaN; leaving it out of the time would flatter the library
    import time
    detector = Detector(bundle_dir, warmup_frames=0)
    real_check = detector._check

    def slow_check(frame):
        time.sleep(0.05)
        real_check(frame)

    monkeypatch.setattr(detector, "_check", slow_check)
    (result,) = detector.detect(frame(), frame_id=1)
    assert result.stage_times.preprocess_s >= 0.05 and detector.last_call.preprocess_s >= 0.05


def test_unknown_window_store_refused(bundle_dir):
    with pytest.raises(BackendError, match="window_store"):
        Detector(bundle_dir, window_store="disk", warmup_frames=0)
