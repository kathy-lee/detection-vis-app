import numpy as np
import pytest

from radar_detector.errors import BackendError, BundleError
from radar_detector.pipeline import Pipeline
from radar_detector.temporal.contract import contract_from
from radar_detector.temporal.window_store import HostStore, SingleStore
from tests.window_model import INPUT_SHAPE, frame, identity_run, make_module

W4 = dict(window=4, stride=2, covers="all", combine="mean", fill="none")


def pipeline(block=W4, module=None, run=identity_run):
    return Pipeline(module or make_module(), {}, {}, contract_from(block), HostStore(INPUT_SHAPE, 2), run)


def feed(p, ids, seqs=None):
    out = []
    for i, k in enumerate(ids):
        out += p.detect(frame(k), frame_id=k, seq=None if seqs is None else seqs[i])
    return out


def test_each_result_holds_its_own_frame():
    p = pipeline()
    results = feed(p, range(10)) + p.flush()
    assert all((r.maps["m"] == r.frame_id).all() for r in results)
    assert [r.frame_id for r in results] == list(range(10))


def test_incomplete_window_returns_nothing():
    p = pipeline()
    assert [p.detect(frame(k), frame_id=k) for k in range(3)] == [[], [], []]
    assert p.flush() == []


def test_short_recording_does_not_leak():
    p = pipeline()
    feed(p, range(3))
    p.flush()
    results = feed(p, range(100, 104)) + p.flush()
    assert results and all(r.frame_id >= 100 for r in results)
    assert all((r.maps["m"] == r.frame_id).all() for r in results)


def test_result_fields():
    p = pipeline()
    results = {r.frame_id: r for r in feed(p, range(10))}
    r = results[2]
    assert r.source_frame_ids == list(range(6))
    assert (r.n_predictions, r.delay_frames, r.partial) == (2, 3, False)


def test_gap_flushes_partial_and_restarts():
    p = pipeline()
    feed(p, range(6), seqs=list(range(6)))
    after_gap = p.detect(frame(20), frame_id=20, seq=20)
    assert [(r.frame_id, r.partial) for r in after_gap] == [(4, True), (5, True)]
    results = feed(p, range(21, 26), seqs=list(range(21, 26)))
    assert all(min(r.source_frame_ids) >= 20 for r in results)


def test_flush_after_a_broken_stream_is_partial():
    p = pipeline()
    feed(p, range(6))
    p.break_stream()
    assert [(r.frame_id, r.partial) for r in p.flush()] == [(4, True), (5, True)]


def test_flush_at_the_end_is_not_partial():
    p = pipeline()
    feed(p, range(6))
    assert [(r.frame_id, r.partial) for r in p.flush()] == [(4, False), (5, False)]


def test_gap_in_a_window_is_logged(caplog):
    # timestamps in milliseconds look like a gap at every frame, so the window never fills
    p = pipeline(block={**W4, "frame_period_s": 0.1})
    assert [p.detect(frame(k), frame_id=k, timestamp=100.0 * k) for k in range(4)] == [[]] * 4
    messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(messages) == 3 and "frame 1 " in messages[0] and "timestamp 100.0 s" in messages[0]


def test_gap_between_single_frames_is_not_logged(caplog):
    p = Pipeline(make_module(), {}, {}, contract_from(None), SingleStore(INPUT_SHAPE), identity_run)
    assert len(feed(p, [0, 1], seqs=[0, 5])) == 2
    assert not caplog.records


def test_reset_drops_pending():
    p = pipeline()
    feed(p, range(6))
    p.reset()
    assert p.flush() == []


def test_last_call_without_inference():
    p = pipeline()
    p.detect(frame(0), frame_id=0)
    assert p.last_call.inference_s == 0 and p.last_call.preprocess_s > 0


def test_last_call_with_inference():
    p = pipeline()
    feed(p, range(4))
    assert p.last_call.inference_s > 0


def test_preprocess_runs_once_per_frame():
    module = make_module()
    p = pipeline(module=module)
    feed(p, range(10))
    assert module.preprocess_calls == 10


def test_non_finite_output_refused():
    def overflowing_run(x):
        return {"output": np.full(INPUT_SHAPE, np.nan, np.float32)}
    p = pipeline(run=overflowing_run)
    with pytest.raises(BackendError, match="non-finite"):
        feed(p, range(4))


def test_nms_without_merge_refused():
    module = make_module()
    module.OUTPUT_KIND = "detections"
    with pytest.raises(BundleError, match="merge_detections"):
        pipeline(block={**W4, "combine": "nms"}, module=module)


def test_map_combine_on_detection_module_refused():
    module = make_module()
    module.OUTPUT_KIND = "detections"
    with pytest.raises(BundleError, match="mean"):
        pipeline(module=module)


def test_window_model_needs_window_axis():
    module = make_module()
    module.WINDOW_AXIS = None
    with pytest.raises(BundleError, match="window"):
        pipeline(module=module)


def test_flush_ends_with_reset():
    p = pipeline()
    feed(p, range(10))
    p.flush()
    assert p.flush() == []
    assert feed(p, range(100, 103)) == []
