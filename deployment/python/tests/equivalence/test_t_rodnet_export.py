"""The exported T-RODNet against the PyTorch network on real CRUW windows (repo .venv; GPU and
dataset)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

INPUT_SHAPE = (1, 2, 16, 128, 128)


def window(sequence, start):
    """16 consecutive frames, chirp 0, as network input."""
    folder = Path(os.environ["DATASET_ROOTDIR"]) / "CRUW" / "TRAIN_RAD_H" / sequence / "RADAR_RA_H"
    frames = [np.load(folder / f"{k:06d}_0000.npy") for k in range(start, start + 16)]
    return np.ascontiguousarray(np.stack(frames).transpose(3, 0, 1, 2)[None], np.float32)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """(PyTorch network, ONNX backend), both FP32 on the GPU."""
    import torch  # loads CUDA and cuDNN before ONNX Runtime looks for them
    from radar_detector.backends.onnx_backend import OnnxBackend
    from tools.env import repo_env

    env = repo_env()
    for key in ("DATASET_ROOTDIR", "MODEL_ROOTDIR"):
        os.environ.setdefault(key, env[key])
    os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost/postgres")

    from detection_vis_backend.train.inference_cost import find_checkpoint
    from tools.exporters.export_t_rodnet_cruw import RUN, build_network, export_onnx

    run_dir = Path(env["MODEL_ROOTDIR"]) / RUN
    if not run_dir.is_dir():
        pytest.skip(f"{RUN} not on this machine")
    info = json.loads((run_dir / "train_info.txt").read_text())
    net, _ = build_network(info["model_config"], find_checkpoint(str(run_dir), 99))
    path = tmp_path_factory.mktemp("t_rodnet") / "model.onnx"
    export_onnx(net, path)
    # compare true FP32 on both sides: PyTorch's cuDNN convolutions default to TF32 on Ampere
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return net.cuda(), OnnxBackend(path, "fp32", INPUT_SHAPE)


@pytest.mark.gpu
@pytest.mark.dataset
@pytest.mark.parametrize("sequence, start", [("2019_04_09_BMS1001", 0), ("2019_05_23_PM1S013", 400),
                                             ("2019_09_29_ONRD005", 1600)])
def test_onnx_equals_pytorch(exported, sequence, start):
    import torch
    net, backend = exported
    x = window(sequence, start)
    with torch.no_grad():
        expected = net(torch.from_numpy(x).cuda()).cpu().numpy()
    out = backend.run({"input": x})["confmaps"]
    assert out.shape == (1, 3, 16, 128, 128)
    np.testing.assert_allclose(out, expected, atol=1e-3)


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """(PyTorch network on the GPU, eval bundle folder, stream bundle folder), exported without
    the reference evaluation."""
    import torch
    from tools.env import repo_env
    from tools.exporters.export_t_rodnet_cruw import RUN, build_network, export_bundles

    env = repo_env()
    for key in ("DATASET_ROOTDIR", "MODEL_ROOTDIR"):
        os.environ.setdefault(key, env[key])
    os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost/postgres")
    from detection_vis_backend.train.inference_cost import find_checkpoint

    run_dir = Path(env["MODEL_ROOTDIR"]) / RUN
    if not run_dir.is_dir():
        pytest.skip(f"{RUN} not on this machine")
    eval_dir, stream_dir = export_bundles(run_dir, 99, tmp_path_factory.mktemp("bundles"), reference=False)
    info = json.loads((run_dir / "train_info.txt").read_text())
    net, _ = build_network(info["model_config"], find_checkpoint(str(run_dir), 99))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return net.cuda(), eval_dir, stream_dir


@pytest.mark.gpu
@pytest.mark.dataset
def test_both_bundles_load(bundles):
    from radar_detector.bundle import load_bundle
    _, eval_dir, stream_dir = bundles
    assert eval_dir.name.endswith("_eval") and stream_dir.name.endswith("_stream")
    ev, st = load_bundle(eval_dir), load_bundle(stream_dir)
    assert (ev.network, ev.dataset) == (st.network, st.dataset) == ("T_RODNet", "CRUW")
    assert (ev.temporal.stride, ev.temporal.covers, ev.temporal.combine) == (8, tuple(range(16)), "mean")
    assert (st.temporal.stride, st.temporal.covers) == (1, (15,))
    assert ev.temporal.frame_period_s == st.temporal.frame_period_s == pytest.approx(1 / 30)
    assert ev.raw["files"]["model.onnx"] == st.raw["files"]["model.onnx"]
    for b in (ev, st):
        assert b.provenance["reference_accuracy"] is None
        assert b.provenance["published_accuracy"] == {"metrics": {"AP": 83.27, "AR": 86.98},
                                                      "source": "T-RODNet paper, Table I", "reproduced": True}


@pytest.mark.gpu
@pytest.mark.dataset
def test_grids_equal_the_app(bundles):
    from detection_vis_backend.datasets.utils import confmap2ra
    from radar_detector.bundle import load_bundle
    _, eval_dir, _ = bundles
    radar = json.loads((Path(os.environ["DATASET_ROOTDIR"]) / "CRUW" / "sensor_config_rod2021.json")
                       .read_text())["radar_cfg"]
    post = load_bundle(eval_dir).postprocessing
    np.testing.assert_allclose(post["range_grid_m"], confmap2ra(radar, name="range"), rtol=0, atol=1e-12)
    np.testing.assert_allclose(post["azimuth_grid_rad"], confmap2ra(radar, name="angle"), rtol=0, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.dataset
def test_calibration_avoids_test_sequences(bundles):
    import pandas as pd
    from tools.evaluations.paths import calibration_ids_path
    from tools.sources.cruw_source import TEST_SEQUENCES
    _, eval_dir, stream_dir = bundles
    rows = pd.read_csv(calibration_ids_path(eval_dir))
    assert list(rows.columns) == ["sequence", "start_frame"]
    assert len(rows) == 256 and rows["sequence"].nunique() == 36
    assert not set(rows["sequence"]) & set(TEST_SEQUENCES)
    assert calibration_ids_path(stream_dir).read_text() == calibration_ids_path(eval_dir).read_text()


@pytest.mark.gpu
@pytest.mark.dataset
@pytest.mark.parametrize("which", ["eval", "stream"])
def test_pytorch_and_onnx_agree_through_the_pipeline(bundles, which):
    from radar_detector import Detector
    from radar_detector.bundle import load_bundle
    from tools.exporters.export_t_rodnet_cruw import pytorch_pipeline
    from tools.sources.cruw_source import CruwSource

    net, eval_dir, stream_dir = bundles
    folder = eval_dir if which == "eval" else stream_dir
    pipeline = pytorch_pipeline(net, load_bundle(folder))
    detector = Detector(folder, warmup_frames=1)
    expected, got = [], []
    for frame in CruwSource("2019_04_09_BMS1001", limit=40):
        expected += pipeline.detect(frame.data, frame.frame_id, seq=frame.seq, keep_candidates=True)
        got += detector.detect(frame.data, frame.frame_id, seq=frame.seq, keep_candidates=True)
    expected += pipeline.flush(keep_candidates=True)
    got += detector.flush(keep_candidates=True)
    assert [r.frame_id for r in got] == [r.frame_id for r in expected]
    assert len(got) == (40 if which == "eval" else 25)
    assert [r.n_predictions for r in got] == [r.n_predictions for r in expected]
    for g, e in zip(got, expected):
        np.testing.assert_array_equal(g.candidates[:, :3], e.candidates[:, :3])
        np.testing.assert_allclose(g.candidates[:, 3], e.candidates[:, 3], atol=1e-3)
