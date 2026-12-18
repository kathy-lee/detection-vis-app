"""Export the pilot run (without the reference evaluation) and check the bundle against the
PyTorch network (repo .venv; GPU and dataset)."""
import os
from pathlib import Path

import numpy as np
import pytest

PILOT_RUN = "T_FFTRadNet_RADIal_Nov-24-2026_22:01:40"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    import torch  # loads CUDA and cuDNN before ONNX Runtime looks for them  # noqa: F401
    from tools.env import repo_env
    from tools.exporters.export_t_fftradnet_radial import export_bundle

    env = repo_env()
    for key in ("DATASET_ROOTDIR", "MODEL_ROOTDIR"):
        os.environ.setdefault(key, env[key])
    os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost/postgres")
    run_dir = Path(env["MODEL_ROOTDIR"]) / PILOT_RUN
    if not run_dir.is_dir():
        pytest.skip(f"{PILOT_RUN} not on this machine")
    out = tmp_path_factory.mktemp("bundle")
    return run_dir, export_bundle(run_dir, 131, out, reference=False)


@pytest.mark.gpu
@pytest.mark.dataset
def test_bundle_loads_and_records_provenance(exported):
    from radar_detector.bundle import load_bundle
    _, folder = exported
    bundle = load_bundle(folder)
    assert bundle.provenance["checkpoint"]["epoch"] == 131
    assert bundle.provenance["reference_accuracy"] is None


@pytest.mark.gpu
@pytest.mark.dataset
def test_ground_truth_follows_the_run_split(exported):
    import pandas as pd
    from tools.evaluations.paths import ground_truth_path
    run_dir, folder = exported
    assert not (folder / "evaluation").exists(), "evaluation data must stay out of the bundle"
    gt = np.load(ground_truth_path(folder), allow_pickle=True)
    ids = pd.read_csv(run_dir / "test_sample_ids.csv")["original sample id in the file"].tolist()
    assert len(gt["rd_files"]) == 1035 and gt["frame_index"].tolist() == ids
    assert gt["freespace"].shape == (1035, 256, 224)


@pytest.mark.gpu
@pytest.mark.dataset
def test_calibration_ids_written(exported):
    import pandas as pd
    from tools.evaluations.paths import calibration_ids_path, ground_truth_path
    _, folder = exported
    ids = pd.read_csv(calibration_ids_path(folder))["sample_id"].tolist()
    assert len(ids) == 256 and len(set(ids)) == 256
    test_ids = set(int(s) for s in np.load(ground_truth_path(folder), allow_pickle=True)["sample_ids"])
    assert not set(ids) & test_ids


def test_graph_input_transform_matches_numpy(tmp_path):
    """The exported layout + normalisation equals the library's NumPy preprocessing."""
    import onnxruntime
    import torch
    from radar_detector.networks.t_fftradnet import radial
    from tools.exporters.t_fftradnet_radial_transforms import with_input_transform

    rng = np.random.default_rng(0)
    mean = list(rng.standard_normal(32) * 100)
    std = list(rng.uniform(1e4, 4e4, 32))
    conv = torch.nn.Conv2d(32, 4, 3).eval()
    wrapped = with_input_transform(conv, {"input_mean": mean, "input_std": std}, layout=True).eval()
    with torch.no_grad():
        torch.onnx.export(wrapped, torch.zeros(1, 512, 256, 16, 2), str(tmp_path / "wrapped.onnx"), opset_version=17,
                          input_names=["input"])
        torch.onnx.export(conv, torch.zeros(1, 32, 512, 256), str(tmp_path / "bare.onnx"), opset_version=17,
                          input_names=["input"])
    frame = ((rng.standard_normal((512, 256, 16)) + 1j * rng.standard_normal((512, 256, 16))) * 3e4).astype(np.complex64)
    layout = radial.preprocess(frame, {"in_graph": ["layout", "normalize"]}, None)
    normalised = radial.preprocess(frame, {"in_graph": [], "input_mean": mean, "input_std": std},
                                   np.empty((1, 32, 512, 256), np.float32))

    def run(name, x):
        session = onnxruntime.InferenceSession(str(tmp_path / name), providers=["CPUExecutionProvider"])
        return session.run(None, {"input": x})[0]

    expected = run("bare.onnx", normalised)
    np.testing.assert_allclose(run("wrapped.onnx", layout), expected, rtol=0,
                               atol=1e-5 * np.abs(expected).max())


@pytest.mark.gpu
@pytest.mark.dataset
def test_onnx_detections_equal_the_pytorch_network(exported):
    import torch
    from detection_vis_backend.train.inference_cost import DetectionMapPipeline
    from radar_detector import Detector
    from radar_detector.networks.t_fftradnet import radial
    from tools.exporters.export_t_fftradnet_radial import STATISTICS, build_network
    from tools.exporters.t_fftradnet_radial_transforms import with_input_transform
    from detection_vis_backend.train.inference_cost import find_checkpoint
    import json

    run_dir, folder = exported
    info = json.loads((run_dir / "train_info.txt").read_text())
    net, _ = build_network(info["model_config"], find_checkpoint(str(run_dir), 131))
    # the default export holds the input layout and normalisation; the PyTorch side gets the same
    stats = json.loads(STATISTICS.read_text())["RADIal"]["RD"]
    net = with_input_transform(net, stats, layout=True).eval().cuda()
    # compare true FP32 on both sides: PyTorch's cuDNN convolutions default to TF32 on Ampere
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    detector = Detector(folder, warmup_frames=1)
    from tools.evaluations.paths import ground_truth_path
    gt = np.load(ground_truth_path(folder), allow_pickle=True)
    root = Path(os.environ["DATASET_ROOTDIR"]) / "radial" / "RADIal-labeled" / "radar_FFT"
    assert detector.bundle.preprocessing["in_graph"] == ["layout", "normalize"]
    pipeline = DetectionMapPipeline()
    for k in (0, 400, 1000):
        frame = np.load(root / gt["rd_files"][k])
        (result,) = detector.detect(frame, frame_id=k, keep_candidates=True)
        tensor = radial.preprocess(frame, detector.bundle.preprocessing, None)
        with torch.no_grad():
            out = net(torch.from_numpy(tensor).cuda())
        onnx_out = detector._backend.run({"input": tensor})
        np.testing.assert_allclose(onnx_out["detection"], out["Detection"].cpu().numpy(), atol=1e-3)
        np.testing.assert_allclose(onnx_out["segmentation"], out["Segmentation"].cpu().numpy(), atol=1e-3)
        (objects, freespace), = pipeline.postprocess(out, None)
        assert len(result.detections) == len(np.asarray(objects).reshape(-1, 9))
        assert np.mean(result.maps["freespace"] == freespace) > 0.999
