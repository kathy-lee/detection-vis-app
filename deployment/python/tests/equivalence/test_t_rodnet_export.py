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
    from tools.export_t_rodnet_cruw import RUN, build_network, export_onnx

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
