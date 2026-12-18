"""T-RODNet's CRUW post-processing against the app's post_process_single_frame, on maps from
the trained network and on random smooth maps (repo .venv; GPU and dataset)."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

SEQUENCES = ("2019_04_09_BMS1001", "2019_04_30_MLMS001", "2019_05_23_PM1S013")
STARTS = (0, 400)


def window(sequence, start):
    """16 consecutive frames, chirp 0, as network input."""
    folder = Path(os.environ["DATASET_ROOTDIR"]) / "CRUW" / "TRAIN_RAD_H" / sequence / "RADAR_RA_H"
    frames = [np.load(folder / f"{k:06d}_0000.npy") for k in range(start, start + 16)]
    return np.ascontiguousarray(np.stack(frames).transpose(3, 0, 1, 2)[None], np.float32)


def smooth(m):
    """3x3 box average of each (128, 128) map, edges padded."""
    padded = np.pad(m, ((0, 0), (1, 1), (1, 1)), mode="edge")
    return sum(padded[:, i:i + 128, j:j + 128] for i in range(3) for j in range(3)) / 9


@pytest.fixture(scope="module")
def reference():
    """(confidence maps (n, 3, 128, 128), the app's train config, constants for the library)."""
    import torch
    from tools.env import repo_env

    env = repo_env()
    for key in ("DATASET_ROOTDIR", "MODEL_ROOTDIR"):
        os.environ.setdefault(key, env[key])
    os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost/postgres")

    from detection_vis_backend.datasets.utils import confmap2ra
    from detection_vis_backend.train.inference_cost import find_checkpoint
    from tools.exporters.export_t_rodnet_cruw import RUN, build_network

    run_dir = Path(env["MODEL_ROOTDIR"]) / RUN
    if not run_dir.is_dir():
        pytest.skip(f"{RUN} not on this machine")
    info = json.loads((run_dir / "train_info.txt").read_text())
    net, _ = build_network(info["model_config"], find_checkpoint(str(run_dir), 99))
    net = net.cuda().eval()
    real = []
    with torch.no_grad():
        for sequence in SEQUENCES:
            for start in STARTS:
                out = net(torch.from_numpy(window(sequence, start)).cuda()).cpu().numpy()
                real.extend(out[0].transpose(1, 0, 2, 3))   # (16, 3, 128, 128)
    rng = np.random.default_rng(0)
    synthetic = [smooth(rng.random((3, 128, 128))).astype(np.float32) for _ in range(20)]

    sensor = json.loads((Path(env["DATASET_ROOTDIR"]) / "CRUW" / "sensor_config_rod2021.json").read_text())
    radar = sensor["radar_cfg"]
    train = info["train_config"]
    constants = {"peak_threshold": train["peak_thres"], "ols_threshold": train["ols_thres"],
                 "max_detections": train["max_dets"], "object_sizes": [0.5, 1.0, 3.0],
                 "range_grid_m": confmap2ra(radar, name="range").tolist(),
                 "azimuth_grid_rad": confmap2ra(radar, name="angle").tolist()}
    return real + synthetic, train, radar, constants


@pytest.mark.gpu
@pytest.mark.dataset
def test_detections_equal_the_app(reference):
    from detection_vis_backend.datasets.utils import confmap2ra
    from detection_vis_backend.train.utils import post_process_single_frame
    from radar_detector.networks.t_rodnet import cruw

    all_maps, train, radar, constants = reference
    rng_grid, agl_grid = confmap2ra(radar, name="range"), confmap2ra(radar, name="angle")
    app_s, lib_s, n_detections = [], [], 0
    for m in all_maps:
        t = time.perf_counter()
        expected = post_process_single_frame(m, train, 3, rng_grid, agl_grid)
        app_s.append(time.perf_counter() - t)
        t = time.perf_counter()
        _, _, candidates = cruw.postprocess({"confmaps": m}, constants)
        lib_s.append(time.perf_counter() - t)
        expected = expected[expected[:, 0] != -1]
        np.testing.assert_array_equal(candidates[:, :3], expected[:, :3])
        np.testing.assert_allclose(candidates[:, 3], expected[:, 3], rtol=0, atol=1e-12)
        n_detections += len(expected)
    assert n_detections > 0
    print(f"\n{len(all_maps)} maps, {n_detections} detections; median ms per frame: "
          f"app {1e3 * np.median(app_s):.1f}, library {1e3 * np.median(lib_s):.2f}")
