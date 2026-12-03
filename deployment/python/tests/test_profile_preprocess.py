import numpy as np

from radar_detector.networks.t_fftradnet import radial
from tools import profile_preprocess

STEPS = {"real_copy", "imag_copy", "subtract", "divide", "whole"}


def frames(n=3):
    rng = np.random.default_rng(0)
    return [(rng.standard_normal((512, 256, 16)) + 1j * rng.standard_normal((512, 256, 16))).astype(np.complex64)
            for _ in range(n)]


def constants():
    return {"input_mean": [0.5] * 32, "input_std": [2.0] * 32, "in_graph": []}


def test_time_steps_reports_every_step():
    timings = profile_preprocess.time_steps(frames(), constants())
    assert set(timings) == STEPS
    assert all(t["median"] > 0 for t in timings.values())


def test_whole_is_radial_preprocess(monkeypatch):
    calls = []
    real = radial.preprocess

    def counting(frame, consts, out):
        calls.append(1)
        return real(frame, consts, out)

    monkeypatch.setattr(radial, "preprocess", counting)
    profile_preprocess.time_steps(frames(), constants(), repeats=2)
    assert len(calls) == 3 * 2
