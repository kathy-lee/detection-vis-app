import numpy as np
import pytest

from tools import metrics
from tools.scoring.radial_scoring import radial_scores


def test_latency_summary_known_values():
    s = metrics.latency_summary(np.arange(1, 101, dtype=float))
    assert s["median"] == pytest.approx(50.5) and s["p95"] == pytest.approx(95.05)
    assert s["p99"] == pytest.approx(99.01) and s["mean"] == pytest.approx(50.5) and s["max"] == 100


def test_deadline_miss_rate():
    assert metrics.deadline_miss_rate(np.array([90.0, 110.0, 120.0]), 10) == pytest.approx(2 / 3)


@pytest.mark.parametrize("p99_ms, mean_ms, verdict", [
    (30.0, 29.0, "yes"),
    (60.0, 7.6, "with buffering"),   # one slow frame in eight, then it catches up
    (41.0, 40.0, "no")])             # falls further behind with every frame
def test_meets_deadline(p99_ms, mean_ms, verdict):
    assert metrics.meets_deadline(p99_ms, mean_ms, rate_hz=30) == verdict


def test_fps():
    assert metrics.fps(np.array([20.0, 30.0])) == pytest.approx(40.0)


def test_peak_rss_positive():
    assert metrics.peak_rss_mb() > 0


@pytest.mark.gpu
def test_gpu_memory_peak_nonnegative():
    with metrics.GpuMemoryPeak() as peak:
        pass
    assert peak.peak_mb >= 0


def test_perfect_detection_scores_full():
    candidates = [np.array([[20.0, 0.0, 0.99]])]
    labels = [np.array([[20.0, 0.0]])]
    free = [np.ones((256, 224), bool)]
    s = radial_scores(candidates, labels, free, free)
    assert s == {"AP": pytest.approx(100.0), "AR": pytest.approx(100.0), "freespace_mIoU": pytest.approx(100.0)}
