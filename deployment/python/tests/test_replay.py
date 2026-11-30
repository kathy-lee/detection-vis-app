import json
from types import SimpleNamespace

import numpy as np
import pytest

from radar_detector import DetectionResult, StageTimes
from tools.replay import run_replay
from tools.sources.radial_source import Frame


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeDetector:
    """Each detect() takes 30 ms of fake time."""

    def __init__(self, clock, seconds=0.03):
        self.clock, self.seconds = clock, seconds

    def detect(self, frame, frame_id, timestamp=None, keep_candidates=False):
        self.clock.now += self.seconds
        det = {"score": 0.9, "class_id": 0, "range_m": 20.0, "azimuth_deg": 1.5, "x_m": 0.5, "y_m": 20.0}
        return DetectionResult(frame_id, timestamp, [det], {"freespace": np.zeros((2, 2), bool)},
                               StageTimes(0.005, 0.02, 0.005))


def frames(n):
    return [Frame(frame_id=i, timestamp=None, data=np.zeros(1), read_s=0.002) for i in range(n)]


def test_replay_paces_frames(tmp_path):
    clock = FakeClock()
    run_replay(FakeDetector(clock), frames(3), fps=10, log_path=None, clock=clock.time, sleep=clock.sleep,
               out=lambda line: None)
    # frame k may start at start + k / 10; each frame took 30 ms, so the waits are 70 ms
    assert clock.sleeps == pytest.approx([0.07, 0.07])


def test_late_frames_are_flagged_not_skipped(tmp_path):
    clock = FakeClock()
    log = tmp_path / "log.jsonl"
    run_replay(FakeDetector(clock, seconds=0.15), frames(3), fps=10, log_path=log, clock=clock.time,
               sleep=clock.sleep, out=lambda line: None)
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["frame_id"] for r in records] == [0, 1, 2]
    assert [r["late"] for r in records] == [False, True, True] and clock.sleeps == []


def test_max_speed_never_sleeps():
    clock = FakeClock()
    run_replay(FakeDetector(clock), frames(3), fps=None, log_path=None, clock=clock.time, sleep=clock.sleep,
               out=lambda line: None)
    assert clock.sleeps == []


def test_replay_log_records(tmp_path):
    clock = FakeClock()
    log = tmp_path / "log.jsonl"
    lines = []
    run_replay(FakeDetector(clock), frames(1), fps=None, log_path=log, clock=clock.time, sleep=clock.sleep,
               out=lines.append)
    (record,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert record["read_ms"] == pytest.approx(2.0) and record["inference_ms"] == pytest.approx(20.0)
    assert record["total_ms"] == pytest.approx(2.0 + 5.0 + 20.0 + 5.0)
    assert record["detections"][0]["range_m"] == 20.0 and "freespace" not in record
    assert "r=20.0m" in lines[0] and "1 det" in lines[0]
