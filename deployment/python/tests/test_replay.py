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
        self.last_call = StageTimes(0.005, 0.02, 0.005)

    def detect(self, frame, frame_id, timestamp=None, seq=None, keep_candidates=False):
        self.clock.now += self.seconds
        det = {"score": 0.9, "class_id": 0, "range_m": 20.0, "azimuth_deg": 1.5, "x_m": 0.5, "y_m": 20.0}
        return [DetectionResult(frame_id, timestamp, [det], {"freespace": np.zeros((2, 2), bool)},
                                self.last_call)]

    def flush(self, keep_candidates=False):
        return []

    def reset(self):
        pass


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


class TickingClock(FakeClock):
    """Like a real clock, every reading is a little later than the one before."""

    def time(self):
        self.now += 1e-6
        return self.now


def test_first_frame_read_is_not_late():
    clock = TickingClock()

    def reading_frames(n):
        for frame in frames(n):
            clock.now += 0.01  # each file read takes 10 ms before the frame reaches the loop
            yield frame

    records = run_replay(FakeDetector(clock), reading_frames(3), fps=5, log_path=None, clock=clock.time,
                         sleep=clock.sleep, out=lambda line: None)
    assert [r["late"] for r in records] == [False, False, False]
    assert records[0]["timestamp"] < 1e-5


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


class WindowDetector(FakeDetector):
    """Returns nothing until frame 15, which completes frame 12 (3 frames late); flush returns
    frame 13."""

    def detect(self, frame, frame_id, timestamp=None, seq=None, keep_candidates=False):
        self.clock.now += self.seconds
        if frame_id != 15:
            return []
        det = {"score": 0.8, "class_id": 2, "range_m": 7.0, "azimuth_deg": -3.0, "x_m": -0.4, "y_m": 7.0}
        return [DetectionResult(12, None, [det], {}, self.last_call, delay_frames=3)]

    def flush(self, keep_candidates=False):
        return [DetectionResult(13, None, [], {}, StageTimes(0.0, 0.0, 0.0), delay_frames=2)]


def test_replay_prints_described_frame_and_delay(tmp_path):
    clock = FakeClock()
    log = tmp_path / "log.jsonl"
    lines = []
    window_frames = [Frame(frame_id=i, timestamp=None, data=np.zeros(1), read_s=0.002) for i in range(12, 16)]
    run_replay(WindowDetector(clock), window_frames, fps=None, log_path=log, clock=clock.time, sleep=clock.sleep,
               out=lines.append)
    results = [line for line in lines if line.startswith("frame ")]
    assert len(results) == 2
    assert results[0].startswith("frame 12 (delay 3)") and "r=7.0m" in results[0]
    assert results[1].startswith("frame 13 (delay 2, flushed)")
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(r["frame_id"], r["delay_frames"], r["flushed"]) for r in records] == [(12, 3, False), (13, 2, True)]
    assert records[0]["input_frame_id"] == 15


def test_replay_total_uses_wait_when_read_ahead():
    clock = FakeClock()
    read_ahead_frames = [Frame(frame_id=0, timestamp=None, data=np.zeros(1), read_s=0.002, wait_s=0.0005)]
    (record,) = run_replay(FakeDetector(clock), read_ahead_frames, fps=None, log_path=None, clock=clock.time,
                           sleep=clock.sleep, out=lambda line: None)
    assert record["wait_ms"] == pytest.approx(0.5) and record["read_ms"] == pytest.approx(2.0)
    assert record["total_ms"] == pytest.approx(0.5 + 5.0 + 20.0 + 5.0)
