import threading
import time

import numpy as np
import pytest

from tools.sources.radial_source import Frame
from tools.sources.read_ahead import read_ahead


def slow_source(n, read_seconds=0.0, fail_at=None):
    for i in range(n):
        if i == fail_at:
            raise OSError(f"cannot read frame {i}")
        start = time.perf_counter()
        time.sleep(read_seconds)
        yield Frame(frame_id=i, timestamp=None, data=np.zeros(1), read_s=time.perf_counter() - start)


def reader_threads():
    return [t for t in threading.enumerate() if t.name == "read-ahead"]


def test_order_kept():
    assert [f.frame_id for f in read_ahead(slow_source(20), depth=2)] == list(range(20))


def test_wait_shorter_than_read_with_slow_consumer():
    frames = []
    for frame in read_ahead(slow_source(6, read_seconds=0.02), depth=2):
        frames.append(frame)
        time.sleep(0.03)
    for frame in frames[2:]:
        assert frame.wait_s < frame.read_s / 2
        assert frame.read_s >= 0.02


def test_source_error_raised_in_consumer():
    seen = []
    with pytest.raises(OSError, match="frame 3"):
        for frame in read_ahead(slow_source(6, fail_at=3), depth=2):
            seen.append(frame.frame_id)
    assert seen == [0, 1, 2]


def test_early_close_stops_thread():
    gen = read_ahead(slow_source(1000, read_seconds=0.005), depth=2)
    next(gen)
    gen.close()
    deadline = time.monotonic() + 1.0
    while reader_threads() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not reader_threads()


def test_depth_zero_passthrough():
    frames = list(read_ahead(slow_source(3, read_seconds=0.001), depth=0))
    assert [f.frame_id for f in frames] == [0, 1, 2]
    assert all(f.wait_s == f.read_s for f in frames)
    assert not reader_threads()
