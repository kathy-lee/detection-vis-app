"""Latency statistics, throughput, deadline misses and memory, from the per-frame times the
library and the frame source return."""
import os
import resource
import threading

import numpy as np


def latency_summary(ms: np.ndarray) -> dict:
    ms = np.asarray(ms, np.float64)
    return {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)),
            "p99": float(np.percentile(ms, 99)), "mean": float(np.mean(ms)), "max": float(np.max(ms))}


def fps(total_ms) -> float:
    """Frames per second when frames run back to back, one at a time."""
    return 1000.0 / float(np.mean(total_ms))


def deadline_miss_rate(frame_ms, rate_hz) -> float:
    """Share of frames whose time exceeds the 1 / rate_hz budget."""
    return float(np.mean(np.asarray(frame_ms) > 1000.0 / rate_hz))


def meets_deadline(p99_ms: float, mean_ms: float, rate_hz: float) -> str:
    """Whether the library can follow a live sensor, from its own time per frame: the 99th
    percentile over the frames on which the network runs, and the average over all frames.
    "yes" if the 99th percentile fits in one frame period; "with buffering" if only the average
    does, so it catches up after a slow frame; "no" if it falls ever further behind."""
    period_ms = 1000.0 / rate_hz
    if p99_ms <= period_ms:
        return "yes"
    return "with buffering" if mean_ms <= period_ms else "no"


def peak_rss_mb() -> float:
    """This process's peak resident set size so far (Linux reports kilobytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class GpuMemoryPeak:
    """Samples the GPU memory one process uses every interval_s on a thread; .peak_mb is
    the largest sample. NVML reports per-process memory, so other processes do not count.
    pid: the process to watch, this one when not given."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.01, pid: int | None = None):
        self.device_index, self.interval_s = device_index, interval_s
        self.pid = os.getpid() if pid is None else pid
        self.peak_mb = 0.0
        self._stop = threading.Event()

    def _used_mb(self):
        import pynvml
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(self._handle):
            if p.pid == self.pid and p.usedGpuMemory is not None:
                return p.usedGpuMemory / 2**20
        return 0.0

    def _sample(self):
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self._used_mb())
            self._stop.wait(self.interval_s)

    def __enter__(self):
        import pynvml
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        import pynvml
        self._stop.set()
        self._thread.join()
        self.peak_mb = max(self.peak_mb, self._used_mb())
        pynvml.nvmlShutdown()
        return False
