"""Notices when frames are missing between two calls, so a window never joins frames that were
not consecutive.

A sequence number, when this frame and the last both have one, decides alone. Otherwise the
timestamps decide if the bundle gives the sensor's frame period: more than 1.5 periods apart,
or going backwards, is a gap. With neither there is no detection; the caller resets."""

GAP_PERIODS = 1.5


class GapDetector:
    def __init__(self, frame_period_s: float | None):
        self.frame_period_s = frame_period_s
        self.reset()

    def reset(self) -> None:
        self._first, self._broken = True, False
        self._seq = self._timestamp = None

    def break_stream(self) -> None:
        """The next frame is a gap whatever its seq or timestamp, e.g. after a frame was
        rejected or its inference failed."""
        self._broken = True

    def is_gap(self, seq: int | None, timestamp: float | None) -> bool:
        """Whether frames are missing before this one; also records this frame as the last."""
        if self._first:
            gap = False
        elif self._broken:
            gap = True
        elif seq is not None and self._seq is not None:
            gap = seq != self._seq + 1
        elif timestamp is not None and self._timestamp is not None and self.frame_period_s is not None:
            elapsed = timestamp - self._timestamp
            gap = elapsed < 0 or elapsed > GAP_PERIODS * self.frame_period_s
        else:
            gap = False
        self._first, self._broken = False, False
        self._seq, self._timestamp = seq, timestamp
        return gap
