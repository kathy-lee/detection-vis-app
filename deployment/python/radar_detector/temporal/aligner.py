"""Maps each window call's outputs to the frames they describe, combines the predictions of a
frame made by several calls, and emits each frame once, in order, as soon as no later call can
cover it.

Indices count frames from 0 since the last reset. A call ending at `end` holds frames
end - window + 1 ... end; negative ones are padding (fill "repeat_first")."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Aligned:
    index: int           # the frame this result describes
    value: object        # combined maps (dict of arrays) or detections (list)
    n_predictions: int   # how many calls predicted this frame
    first_source: int    # first real frame of the contributing windows
    last_source: int     # last real frame of the contributing windows
    partial: bool        # fewer or padded windows than in an uninterrupted stream


class _Pending:
    def __init__(self, value, first_source, last_source, padded):
        self.value, self.n = value, 1
        self.first_source, self.last_source, self.padded = first_source, last_source, padded


def _copy(value):
    # backends reuse their output buffers, so a kept value must not refer to them
    if isinstance(value, dict):
        return {k: np.array(v, copy=True) for k, v in value.items()}
    return list(value)


class Aligner:
    def __init__(self, contract):
        self.contract = contract
        self.window, self.stride, self.covers = contract.window, contract.stride, contract.covers
        self.first_end = 0 if contract.fill == "repeat_first" else contract.window - 1
        self.reset()

    def reset(self, after_gap: bool = False) -> None:
        """Drops pending frames. after_gap: the stream restarts after missing frames, so the
        first frames lack the calls that would have covered them."""
        self._pending, self._last_end, self._after_gap = {}, None, after_gap

    def _combine(self, pending, value):
        combine = self.contract.combine
        if combine == "mean":   # summed here, divided once at emission
            for k, v in value.items():
                pending.value[k] += v
        elif combine == "max":
            for k, v in value.items():
                np.maximum(pending.value[k], v, out=pending.value[k])
        elif combine == "nms":  # concatenated here; the pipeline suppresses duplicates
            pending.value.extend(value)
        else:                   # latest
            pending.value = _copy(value)
        pending.n += 1

    def add_call(self, end: int, values: dict) -> list:
        """values: window position -> that position's output."""
        start = end - self.window + 1
        first_source, padded = max(start, 0), start < 0
        for position, value in values.items():
            frame = start + position
            if frame < 0:
                continue
            pending = self._pending.get(frame)
            if pending is None:
                self._pending[frame] = _Pending(_copy(value), first_source, end, padded)
            else:
                self._combine(pending, value)
                pending.first_source = min(pending.first_source, first_source)
                pending.last_source = max(pending.last_source, end)
                pending.padded |= padded
        self._last_end = end
        # the next call ends at end + stride; its lowest covered frame is the first not yet final
        final_below = end + self.stride - self.window + 1 + self.covers[0]
        return self._emit([f for f in sorted(self._pending) if f < final_below], at_gap=False)

    def flush(self, at_gap: bool) -> list:
        """Emits every pending frame with what has been combined so far, then clears.
        at_gap: missing frames end the stream, so later calls that would have covered these
        frames never come."""
        out = self._emit(sorted(self._pending), at_gap)
        self.reset()
        return out

    def _missed_earlier_call(self, frame):
        # a call before the first one, in the same rhythm, would have covered this frame
        for p in self.covers:
            end = frame + self.window - 1 - p
            if end < self.first_end and (self.first_end - end) % self.stride == 0:
                return True
        return False

    def _missed_later_call(self, frame):
        for p in self.covers:
            end = frame + self.window - 1 - p
            if self._last_end is not None and end > self._last_end and (end - self._last_end) % self.stride == 0:
                return True
        return False

    def _emit(self, frames, at_gap):
        out = []
        for frame in frames:
            pending = self._pending.pop(frame)
            value = pending.value
            if self.contract.combine == "mean":
                value = {k: v / pending.n for k, v in value.items()}
            partial = (pending.padded or (self._after_gap and self._missed_earlier_call(frame))
                       or (at_gap and self._missed_later_call(frame)))
            out.append(Aligned(frame, value, pending.n, pending.first_source, pending.last_source, partial))
        return out
