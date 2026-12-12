"""Holds the last `window` preprocessed frames and hands them to the backend as one input.

A slot is one frame: the model input without its window axis. Preprocessing writes into
`slot` (or returns its own array) and the frame is pushed; input() gives the window oldest
first. Until the window is full, the missing oldest positions repeat the first frame, as
fill "repeat_first" asks; with fill "none" the scheduler never asks for such a window.

SingleStore serves single-frame models; HostStore keeps the window in host memory. A GPU
store with the same interface is in device_store."""
import numpy as np


class SingleStore:
    """Window of 1: the frame is the input, no copy."""

    def __init__(self, input_shape: tuple):
        self.slot = np.empty(input_shape, np.float32)
        self._frame = None

    def push(self, slot: np.ndarray) -> None:
        self._frame = slot

    def input(self) -> np.ndarray:
        return self._frame

    def reset(self) -> None:
        self._frame = None


def slot_shape(input_shape: tuple, window_axis: int) -> tuple:
    return tuple(s for i, s in enumerate(input_shape) if i != window_axis)


def window_order(count: int, window: int) -> list:
    """Ring positions, oldest first, after `count` pushes (count >= 1); position k holds push
    number k modulo window. Missing oldest positions repeat the first push."""
    if count >= window:
        return [(count + i) % window for i in range(window)]
    return [0] * (window - count) + list(range(count))


class HostStore:
    def __init__(self, input_shape: tuple, window_axis: int):
        self.window = input_shape[window_axis]
        self.slot = np.empty(slot_shape(input_shape, window_axis), np.float32)
        self._ring = np.empty((self.window,) + self.slot.shape, np.float32)
        self._input = np.empty(input_shape, np.float32)
        # the input seen with the window axis first: position i is one frame
        self._positions = np.moveaxis(self._input, window_axis, 0)
        self._count = 0

    def push(self, slot: np.ndarray) -> None:
        self._ring[self._count % self.window] = slot
        self._count += 1

    def input(self) -> np.ndarray:
        """The window, oldest frame first; overwritten by the next call."""
        if self._count == 0:
            raise RuntimeError("no frame pushed since the last reset")
        for i, k in enumerate(window_order(self._count, self.window)):
            self._positions[i] = self._ring[k]
        return self._input

    def reset(self) -> None:
        self._count = 0
