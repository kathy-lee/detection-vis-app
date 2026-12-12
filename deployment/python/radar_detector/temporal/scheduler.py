"""Decides on which frames inference runs: once the window is full (fill "none") or from the
first frame (fill "repeat_first", padding with the first frame), then every stride frames."""


class Scheduler:
    def __init__(self, contract):
        self.window, self.stride = contract.window, contract.stride
        self.first_end = 0 if contract.fill == "repeat_first" else contract.window - 1
        self.reset()

    def reset(self) -> None:
        self._count = 0

    def push(self) -> int | None:
        """Counts one frame; returns its index (from 0 since the last reset) if a call ends on it."""
        index = self._count
        self._count += 1
        if index >= self.first_end and (index - self.first_end) % self.stride == 0:
            return index
        return None
