"""One frame as a source delivers it, with the time its disk read took."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    frame_id: int
    timestamp: float | None
    data: np.ndarray
    read_s: float
    # time the consumer waited for the frame; set by read_ahead, None when frames are read in line
    wait_s: float | None = None
    # the frame's number in its recording, which lets the detector see a dropped frame
    seq: int | None = None

    @property
    def ready_s(self) -> float:
        """The time the processing loop paid to get this frame."""
        return self.read_s if self.wait_s is None else self.wait_s
