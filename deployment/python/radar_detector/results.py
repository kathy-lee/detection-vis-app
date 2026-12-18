"""What detect() returns: one DetectionResult per frame described, with each stage's time."""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class StageTimes:
    preprocess_s: float
    inference_s: float
    postprocess_s: float

    @property
    def library_total_s(self) -> float:
        return self.preprocess_s + self.inference_s + self.postprocess_s


@dataclass
class DetectionResult:
    """frame_id and timestamp are those of the frame the result describes, which for a window
    model is not necessarily the frame just passed in.

    source_frame_ids: the frames of the window(s) the result was computed from.
    delay_frames: how many frames after the described frame the result was emitted.
    n_predictions: how many inference calls were combined into it.
    partial: fewer or padded windows than an unbroken recording gives, because of a gap or
    fill "repeat_first". The natural edges of a recording are not partial.
    stage_times: preprocessing of the frame passed in, inference of the call that completed
    the result, and post-processing of this result."""
    frame_id: object
    timestamp: float | None
    detections: list
    maps: dict
    stage_times: StageTimes
    candidates: np.ndarray | None = None
    source_frame_ids: list = field(default_factory=list)
    delay_frames: int = 0
    n_predictions: int = 1
    partial: bool = False
