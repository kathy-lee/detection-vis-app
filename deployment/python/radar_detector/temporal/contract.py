"""The temporal block of bundle.json: how many frames one inference call takes, how the window
moves, which of its positions each call predicts, and how predictions of the same frame by
several calls are combined.

The schema checks types, enums and ranges; the rules between fields are checked here."""
from dataclasses import dataclass

from radar_detector.errors import BundleError

MAP_COMBINES = ("mean", "max")   # on the output maps, before post-processing
DETECTION_COMBINES = ("nms",)    # on the detections, after


@dataclass(frozen=True)
class TemporalContract:
    """Defaults describe a single-frame model, the meaning of a bundle without the block."""
    window: int = 1
    stride: int = 1
    covers: tuple = (0,)
    combine: str | None = None
    fill: str = "none"
    frame_period_s: float | None = None

    @property
    def overlapping(self) -> bool:
        """Whether a frame can be predicted by more than one call: two covered positions a
        multiple of stride apart land on the same frame in different calls."""
        return any((b - a) % self.stride == 0 for i, a in enumerate(self.covers) for b in self.covers[i + 1:])

    @property
    def first_end(self) -> int:
        """The frame the first inference call ends on, counted from 0 at the start of a stream:
        once the window is full, or with fill "repeat_first" the first frame."""
        return 0 if self.fill == "repeat_first" else self.window - 1

    def call_ends_on(self, index: int) -> bool:
        """Whether an inference call ends on this frame: the first one, then every stride frames."""
        return index >= self.first_end and (index - self.first_end) % self.stride == 0


def contract_from(data: dict | None) -> TemporalContract:
    if data is None:
        return TemporalContract()
    window, stride = data["window"], data["stride"]
    if stride > window:
        raise BundleError(f"temporal: stride {stride} is larger than window {window}, so frames between "
                          "windows would never be predicted")
    covers = tuple(range(window)) if data["covers"] == "all" else tuple(sorted(data["covers"]))
    if not covers or len(set(covers)) != len(covers):
        raise BundleError(f"temporal: covers {data['covers']} must name at least one position, each once")
    if covers[-1] >= window:
        raise BundleError(f"temporal: covers index {covers[-1]} is outside the window of {window} frames")
    contract = TemporalContract(window=window, stride=stride, covers=covers, combine=data.get("combine"),
                                fill=data["fill"], frame_period_s=data.get("frame_period_s"))
    if contract.overlapping and contract.combine is None:
        raise BundleError(f"temporal: with stride {stride} and covers {data['covers']} a frame is predicted "
                          "by more than one call; combine must say how to merge them")
    if not contract.overlapping and contract.combine is not None:
        raise BundleError(f"temporal: with stride {stride} and covers {data['covers']} each frame is "
                          f"predicted once; combine {contract.combine!r} has nothing to merge")
    return contract


def check_output_kind(contract: TemporalContract, output_kind: str) -> None:
    """output_kind: what the network module produces, "maps" or "detections"."""
    combine = contract.combine
    if combine in MAP_COMBINES and output_kind != "maps":
        raise BundleError(f"temporal: combine {combine!r} works on output maps, this network outputs {output_kind}")
    if combine in DETECTION_COMBINES and output_kind != "detections":
        raise BundleError(f"temporal: combine {combine!r} works on detections, this network outputs {output_kind}")
