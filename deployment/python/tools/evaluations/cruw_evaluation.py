"""CRUW: the four test recordings in the order of the bundle's ground truth file, each fed from
its first frame; scored by object location similarity as the app scores them."""
import json
from pathlib import Path

from tools.evaluations.paths import cruw_ground_truth_path
from tools.sources import cruw_source


def _ground_truth(bundle_folder) -> dict:
    return json.loads(cruw_ground_truth_path(bundle_folder).read_text())


def _lengths(bundle_folder, limit: int | None) -> list:
    """[(sequence, frames to feed)] with limit spread over the recordings in order."""
    out, left = [], limit
    for sequence in _ground_truth(bundle_folder):
        n = len(cruw_source.CruwSource(sequence, root=cruw_source.default_root()))
        if left is not None:
            n = min(n, left)
            left -= n
        if n:
            out.append((sequence, n))
    return out


def recordings(bundle_folder, limit: int | None) -> list:
    root = cruw_source.default_root()
    return [(sequence, cruw_source.CruwSource(sequence, root=root, limit=n))
            for sequence, n in _lengths(bundle_folder, limit)]


def score(bundle_folder, results: dict, limit: int | None) -> dict:
    """results: {sequence: [DetectionResult]}, with candidates kept. Only the frames fed count:
    a recording cut by limit is scored on its first frames, one not reached not at all."""
    from tools.scoring.cruw_scoring import cruw_scores
    post = json.loads((Path(bundle_folder) / "bundle.json").read_text())["postprocessing"]
    truth = _ground_truth(bundle_folder)
    ground_truth, candidates = {}, {}
    for sequence, n in _lengths(bundle_folder, limit):
        annotations = truth[sequence]
        frames = n if limit is not None else annotations["frames"]
        ground_truth[sequence] = {"frames": frames,
                                  "objects": [o for o in annotations["objects"] if o[0] < frames]}
        candidates[sequence] = {r.frame_id: r.candidates for r in results.get(sequence, [])}
    return cruw_scores(candidates, ground_truth, post["range_grid_m"], post["azimuth_grid_rad"])


def replay_frames(sequence: str | None):
    return cruw_source.CruwSource(sequence or cruw_source.TEST_SEQUENCES[0])
