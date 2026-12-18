"""RADIal: one recording, "test", the frames listed in the bundle's ground truth file."""
import numpy as np

from tools.evaluations.paths import ground_truth_path

DEFAULT_SEQUENCE = "RECORD@2020-11-22_12.45.05"  # the first of RADIal's test sequences


def _ground_truth(bundle_folder):
    gt = np.load(ground_truth_path(bundle_folder), allow_pickle=True)
    sample_ids = [int(s) for s in gt["sample_ids"]]
    for sample, name in zip(sample_ids, gt["rd_files"]):
        if name != f"fft_{sample:06d}.npy":
            raise RuntimeError(f"ground truth lists {name} for sample {sample}; the frame source would read another file")
    return gt, sample_ids


def recordings(bundle_folder, limit: int | None) -> list:
    from tools.sources.radial_source import RadialSource
    _, sample_ids = _ground_truth(bundle_folder)
    return [("test", RadialSource(sample_ids=sample_ids[:limit] if limit else sample_ids))]


def score(bundle_folder, results: dict, limit: int | None) -> dict:
    """results: {"test": [DetectionResult]} in frame order, with candidates kept."""
    from tools.scoring.radial_scoring import radial_scores
    gt, sample_ids = _ground_truth(bundle_folder)
    n = min(limit, len(sample_ids)) if limit else len(sample_ids)
    played = results["test"]
    return radial_scores([r.candidates for r in played], list(gt["box_labels"][:n]),
                         [r.maps["freespace"] for r in played], list(gt["freespace"][:n]))


def calibration_inputs(bundle):
    """The calibration frames preprocessed into network input: float32 (frames, *network
    input shape without its batch axis)."""
    import csv

    from radar_detector.networks import module_for
    from tools.evaluations.paths import calibration_ids_path
    from tools.sources.radial_source import RadialSource

    with open(calibration_ids_path(bundle.folder), newline="") as f:
        ids = [int(row["sample_id"]) for row in csv.DictReader(f)]
    module = module_for(bundle.network, bundle.dataset)
    frames = np.empty((len(ids), *module.network_input_shape(bundle.preprocessing)[1:]), np.float32)
    for k, frame in enumerate(RadialSource(sample_ids=ids)):
        # fills frames[k] in place, or returns a view of the frame when the layout is in the graph
        frames[k:k + 1] = module.preprocess(frame.data, bundle.preprocessing, frames[k:k + 1])
    return frames


def replay_frames(sequence: str | None):
    from tools.sources.radial_source import RadialSource
    return RadialSource(sequence=sequence or DEFAULT_SEQUENCE)
