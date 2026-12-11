"""Where a bundle's evaluation data lives: in a folder beside the bundle, never inside it, so
the bundle folder holds exactly what is delivered.

    bundles/<run>/              the bundle
    bundles/<run>_evaluation/   test ground truth, the calibration frame list and benchmark
                                reports about it"""
from pathlib import Path

GROUND_TRUTH_NAME = "radial_test_ground_truth.npz"
CALIBRATION_IDS_NAME = "calibration_sample_ids.csv"


def evaluation_dir(bundle_folder) -> Path:
    bundle_folder = Path(bundle_folder)
    return bundle_folder.parent / f"{bundle_folder.name}_evaluation"


def ground_truth_path(bundle_folder) -> Path:
    return evaluation_dir(bundle_folder) / GROUND_TRUTH_NAME


def calibration_ids_path(bundle_folder) -> Path:
    """Training frames, chosen at export, that the reduced-precision models are measured and
    calibrated on: one column, sample_id."""
    return evaluation_dir(bundle_folder) / CALIBRATION_IDS_NAME


def benchmark_dir(bundle_folder) -> Path:
    return evaluation_dir(bundle_folder) / "benchmark"
