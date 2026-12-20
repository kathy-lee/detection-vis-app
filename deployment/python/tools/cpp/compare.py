"""Bundle -> do the C++ and the Python library give the same results on the test frames?

    uv run python -m tools.cpp.compare BUNDLE --cpp-build ../cpp/build [--precision fp32] [--limit N]

Both libraries run the bundle's TensorRT engine over the same frames in the same order; the
engine must exist (python -m tools.build_engine). Compared per frame: which frame a result
describes and its window fields, the candidates, the maps and the detections. Prints the
differences and exits with 1 if there are any.

T-FFTRadNet removes overlapping boxes in the order of their scores. Where two overlapping
candidates have the same score, the Python library leaves the order to an unstable sort and the
C++ library takes the later one first, so on such a frame the two may keep different boxes.
There the comparison is made in three parts:
    1. the candidates are equal on every frame;
    2. on every frame the C++ detections are those the rule "later first" gives for the
       Python candidates;
    3. on every frame without overlapping candidates of equal score, the detections are equal;
       detections of equal score may come in either order, since both are kept and Python's
       sort leaves their order open as well."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from radar_detector.networks.t_fftradnet.common import _iou, boxes_of
from tools.cpp.npy_cases import box_nms_stable

DETECTION_VALUES = ("score", "range_m", "azimuth_deg", "x_m", "y_m")
WINDOW_FIELDS = ("delay_frames", "n_predictions", "partial", "source_frame_ids")


def has_overlapping_tie(candidates: np.ndarray, score_threshold: float, nms_iou: float) -> bool:
    """Whether two candidates over the score threshold have the same score and overlap enough
    for one to remove the other: only then does their order change what is kept."""
    points = candidates[candidates[:, 2] > score_threshold]
    points = points[np.argsort(points[:, 2], kind="stable")]
    boxes = boxes_of(points)
    for i in range(len(points) - 1):
        same = np.flatnonzero(points[i + 1:, 2] == points[i, 2]) + i + 1
        if len(same) and (_iou(boxes[i], boxes[same]) >= nms_iou).any():
            return True
    return False


def _candidates(where: str, python, cpp, tolerance: float) -> list[str]:
    if python is None or cpp is None:
        if python is None and cpp is None:
            return []
        return [f"{where}: candidates: Python has {'none' if python is None else 'them'}, "
                f"C++ {'none' if cpp is None else 'them'}"]
    if len(python) != len(cpp):
        return [f"{where}: Python has {len(python)} candidates, C++ {len(cpp)}"]
    if python.shape != cpp.shape:
        return [f"{where}: candidates of shape {python.shape} in Python, {cpp.shape} in C++"]
    if python.size and np.abs(python - cpp).max() > tolerance:
        row = int(np.abs(python - cpp).max(axis=1).argmax())
        return [f"{where}: candidates differ by up to {np.abs(python - cpp).max():.3g} (row {row}: "
                f"Python {python[row].tolist()}, C++ {cpp[row].tolist()})"]
    return []


def _maps(where: str, python: dict, cpp: dict, tolerance: float) -> list[str]:
    if sorted(python) != sorted(cpp):
        return [f"{where}: maps Python {sorted(python)}, C++ {sorted(cpp)}"]
    differences = []
    for name in sorted(python):
        a, b = np.asarray(python[name]), np.asarray(cpp[name])
        if a.shape != b.shape or a.dtype != b.dtype:
            differences.append(f"{where}: map {name} is {a.dtype} {a.shape} in Python, {b.dtype} {b.shape} in C++")
        elif a.dtype == bool:
            if (a != b).any():
                differences.append(f"{where}: map {name} differs in {int((a != b).sum())} of {a.size} cells")
        elif a.size and np.abs(a - b).max() > tolerance:
            differences.append(f"{where}: map {name} differs by up to {np.abs(a - b).max():.3g}")
    return differences


def _detections(where: str, python: list, cpp: list, tolerance: float) -> list[str]:
    if len(python) != len(cpp):
        return [f"{where}: Python has {len(python)} detections, C++ {len(cpp)}"]
    differences = []
    for k, (p, c) in enumerate(zip(python, cpp)):
        if p["class_id"] != c["class_id"]:
            differences.append(f"{where}, detection {k}: class_id Python {p['class_id']}, C++ {c['class_id']}")
        differences += [f"{where}, detection {k}: {key} Python {p[key]!r}, C++ {c[key]!r}"
                        for key in DETECTION_VALUES if abs(p[key] - c[key]) > tolerance]
    return differences


def _later_first(where: str, python_candidates, cpp: list, nms: dict, tolerance: float) -> list[str]:
    """The C++ detections against the boxes the rule keeps from the Python candidates."""
    expected = box_nms_stable(python_candidates, nms["score_threshold"], nms["nms_iou"])
    got = np.array([[d["range_m"], d["azimuth_deg"], d["score"]] for d in cpp], np.float64).reshape(-1, 3)
    if len(expected) != len(got) or (got.size and np.abs(expected - got).max() > tolerance):
        return [f"{where}: the C++ detections are not those of the rule \"later first\": expected "
                f"{expected.tolist()}, C++ {got.tolist()}"]
    return []


def compare(python_results: dict, cpp_results: dict, tolerance: float = 1e-4, nms: dict | None = None) -> list[str]:
    """The differences between two runs {recording: [DetectionResult]}, one line each; empty
    when they are equal. Numbers may differ by `tolerance`; boolean maps must be equal.

    nms: {"score_threshold", "nms_iou"} for a network whose box suppression depends on the
    order of equal scores (T-FFTRadNet). Then a frame with overlapping candidates of equal
    score is not held against Python's detections, detections of equal score may come in either
    order, and on every frame the C++ detections must be those the rule "later first" gives,
    in that order."""
    differences = [f"recording {name} is missing in the C++ results" for name in python_results
                   if name not in cpp_results]
    differences += [f"recording {name} is only in the C++ results" for name in cpp_results
                    if name not in python_results]
    for name, python in python_results.items():
        cpp = cpp_results.get(name)
        if cpp is None:
            continue
        if len(python) != len(cpp):
            differences.append(f"{name}: Python has {len(python)} results, C++ {len(cpp)}")
            continue
        for k, (p, c) in enumerate(zip(python, cpp)):
            if p.frame_id != c.frame_id:
                differences.append(f"{name}, result {k}: Python describes frame {p.frame_id}, C++ frame {c.frame_id}")
                continue
            where = f"{name}, frame {p.frame_id}"
            differences += [f"{where}: {field} Python {getattr(p, field)!r}, C++ {getattr(c, field)!r}"
                            for field in WINDOW_FIELDS if getattr(p, field) != getattr(c, field)]
            candidates = _candidates(where, p.candidates, c.candidates, tolerance)
            differences += candidates + _maps(where, p.maps, c.maps, tolerance)
            if nms is None or p.candidates is None:
                differences += _detections(where, p.detections, c.detections, tolerance)
                continue
            differences += _later_first(where, p.candidates, c.detections, nms, tolerance)
            if not has_overlapping_tie(p.candidates, **nms):
                differences += _detections(where, _ordered(p.detections), _ordered(c.detections), tolerance)
    return differences


def _ordered(detections: list) -> list:
    """Highest score first, as they come, but with equal scores in one defined order: Python's
    sort leaves the order of equal scores open also where both boxes are kept."""
    return sorted(detections, key=lambda d: (-d["score"], d["range_m"], d["azimuth_deg"]))


def tie_frames(results: dict, nms: dict) -> int:
    return sum(has_overlapping_tie(r.candidates, **nms) for rs in results.values() for r in rs)


def run_python(bundle_folder, precision: str, limit: int | None) -> dict:
    """The Python library with TensorRT over the test recordings, as the benchmark feeds them."""
    from radar_detector import Detector
    from tools.evaluations import evaluation_for
    detector = Detector(bundle_folder, backend="tensorrt", precision=precision, build_engine=False)
    evaluation = evaluation_for(detector.bundle.network, detector.bundle.dataset)
    results = {}
    for name, source in evaluation.recordings(bundle_folder, limit):
        detector.reset()
        played = results.setdefault(name, [])
        for frame in source:
            played += detector.detect(frame.data, frame_id=frame.frame_id, seq=frame.seq, keep_candidates=True)
        played += detector.flush(keep_candidates=True)
    return results


def run_cpp(bundle_folder, cpp_build, precision: str, limit: int | None) -> dict:
    from tools.cpp import frame_list
    from tools.cpp.results import load_run
    frames = frame_list.write(bundle_folder)
    with tempfile.TemporaryDirectory() as out:
        command = [str(Path(cpp_build) / "tools" / "cpp_benchmark"), str(bundle_folder), "--frames", str(frames),
                   "--out", out, "--precision", precision] + (["--limit", str(limit)] if limit else [])
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f"cpp_benchmark failed (exit code {done.returncode}): {done.stderr.strip()}")
        return load_run(out)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--cpp-build", required=True, type=Path, help="build folder of deployment/cpp")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--limit", type=int, help="only the first N test frames")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--show", type=int, default=20, help="how many differences to print (default 20)")
    args = parser.parse_args()

    from radar_detector.bundle import load_bundle
    bundle = load_bundle(args.bundle)
    post = bundle.postprocessing
    nms = ({"score_threshold": post["score_threshold"], "nms_iou": post["nms_iou"]}
           if bundle.network == "T_FFTRadNet" else None)
    cpp = run_cpp(bundle.folder, args.cpp_build, args.precision, args.limit)
    python = run_python(bundle.folder, args.precision, args.limit)
    differences = compare(python, cpp, args.tolerance, nms)
    results = sum(len(rs) for rs in python.values())
    print(f"{args.precision}: {results} results in {len(python)} recordings compared")
    if nms:
        print(f"  {tie_frames(python, nms)} frames have overlapping candidates of equal score; there the C++ "
              "detections are checked against the rule \"later first\" only")
    if not differences:
        print("  no differences")
        return
    print(f"  {len(differences)} differences" + (f", the first {args.show}:" if len(differences) > args.show else ":"))
    for line in differences[:args.show]:
        print(f"    {line}")
    sys.exit(1)


if __name__ == "__main__":
    main()
