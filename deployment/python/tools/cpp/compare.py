"""Bundle -> do the C++ and the Python library give the same results on the test frames?

    uv run python -m tools.cpp.compare BUNDLE --cpp-build ../cpp/build [--precision fp32] [--limit N]
                                       [--drop-frame PLACE]
    uv run python -m tools.cpp.compare BUNDLE --existing-cpp-results FOLDER [--precision fp32] [--limit N]

The second form runs only the Python library and compares it with results the C++ library has
already written to FOLDER, the --out folder of cpp_benchmark: for a run made elsewhere, such as
a release trial in a container. --precision and --limit must be those of that run.

Both libraries run the bundle's TensorRT engine over the same frames in the same order; the
engine must exist (python -m tools.build_engine). Compared per frame: which frame a result
describes and its window fields, the candidates, the maps and the detections. Prints the
differences and exits with 1 if there are any.

--drop-frame leaves one frame out of the run, named by its place in the feeding order (0 = the
first frame). Both libraries then meet a gap at the same point, which shows whether a model that
takes a window of frames handles it the same way in both.

The detections must be equal one by one, in the same order, on every frame. T-FFTRadNet removes
overlapping boxes in the order of their scores, and both libraries take the later one of two
candidates with the same score first, so this holds also where scores are equal. How many frames
have such candidates overlapping is printed for information: those frames show that the two
libraries follow the same rule."""
import argparse
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from radar_detector.networks.t_fftradnet.common import _iou, boxes_of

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


def compare(python_results: dict, cpp_results: dict, tolerance: float = 1e-4) -> list[str]:
    """The differences between two runs {recording: [DetectionResult]}, one line each; empty
    when they are equal. Numbers may differ by `tolerance`; boolean maps must be equal; the
    detections of a frame must come in the same order."""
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
            differences += _candidates(where, p.candidates, c.candidates, tolerance)
            differences += _maps(where, p.maps, c.maps, tolerance)
            differences += _detections(where, p.detections, c.detections, tolerance)
    return differences


def tie_frames(results: dict, nms: dict) -> int:
    return sum(has_overlapping_tie(r.candidates, **nms) for rs in results.values() for r in rs)


def without_frame(listed: dict, place: int) -> dict:
    """The frame list without the frame at `place` of the feeding order (0 = the first frame,
    counted over all recordings). The other frames keep their seq, so the libraries see a gap."""
    total = sum(len(r["frames"]) for r in listed["recordings"])
    if not 0 <= place < total:
        raise SystemExit(f"--drop-frame {place}: the run has {total} frames, numbered from 0")
    places = itertools.count()
    return {**listed, "recordings": [{**r, "frames": list(all_but(r["frames"], places, place))}
                                     for r in listed["recordings"]]}


def all_but(frames, places, drop: int | None):
    """The frames of one recording without the one whose place in the whole run is `drop`.
    places: an iterator shared by all recordings that counts the frames of the run."""
    for frame in frames:
        if next(places) != drop:
            yield frame


def run_python(bundle_folder, precision: str, limit: int | None, drop_frame: int | None = None) -> dict:
    """The Python library with TensorRT over the test recordings, as the benchmark feeds them."""
    from radar_detector import Detector
    from tools.evaluations import evaluation_for
    detector = Detector(bundle_folder, backend="tensorrt", precision=precision, build_engine=False)
    evaluation = evaluation_for(detector.bundle.network, detector.bundle.dataset)
    results, places = {}, itertools.count()
    for name, source in evaluation.recordings(bundle_folder, limit):
        detector.reset()
        played = results.setdefault(name, [])
        for frame in all_but(source, places, drop_frame):
            played += detector.detect(frame.data, frame_id=frame.frame_id, seq=frame.seq, keep_candidates=True)
        played += detector.flush(keep_candidates=True)
    return results


def run_cpp(bundle_folder, cpp_build, precision: str, limit: int | None, drop_frame: int | None = None) -> dict:
    from tools.cpp import frame_list
    from tools.cpp.results import load_run
    with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as lists:
        command = [str(Path(cpp_build) / "tools" / "cpp_benchmark"), str(bundle_folder),
                   "--out", out, "--precision", precision]
        if drop_frame is None:
            command += ["--frames", str(frame_list.write(bundle_folder))] + (["--limit", str(limit)] if limit else [])
        else:
            # a list of its own, already cut to the limit, so that the bundle's frame list stays whole
            shortened = Path(lists) / frame_list.FILE_NAME
            shortened.write_text(json.dumps(without_frame(frame_list.frame_list(bundle_folder, limit), drop_frame)))
            command += ["--frames", str(shortened)]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f"cpp_benchmark failed (exit code {done.returncode}): {done.stderr.strip()}")
        return load_run(out)[1]


def existing_cpp_results(folder, precision: str, limit: int | None) -> dict:
    """The results cpp_benchmark wrote to `folder` earlier. Refused unless they were made with
    this precision over these frames: the Python library is run to match what is asked here."""
    from tools.cpp.results import load_run
    folder = Path(folder)
    if not (folder / "run.json").is_file():
        raise SystemExit(f"{folder} holds no results of the C++ library: run.json is missing")
    run, results = load_run(folder)
    if run["precision"] != precision:
        raise SystemExit(f"the results in {folder} were made with {run['precision']}, not with --precision "
                         f"{precision}; give --precision {run['precision']}")
    made_with = run["options"].get("limit")
    if made_with != limit:
        raise SystemExit(f"the results in {folder} were made " +
                         (f"with --limit {made_with}; give --limit {made_with}" if made_with
                          else "over all test frames; run again without --limit"))
    return results


def parse_arguments(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    cpp = parser.add_mutually_exclusive_group(required=True)
    cpp.add_argument("--cpp-build", type=Path,
                     help="build folder of deployment/cpp; the C++ library is run from it")
    cpp.add_argument("--existing-cpp-results", type=Path, metavar="FOLDER",
                     help="compare results the C++ library has already written to this folder (the --out "
                          "folder of cpp_benchmark), instead of running it from --cpp-build")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--limit", type=int, help="only the first N test frames")
    parser.add_argument("--drop-frame", type=int, metavar="PLACE",
                        help="leave out the frame at this place of the feeding order (0 = the first), so that "
                             "both libraries meet a gap there")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--show", type=int, default=20, help="how many differences to print (default 20)")
    args = parser.parse_args(arguments)
    if args.existing_cpp_results and args.drop_frame is not None:
        # existing results were made from the whole list, so Python must not leave a frame out
        parser.error("--drop-frame needs --cpp-build: the C++ library must run without the same frame")
    return args


def main():
    args = parse_arguments()

    from radar_detector.bundle import load_bundle
    bundle = load_bundle(args.bundle)
    post = bundle.postprocessing
    nms = ({"score_threshold": post["score_threshold"], "nms_iou": post["nms_iou"]}
           if bundle.network == "T_FFTRadNet" else None)
    if args.existing_cpp_results:
        cpp = existing_cpp_results(args.existing_cpp_results, args.precision, args.limit)
    else:
        cpp = run_cpp(bundle.folder, args.cpp_build, args.precision, args.limit, args.drop_frame)
    python = run_python(bundle.folder, args.precision, args.limit, args.drop_frame)
    differences = compare(python, cpp, args.tolerance)
    results = sum(len(rs) for rs in python.values())
    print(f"{args.precision}: {results} results in {len(python)} recordings compared")
    if args.drop_frame is not None:
        partial = sum(r.partial for rs in python.values() for r in rs)
        print(f"  frame at place {args.drop_frame} left out; {partial} results are marked partial")
    if nms:
        print(f"  {tie_frames(python, nms)} frames have overlapping candidates of equal score")
    if not differences:
        print("  no differences")
        return
    print(f"  {len(differences)} differences" + (f", the first {args.show}:" if len(differences) > args.show else ":"))
    for line in differences[:args.show]:
        print(f"    {line}")
    sys.exit(1)


if __name__ == "__main__":
    main()
