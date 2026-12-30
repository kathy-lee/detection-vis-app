"""Bundle -> <bundle>_evaluation/cpp/frames.json: the test frames a benchmark feeds, in feeding
order, each with the file it is read from. The C++ tools read their frames from this list, so
both libraries are measured on the same frames in the same order.

    uv run python -m tools.cpp.frame_list BUNDLE [--limit N]

    {"limit": N or null,
     "recordings": [{"name": ..., "frames": [{"path": ..., "frame_id": ..., "seq": ... or null}]}]}

--limit keeps the first N frames over all recordings together, as the benchmark's does."""
import argparse
import json
from pathlib import Path

from radar_detector.bundle import load_bundle
from tools.evaluations import evaluation_for
from tools.evaluations.paths import cpp_dir

FILE_NAME = "frames.json"


def frame_list(bundle_folder, limit: int | None = None, evaluation=None) -> dict:
    """evaluation: the bundle's evaluation module; found from the bundle when not given."""
    if evaluation is None:
        bundle = load_bundle(bundle_folder)
        evaluation = evaluation_for(bundle.network, bundle.dataset)
    recordings = [{"name": name,
                   "frames": [{"path": str(path), "frame_id": frame_id, "seq": seq}
                              for frame_id, seq, path in source.frame_files()]}
                  for name, source in evaluation.recordings(bundle_folder, limit)]
    return {"limit": limit, "recordings": recordings}


def write(bundle_folder, limit: int | None = None, evaluation=None) -> Path:
    path = cpp_dir(bundle_folder) / FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(frame_list(bundle_folder, limit, evaluation), indent=1))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    path = write(args.bundle, args.limit)
    listed = json.loads(path.read_text())
    frames = sum(len(r["frames"]) for r in listed["recordings"])
    print(f"{path}: {frames} frames in {len(listed['recordings'])} recordings")


if __name__ == "__main__":
    main()
