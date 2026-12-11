"""Bundle -> its TensorRT engines in <bundle>/engine_cache/, built ahead of time so a Detector
with build_engine=False starts without building.

    uv run python -m tools.build_engine BUNDLE [--precisions fp32,fp16,int8] [--device 0]

Without --precisions, every precision whose model file the bundle lists. An engine whose record
still matches is reused, not rebuilt."""
import argparse
from pathlib import Path

from radar_detector.backends import tensorrt_backend
from radar_detector.bundle import load_bundle
from radar_detector.networks import module_for
from radar_detector.precision_artifacts import ARTIFACTS, artifact_for


def build(bundle_dir: Path, precisions: list[str] | None, device_id: int = 0) -> list[dict]:
    bundle = load_bundle(bundle_dir)
    if precisions is None:
        precisions = [p for p, name in ARTIFACTS.items() if name in bundle.raw["files"]]
    shape = module_for(bundle.network, bundle.dataset).network_input_shape(bundle.preprocessing)
    results = []
    for precision in precisions:
        model = artifact_for(bundle, precision)
        backend = tensorrt_backend.TensorRTBackend(model, bundle.raw["files"][model.name]["sha256"],
                                                   bundle.folder / "engine_cache", precision, shape,
                                                   device_id, build=True)
        results.append({"precision": precision, "engine": backend.options["engine"],
                        "seconds": backend.options["build_seconds"]})
        backend.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--precisions", help="comma-separated, from fp32,fp16,int8")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    precisions = args.precisions.split(",") if args.precisions else None
    for result in build(args.bundle, precisions, args.device):
        took = f", {result['seconds']} s" if result["seconds"] is not None else ""
        print(f"{result['precision']}: {result['engine']}{took}")


if __name__ == "__main__":
    main()
