"""Benchmark a bundle's settings (backend x precision) on the test frames: latency per stage,
FPS, deadline misses at the sensor rate, peak GPU and CPU memory, and accuracy against the
bundle's reference_accuracy with pass / fail. Writes report.json and report.md.

    cd deployment/python && uv run python -m tools.benchmark BUNDLE [--backends onnx,tensorrt]
        [--precisions fp32,fp16,int8]

By default every setting the bundle has a model file for: ONNX Runtime fp32 and fp16, TensorRT
fp32, fp16 and int8. TensorRT engines are not built here (python -m tools.build_engine first);
a missing one gives a failed row. Each setting runs in its own child process, so its memory
peaks are its own. Do not run it
while a training run or another GPU job is active: the numbers would mix in that load."""
import argparse
import datetime
import json
import logging
import multiprocessing
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools.evaluations.paths import benchmark_dir, ground_truth_path

SETTINGS = Path(__file__).with_name("benchmark_settings.json")
STAGES = ("read", "wait", "preprocess", "inference", "postprocess", "total")


def resolve_max_drop(settings: dict, network: str, dataset: str, metrics: list, cli_max_drop: float | None) -> dict:
    """Allowed drop per metric: the command line's value for all, else the per-(network,
    dataset) override, else the default."""
    if cli_max_drop is not None:
        return {m: float(cli_max_drop) for m in metrics}
    overrides = settings.get("overrides", {}).get(f"{network}/{dataset}", {})
    return {m: float(overrides.get(m, settings["max_drop"])) for m in metrics}


def evaluate_row(scores: dict, reference: dict, max_drop: dict) -> dict:
    """Per metric: value, reference, delta (value - reference), allowed drop, pass."""
    metrics = {}
    for name, ref in reference.items():
        delta = scores[name] - ref
        metrics[name] = {"value": scores[name], "reference": ref, "delta": delta,
                         "max_drop": max_drop[name], "pass": bool(delta >= -max_drop[name] - 1e-9)}
    return {"metrics": metrics, "pass": all(m["pass"] for m in metrics.values())}


def settings(backends: list[str], precisions: list[str] | None, available_files: set[str]) -> list[tuple[str, str]]:
    """(backend, precision) pairs to run, in order: a pair is available when the backend offers
    the precision and the bundle has its model file. None means every available pair; a
    requested pair that is not available is refused."""
    from radar_detector.backends import onnx_backend, tensorrt_backend
    from radar_detector.precision_artifacts import ARTIFACTS
    offered = {"onnx": onnx_backend.PRECISIONS, "tensorrt": tensorrt_backend.PRECISIONS}
    unknown = [b for b in backends if b not in offered]
    if unknown:
        raise SystemExit(f"unknown backend {', '.join(unknown)}; choose from {', '.join(offered)}")
    chosen, missing = [], []
    for backend in backends:
        for precision in precisions or ARTIFACTS:
            if precision in offered[backend] and ARTIFACTS.get(precision) in available_files:
                chosen.append((backend, precision))
            elif precisions is not None:
                missing.append(f"{backend} {precision}")
    if missing:
        raise SystemExit(f"not available for this bundle: {', '.join(missing)} (ONNX Runtime offers "
                         f"fp32, fp16; TensorRT fp32, fp16, int8; fp16 and int8 need their model files, "
                         f"made with python -m tools.make_precision_models)")
    return chosen


def report_bundle(bundle) -> dict:
    """What the report says about the bundle it measured. files, with each file's sha256, lets a
    release check that the report belongs to exactly the model files it ships."""
    return {"network": bundle.network, "dataset": bundle.dataset,
            "training_run": bundle.provenance["training_run"], "epoch": bundle.provenance["checkpoint"]["epoch"],
            "files": bundle.raw["files"]}


def render_markdown(report: dict) -> str:
    b = report["bundle"]
    names = list(report["reference"])
    lines = [f"# Benchmark: {b['network']} / {b['dataset']}", "",
             f"Training run `{b['training_run']}`, epoch {b['epoch']}. Date {report['date']}. "
             f"Deadline at {report['rate_hz']} Hz = {1000 / report['rate_hz']:.0f} ms per frame.", "",
             "Environment: " + ", ".join(f"{k} {v}" for k, v in report["environment"].items()), "",
             "## Accuracy", "",
             "| backend | precision | " + " | ".join(f"{n} (ref {report['reference'][n]:.2f})" for n in names)
             + " | result |",
             "|---|---|" + "---|" * len(names) + "---|"]
    for row in report["rows"]:
        if "error" in row:
            lines.append(f"| {row['backend']} | {row['precision']} | " + " | ".join("—" for _ in names)
                         + f" | FAIL: {row['error']} |")
            continue
        acc = row["accuracy"]
        cells = [f"{acc['metrics'][n]['value']:.2f} ({acc['metrics'][n]['delta']:+.2f}"
                 f"{'' if acc['metrics'][n]['pass'] else ' FAIL'})" for n in names]
        lines.append(f"| {row['backend']} | {row['precision']} | " + " | ".join(cells)
                     + f" | {'PASS' if acc['pass'] else 'FAIL'} |")
    lines += ["", "## Latency (ms, median / p95 / p99) and resources", "",
              "| backend | precision | " + " | ".join(STAGES) + " | FPS | deadline misses | peak GPU MB "
              "| peak RSS MB | load s | result |",
              "|---|---|" + "---|" * (len(STAGES) + 6)]
    measured = [row for row in report["rows"] if "error" not in row]
    for row in measured:
        lat = [f"{row['latency_ms'][s]['median']:.1f} / {row['latency_ms'][s]['p95']:.1f} / "
               f"{row['latency_ms'][s]['p99']:.1f}" for s in STAGES]
        lines.append(f"| {row['backend']} | {row['precision']} | " + " | ".join(lat)
                     + f" | {row['fps']:.1f} | {row['deadline_miss_rate'] * 100:.1f} % | {row['peak_gpu_mb']:.0f} "
                     f"| {row['peak_rss_mb']:.0f} | {row['load_s']:.1f} | "
                     f"{'PASS' if row['accuracy']['pass'] else 'FAIL'} |")
    depth = report.get("read_ahead", 0)
    total = (f"Frames read ahead {depth} deep: Total = wait for the frame + the library's "
             "three stages; read is the disk time, overlapped with the processing."
             if depth else "Total = disk read + the library's three stages.")
    lines += ["", f"{measured[0]['frames'] if measured else 0} test frames, batch size 1. "
              f"{total} FPS = 1000 / mean total.", "",
              "Backend options:"]
    for row in measured:
        options = ", ".join(f"{k}={v}" for k, v in row.get("backend_options", {}).items() if k != "device_id")
        lines.append(f"- {row['backend']} {row['precision']}: {options}")
    return "\n".join(lines) + "\n"


def environment() -> dict:
    import onnxruntime
    import tensorrt
    from radar_detector.backends.engine_cache import current_environment
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().split("\n")[0]
    return {"gpu": gpu, "cuda_runtime": current_environment(0)["cuda_runtime"], "cudnn": cudnn_version(),
            "onnxruntime": onnxruntime.__version__, "tensorrt": tensorrt.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "os": platform.platform()}


def cudnn_version() -> str | None:
    """The cuDNN that ONNX Runtime loads: the nvidia-cudnn pip package its CUDA extras install."""
    import importlib.metadata
    for dist in importlib.metadata.distributions():
        if (dist.metadata["Name"] or "").lower().startswith("nvidia-cudnn"):
            return dist.version
    return None


def machine_busy() -> list:
    """Reasons the machine is not quiet enough to measure on: other GPU processes above 1 GB,
    or a training run of this repository."""
    reasons = []
    smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    for line in filter(None, smi.splitlines()):
        pid, mem, name = [x.strip() for x in line.split(",", 2)]
        if int(pid) != os.getpid() and float(mem) > 1024:
            reasons.append(f"GPU process {pid} ({name}) uses {mem} MiB")
    ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    for line in ps.splitlines():
        if "train_tfftradnet.py" in line or ("celery" in line and "detection_vis_backend" in line):
            reasons.append(f"training process running: {line.strip()[:120]}")
    return reasons


def run_setting(bundle_dir: str, backend: str, precision: str, warmup_frames: int, rate_hz: float,
                limit: int | None, read_ahead: int = 2) -> dict:
    """One setting over the test frames, in this (child) process."""
    from tools.sources.read_ahead import read_ahead as read_frames_ahead
    from radar_detector import Detector
    from radar_detector.errors import EngineError
    from tools import metrics
    from tools.scoring.radial_scoring import radial_scores
    from tools.sources.radial_source import RadialSource

    with metrics.GpuMemoryPeak() as gpu:
        try:
            # TensorRT never builds here: a build inside a timed setting would distort its load time
            # and memory peak
            detector = Detector(bundle_dir, backend=backend, precision=precision, warmup_frames=warmup_frames,
                                **({"build_engine": False} if backend == "tensorrt" else {}))
        except EngineError as e:
            return {"backend": backend, "precision": precision, "result": "FAIL",
                    "error": f"{e}; build it first with: python -m tools.build_engine {bundle_dir}"}
        gt = np.load(ground_truth_path(bundle_dir), allow_pickle=True)
        sample_ids = [int(s) for s in gt["sample_ids"]]
        for sample, name in zip(sample_ids, gt["rd_files"]):
            if name != f"fft_{sample:06d}.npy":
                raise RuntimeError(f"ground truth lists {name} for sample {sample}; the frame source would read another file")
        n = min(limit, len(sample_ids)) if limit else len(sample_ids)
        times = {s: np.empty(n) for s in STAGES}
        frames = read_frames_ahead(RadialSource(sample_ids=sample_ids[:n]), read_ahead)
        try:
            results = []
            for k, frame in enumerate(frames):
                results += detector.detect(frame.data, frame_id=frame.frame_id, keep_candidates=True)
                t = detector.last_call
                times["read"][k], times["wait"][k] = frame.read_s * 1e3, frame.ready_s * 1e3
                times["preprocess"][k] = t.preprocess_s * 1e3
                times["inference"][k], times["postprocess"][k] = t.inference_s * 1e3, t.postprocess_s * 1e3
                times["total"][k] = (frame.ready_s + t.library_total_s) * 1e3
            results += detector.flush(keep_candidates=True)
        finally:
            # stops the read-ahead thread also when a frame fails
            frames.close()
        candidates = [r.candidates for r in results]
        freespace = [r.maps["freespace"] for r in results]
    scores = radial_scores(candidates, list(gt["box_labels"][:n]), freespace, list(gt["freespace"][:n]))
    return {"backend": backend, "precision": precision, "frames": n, "scores": scores,
            "latency_ms": {s: metrics.latency_summary(times[s]) for s in STAGES},
            "fps": metrics.fps(times["total"]), "deadline_miss_rate": metrics.deadline_miss_rate(times["total"], rate_hz),
            "peak_gpu_mb": gpu.peak_mb, "peak_rss_mb": metrics.peak_rss_mb(), "load_s": detector.load_seconds,
            "backend_options": detector.backend_options}


def _child(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run_setting(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", help="bundle folder")
    parser.add_argument("--settings", default=str(SETTINGS))
    parser.add_argument("--backends", default="onnx,tensorrt", help="comma-separated, from onnx,tensorrt")
    parser.add_argument("--precisions", help="comma-separated, from fp32,fp16,int8 (default: every precision "
                                             "each backend offers and the bundle has a file for)")
    parser.add_argument("--max-drop", type=float, help="allowed drop per metric, overriding the settings file")
    parser.add_argument("--rate-hz", type=float, help="sensor rate for the deadline (default from settings)")
    parser.add_argument("--limit", type=int, help="score only the first N test frames (accuracy then not comparable)")
    parser.add_argument("--read-ahead", type=int, default=2,
                        help="frames read from disk ahead of the processing (default 2; 0 = off)")
    parser.add_argument("--out", help="report folder (default: <bundle>_evaluation/benchmark/<date>)")
    parser.add_argument("--force", action="store_true", help="run even if the machine is busy")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from radar_detector.bundle import load_bundle
    bundle = load_bundle(args.bundle)
    reference = (bundle.provenance.get("reference_accuracy") or {}).get("metrics")
    if not reference:
        sys.exit("the bundle has no reference_accuracy; export it without --skip-reference first")
    busy = machine_busy()
    if busy and not args.force:
        sys.exit("machine busy, timings would be distorted:\n  " + "\n  ".join(busy) + "\n(--force to run anyway)")

    chosen = settings(args.backends.split(","), args.precisions.split(",") if args.precisions else None,
                      set(bundle.raw["files"]))
    config = json.loads(Path(args.settings).read_text())
    rate_hz = args.rate_hz or config["rate_hz"]
    max_drop = resolve_max_drop(config, bundle.network, bundle.dataset, list(reference), args.max_drop)
    rows = []
    context = multiprocessing.get_context("spawn")
    for backend, precision in chosen:
        print(f"\n{datetime.datetime.now():%H:%M:%S} {backend} {precision} ...", flush=True)
        with context.Pool(1) as pool:
            row = pool.apply(_child, ((str(bundle.folder), backend, precision,
                                       config.get("warmup_frames", 10), rate_hz, args.limit,
                                       args.read_ahead),))
        rows.append(row)
        if "error" in row:
            print(f"  FAIL: {row['error']}", flush=True)
            continue
        row["accuracy"] = evaluate_row(row.pop("scores"), reference, max_drop)
        row["result"] = "PASS" if row["accuracy"]["pass"] else "FAIL"
        print(f"  total median {row['latency_ms']['total']['median']:.1f} ms, {row['fps']:.1f} FPS, "
              f"{row['result']}", flush=True)

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(args.out) if args.out else benchmark_dir(bundle.folder) / stamp
    out.mkdir(parents=True, exist_ok=True)
    report = {"bundle": report_bundle(bundle), "reference": reference, "max_drop": max_drop, "rate_hz": rate_hz, "limit": args.limit,
              "environment": environment(), "read_ahead": args.read_ahead, "date": stamp, "rows": rows}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_markdown(report))
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
