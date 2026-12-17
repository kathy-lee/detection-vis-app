"""Benchmark a bundle's settings (backend x precision) on the test recordings of its dataset:
latency per stage, FPS, deadline misses at the sensor rate, peak GPU and CPU memory, and
accuracy against the bundle's reference_accuracy, with one verdict for accuracy ("result" in
report.json) and one for speed ("meets_deadline"). For a window model also the delay of each
result in frames, its age when it comes out, and the bundle's temporal setting.
Writes report.json and report.md.

    cd deployment/python && uv run python -m tools.benchmark BUNDLE [--backends onnx,tensorrt]
        [--precisions fp32,fp16,int8] [--window-store host|device]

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

from tools.evaluations.paths import benchmark_dir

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
            "files": bundle.raw["files"], "temporal": bundle.raw.get("temporal")}


def _summary(s: dict | None) -> str:
    """median / p95 / p99, or a dash when nothing was measured (e.g. no inference call ran)."""
    return "—" if s is None else f"{s['median']:.1f} / {s['p95']:.1f} / {s['p99']:.1f}"


def temporal_line(temporal: dict, window_store: str | None) -> str:
    covers = temporal["covers"] if temporal["covers"] == "all" else ",".join(str(c) for c in temporal["covers"])
    parts = [f"window {temporal['window']}", f"stride {temporal['stride']}", f"covers {covers}"]
    if temporal.get("combine"):
        parts.append(f"combine {temporal['combine']}")
    parts.append(f"fill {temporal['fill']}")
    if temporal.get("frame_period_s"):
        parts.append(f"frame period {temporal['frame_period_s'] * 1000:.1f} ms")
    if window_store:
        parts.append(f"window store {window_store}")
    return "Temporal: " + ", ".join(parts) + "."


def render_markdown(report: dict) -> str:
    b = report["bundle"]
    names = list(report["reference"])
    rate = report["rate_hz"]
    deadline = f"{1000 / rate:.1f}" if rate >= 10 else f"{1000 / rate:.0f}"
    temporal = b.get("temporal", report.get("temporal"))
    limits = f"Deadline at {rate:g} Hz = {deadline} ms per frame."
    if report.get("max_drop"):
        drops = ", ".join(f"{name} {drop:.1f}" for name, drop in report["max_drop"].items())
        limits += (" Accuracy acceptance criterion = no metric is further below its reference (ref) than "
                   f"allowed, in points: {drops}.")
    day, _, time_of_day = report["date"].partition("_")
    benchmarked = f"{day} at {time_of_day.replace('-', ':')}" if time_of_day else day
    lines = [f"# Benchmark: {b['network']} / {b['dataset']}", "",
             f"Training run `{b['training_run']}`, epoch {b['epoch']}. Benchmark run on {benchmarked}.", "", limits, ""]
    if temporal:
        lines += [temporal_line(temporal, report.get("window_store")), ""]
    lines += ["Environment: " + ", ".join(f"{k} {v}" for k, v in report["environment"].items()), "",
             "## Accuracy", "",
             "| backend | precision | " + " | ".join(f"{n} (ref {report['reference'][n]:.2f})" for n in names)
             + " | meets accuracy |",
             "|---|---|" + "---|" * len(names) + "---|"]
    for row in report["rows"]:
        if "error" in row:
            lines.append(f"| {row['backend']} | {row['precision']} | " + " | ".join("—" for _ in names)
                         + f" | not measured: {row['error']} |")
            continue
        acc = row["accuracy"]
        cells = [f"{acc['metrics'][n]['value']:.2f} ({acc['metrics'][n]['delta']:+.2f}"
                 f"{'' if acc['metrics'][n]['pass'] else ', too low'})" for n in names]
        lines.append(f"| {row['backend']} | {row['precision']} | " + " | ".join(cells)
                     + f" | {'yes' if acc['pass'] else 'no'} |")
    lines += ["", "## Latency (ms, median / p95 / p99) and resource usage", "",
              "Whether the PC can keep up with the sensor: how long it works on one input frame, stage by "
              "stage, and how much memory that takes.", "",
              "| backend | precision | " + " | ".join(STAGES) + " | library | FPS | deadline misses "
              "| peak GPU MB | peak RSS MB | load s | meets deadline |",
              "|---|---|" + "---|" * (len(STAGES) + 7)]
    measured = [row for row in report["rows"] if "error" not in row]
    for row in measured:
        lat = [_summary(row["latency_ms"][s]) for s in STAGES] + [_summary(row.get("library_ms"))]
        lines.append(f"| {row['backend']} | {row['precision']} | " + " | ".join(lat)
                     + f" | {row['fps']:.1f} | {row['deadline_miss_rate'] * 100:.1f} % | {row['peak_gpu_mb']:.0f} "
                     f"| {row['peak_rss_mb']:.0f} | {row['load_s']:.1f} | "
                     f"{row.get('meets_deadline') or '—'} |")
    depth = report.get("read_ahead", 0)
    following = "1 following frame is" if depth == 1 else f"up to {depth} following frames are"
    setup = f"{measured[0]['frames'] if measured else 0} test frames, batch size 1."
    if depth:
        setup += f" While one frame is processed, {following} already read from disk."
        wait = 'Shorter than "read" if the frame was already read in advance.'
    else:
        wait = "Here this is the disk read, because no frame is read in advance."
    lines += ["", setup, "",
              "- **read**: reading the frame from disk.",
              f"- **wait**: waiting for the frame. {wait}",
              "- **preprocess, inference, postprocess**: the library's three stages.",
              '- **total**: "wait" + the library\'s three stages.',
              "- **library**: the library's three stages alone, without the disk.",
              '- **FPS**: 1000 / the average "total" over all frames.',
              '- **deadline misses**: share of frames whose "library" time is over the deadline. The disk is left out '
              "because a live sensor does not read from it.",
              "- **peak GPU MB, peak RSS MB**: the most GPU and CPU memory the process used (RSS = resident set size).",
              "- **load s**: seconds to create the detector, including warm-up.",
              '- **meets deadline**: whether this PC keeps up with the sensor, judged by the "library" time:',
              "  - **yes**: the 99th percentile is within the deadline.",
              "  - **with buffering**: some frames miss the deadline, but the average over all frames is within it. "
              "The PC catches up after a slow frame if waiting frames are buffered.",
              "  - **no**: the average is over the deadline, so the PC falls further and further behind.", ""]
    if temporal:
        lines += ['"inference", "postprocess", "total" and "library" count only the frames on which the network runs. '
                  'The other times, "FPS" and "deadline misses" count every input frame.', "",
                  "## Age of the results", "",
                  "How old a detection is when you receive it: the time since the sensor delivered the frame "
                  'it describes. "Delay frames" = how many newer frames had arrived by then.', "",
                  "| backend | precision | delay frames (median / max) | result age ms (median / p95 / p99) |",
                  "|---|---|---|---|"]
        for row in measured:
            delay = row.get("delay_frames")
            delay_cell = "—" if delay is None else f"{delay['median']:g} / {delay['max']}"
            lines.append(f"| {row['backend']} | {row['precision']} | {delay_cell} | "
                         f"{_summary(row.get('result_ms'))} |")
        period_ms = (temporal.get("frame_period_s") or 1.0 / rate) * 1e3
        lines += ["", f'result age = delay frames × {period_ms:.1f} ms + "total" of the frame that completed the '
                  "window", ""]
        if any(row.get("meets_deadline") == "no" for row in measured):
            lines += ['If "meets deadline" is "no", the PC is too slow for a live sensor: the results come later and '
                      "later, and their real age is higher than shown here.", ""]
    lines += ["Backend options:"]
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


def sensor_rate(cli_rate_hz: float | None, temporal: dict | None, config: dict) -> float:
    """The rate the deadline is set by: the command line's, else the bundle's frame period,
    else the settings file's."""
    if cli_rate_hz:
        return cli_rate_hz
    if temporal and temporal.get("frame_period_s"):
        return 1.0 / temporal["frame_period_s"]
    return config["rate_hz"]


def run_setting(bundle_dir: str, backend: str, precision: str, warmup_frames: int, rate_hz: float,
                limit: int | None, read_ahead: int = 2, window_store: str = "host") -> dict:
    """One setting over the test recordings, in this (child) process. Each recording starts
    with reset() and ends with flush(), so no window joins two recordings.

    Read, wait and preprocess count every input frame. Inference, postprocess, total (wait + the
    library's time for the call) and library count only the calls in which inference ran: a
    window model with a stride only stores most frames, and their times would hide the others.
    FPS, deadline misses and library_mean_ms are over every input frame. Per result emitted
    by detect(): its delay in frames and its result time, from the described frame's arrival to
    its emission (delay x frame period + the completing call's total); results from flush()
    are scored but not timed, as no later frame completed them."""
    from radar_detector import Detector
    from radar_detector.errors import EngineError
    from tools import evaluations, metrics
    from tools.sources.read_ahead import read_ahead as read_frames_ahead

    with metrics.GpuMemoryPeak() as gpu:
        try:
            # TensorRT never builds here: a build inside a timed setting would distort its load time
            # and memory peak
            detector = Detector(bundle_dir, backend=backend, precision=precision, warmup_frames=warmup_frames,
                                window_store=window_store,
                                **({"build_engine": False} if backend == "tensorrt" else {}))
        except EngineError as e:
            return {"backend": backend, "precision": precision, "result": "FAIL",
                    "error": f"{e}; build it first with: python -m tools.build_engine {bundle_dir}"}
        bundle = detector.bundle
        evaluation = evaluations.evaluation_for(bundle.network, bundle.dataset)
        period_ms = (bundle.temporal.frame_period_s or 1.0 / rate_hz) * 1e3
        per_frame = {s: [] for s in ("read", "wait", "preprocess", "total", "library")}
        per_call = {s: [] for s in ("inference", "postprocess", "total", "library")}
        delays, result_ms, results = [], [], {}
        for name, source in evaluation.recordings(bundle_dir, limit):
            detector.reset()
            played = results.setdefault(name, [])
            frames = read_frames_ahead(source, read_ahead)
            try:
                for frame in frames:
                    emitted = detector.detect(frame.data, frame_id=frame.frame_id, seq=frame.seq,
                                              keep_candidates=True)
                    t = detector.last_call
                    total = (frame.ready_s + t.library_total_s) * 1e3
                    per_frame["read"].append(frame.read_s * 1e3)
                    per_frame["wait"].append(frame.ready_s * 1e3)
                    per_frame["preprocess"].append(t.preprocess_s * 1e3)
                    per_frame["total"].append(total)
                    per_frame["library"].append(t.library_total_s * 1e3)
                    if t.inference_s > 0:
                        per_call["inference"].append(t.inference_s * 1e3)
                        per_call["postprocess"].append(t.postprocess_s * 1e3)
                        per_call["total"].append(total)
                        per_call["library"].append(t.library_total_s * 1e3)
                    for r in emitted:
                        delays.append(r.delay_frames)
                        result_ms.append(r.delay_frames * period_ms + total)
                    played += emitted
            finally:
                # stops the read-ahead thread also when a frame fails
                frames.close()
            played += detector.flush(keep_candidates=True)
    scores = evaluation.score(bundle_dir, results, limit)
    times = {**per_frame, **per_call}  # total and library: the calls with inference
    library_ms = metrics.latency_summary(times["library"]) if times["library"] else None
    library_mean_ms = float(np.mean(per_frame["library"]))
    return {"backend": backend, "precision": precision, "frames": len(per_frame["total"]), "scores": scores,
            "window_store": window_store if bundle.temporal.window > 1 else None,
            "latency_ms": {s: metrics.latency_summary(times[s]) if times[s] else None for s in STAGES},
            "library_ms": library_ms, "library_mean_ms": library_mean_ms,
            "meets_deadline": metrics.meets_deadline(library_ms["p99"], library_mean_ms, rate_hz) if library_ms else None,
            "delay_frames": {"median": float(np.median(delays)), "max": int(max(delays))} if delays else None,
            "result_ms": metrics.latency_summary(result_ms) if result_ms else None,
            "fps": metrics.fps(per_frame["total"]),
            "deadline_miss_rate": metrics.deadline_miss_rate(per_frame["library"], rate_hz),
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
    parser.add_argument("--rate-hz", type=float, help="sensor rate for the deadline (default: 1 / the bundle's "
                                                      "frame period, else the settings file)")
    parser.add_argument("--window-store", choices=("host", "device"), default="host",
                        help="where a window model keeps its frames (default host; single-frame bundles ignore it)")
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
    temporal = bundle.raw.get("temporal")
    rate_hz = sensor_rate(args.rate_hz, temporal, config)
    max_drop = resolve_max_drop(config, bundle.network, bundle.dataset, list(reference), args.max_drop)
    rows = []
    context = multiprocessing.get_context("spawn")
    for backend, precision in chosen:
        print(f"\n{datetime.datetime.now():%H:%M:%S} {backend} {precision} ...", flush=True)
        with context.Pool(1) as pool:
            row = pool.apply(_child, ((str(bundle.folder), backend, precision,
                                       config.get("warmup_frames", 10), rate_hz, args.limit,
                                       args.read_ahead, args.window_store),))
        rows.append(row)
        if "error" in row:
            print(f"  not measured: {row['error']}", flush=True)
            continue
        row["accuracy"] = evaluate_row(row.pop("scores"), reference, max_drop)
        row["result"] = "PASS" if row["accuracy"]["pass"] else "FAIL"
        print(f"  total {_summary(row['latency_ms']['total'])} ms (median / p95 / p99), {row['fps']:.1f} FPS, "
              f"meets accuracy: {'yes' if row['accuracy']['pass'] else 'no'}, "
              f"meets deadline: {row['meets_deadline'] or '—'}", flush=True)

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(args.out) if args.out else benchmark_dir(bundle.folder) / stamp
    out.mkdir(parents=True, exist_ok=True)
    report = {"bundle": report_bundle(bundle), "reference": reference, "max_drop": max_drop, "rate_hz": rate_hz, "limit": args.limit,
              "environment": environment(), "read_ahead": args.read_ahead, "temporal": temporal,
              "window_store": args.window_store if temporal else None, "date": stamp, "rows": rows}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_markdown(report))
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
