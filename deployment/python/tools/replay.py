"""Replay a recorded test sequence through a bundle, at a given frame rate or as fast as
possible; print each result with the frame it describes, its delay, its detections and the
stage times of the call that returned it, and log the results as JSON lines.

    cd deployment/python && uv run python -m tools.replay BUNDLE --fps 5 --log replay.jsonl

The replay starts when the first frame has been read; frame k is started no earlier than
start + k / fps. A frame that starts after its slot is marked late; no frame is skipped. A
window model returns nothing while its window fills and may then return several frames at
once; what is still pending at the end is returned by flush() and marked flushed."""
import argparse
import json
import logging
import time

from tools.sources.read_ahead import read_ahead


def _line(result, record):
    detections = result.detections
    dets = "  ".join(f"r={d['range_m']:.1f}m az={d['azimuth_deg']:.1f}° s={d['score']:.2f}"
                     for d in detections[:3])
    more = " …" if len(detections) > 3 else ""
    if record["flushed"]:
        return f"frame {result.frame_id} (delay {result.delay_frames}, flushed)  {len(detections)} det  {dets}{more}"
    late = "  LATE" if record["late"] else ""
    return (f"frame {result.frame_id} (delay {result.delay_frames})  {len(detections)} det  "
            f"read {record['read_ms']:.1f} wait {record['wait_ms']:.1f} "
            f"pre {record['preprocess_ms']:.1f} inf {record['inference_ms']:.1f} "
            f"post {record['postprocess_ms']:.1f} total {record['total_ms']:.1f} ms{late}  {dets}{more}")


def run_replay(detector, frames, fps, log_path, clock=time.perf_counter, sleep=time.sleep, out=print):
    """frames: an iterable of Frame. Returns one record per result, in the order returned; the
    stage times are those of the call that returned it (none for flushed results)."""
    records = []
    log = open(log_path, "w") if log_path else None

    def emit(result, record):
        records.append(record)
        out(_line(result, record))
        if log:
            log.write(json.dumps(record) + "\n")

    try:
        start = None
        n_frames = n_late = 0
        for k, frame in enumerate(frames):
            now = clock()
            if start is None:
                # the replay starts when the first frame is ready, so its own read does not
                # count against its slot; one clock reading for both keeps its wait exactly 0
                start = now
            late = False
            if fps:
                slot = start + k / fps
                wait = slot - now
                if wait > 0:
                    sleep(wait)
                late = wait < -1e-9
            timestamp = clock() - start
            results = detector.detect(frame.data, frame_id=frame.frame_id, timestamp=timestamp, seq=frame.seq)
            t = detector.last_call
            n_frames, n_late = n_frames + 1, n_late + late
            call = {"input_frame_id": frame.frame_id, "input_timestamp": timestamp, "late": late,
                    "read_ms": frame.read_s * 1e3, "wait_ms": frame.ready_s * 1e3,
                    "preprocess_ms": t.preprocess_s * 1e3,
                    "inference_ms": t.inference_s * 1e3, "postprocess_ms": t.postprocess_s * 1e3,
                    "total_ms": (frame.ready_s + t.library_total_s) * 1e3}
            for r in results:
                emit(r, {"frame_id": r.frame_id, "timestamp": r.timestamp, "delay_frames": r.delay_frames,
                         "flushed": False, **call, "detections": r.detections})
        for r in detector.flush():
            emit(r, {"frame_id": r.frame_id, "timestamp": r.timestamp, "delay_frames": r.delay_frames,
                     "flushed": True, "detections": r.detections})
        out(f"{n_frames} frames in, {len(records)} results out, {n_late} frames late")
    finally:
        if log:
            log.close()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", help="bundle folder")
    parser.add_argument("--sequence", help="test sequence (default: the dataset's first test sequence)")
    pace = parser.add_mutually_exclusive_group()
    pace.add_argument("--fps", type=float,
                      help="replay rate in frames per second (default: 1 / the bundle's frame period, else 5, "
                           "RADIal's radar rate, FFTRadNet paper Table 5)")
    pace.add_argument("--max-speed", action="store_true", help="no pacing: each frame as soon as the last is done")
    parser.add_argument("--backend", default="onnx", choices=["onnx", "tensorrt"])
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "int8"],
                        help="int8 on tensorrt only")
    parser.add_argument("--window-store", choices=("host", "device"), default="host",
                        help="where a window model keeps its frames (default host)")
    parser.add_argument("--read-ahead", type=int, default=2,
                        help="frames read from disk ahead of the processing (default 2; 0 = off)")
    parser.add_argument("--log", help="JSON-lines log file, one line per result")
    parser.add_argument("--limit", type=int, help="stop after this many frames")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from radar_detector import Detector
    from tools.evaluations import evaluation_for
    detector = Detector(args.bundle, backend=args.backend, precision=args.precision, window_store=args.window_store)
    print(f"loaded {args.bundle} ({args.backend} {args.precision}) in {detector.load_seconds:.2f} s")
    period = detector.bundle.temporal.frame_period_s
    fps = None if args.max_speed else args.fps or (1.0 / period if period else 5.0)
    source = evaluation_for(detector.bundle.network, detector.bundle.dataset).replay_frames(args.sequence)
    frames = read_ahead(source, args.read_ahead)
    try:
        if args.limit:
            limited = (f for _, f in zip(range(args.limit), frames))
        else:
            limited = frames
        run_replay(detector, limited, fps, args.log)
    finally:
        frames.close()


if __name__ == "__main__":
    main()
