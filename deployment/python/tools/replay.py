"""Replay a recorded RADIal sequence through a bundle, at a given frame rate or as fast as
possible; print each frame's detections and stage times, and log them as JSON lines.

    uv run --project deployment/python python -m tools.replay BUNDLE --fps 5 --log replay.jsonl

The replay starts when the first frame has been read; frame k is started no earlier than
start + k / fps. A frame that starts after its slot is marked late; no frame is skipped."""
import argparse
import json
import logging
import time

from tools.sources.radial_source import RadialSource

DEFAULT_SEQUENCE = "RECORD@2020-11-22_12.45.05"  # the first of RADIal's test sequences


def _line(frame_id, result, record):
    dets = "  ".join(f"r={d['range_m']:.1f}m az={d['azimuth_deg']:.1f}° s={d['score']:.2f}"
                     for d in result.detections[:3])
    more = " …" if len(result.detections) > 3 else ""
    late = "  LATE" if record["late"] else ""
    return (f"frame {frame_id}  {len(result.detections)} det  read {record['read_ms']:.1f} "
            f"pre {record['preprocess_ms']:.1f} inf {record['inference_ms']:.1f} "
            f"post {record['postprocess_ms']:.1f} total {record['total_ms']:.1f} ms{late}  {dets}{more}")


def run_replay(detector, frames, fps, log_path, clock=time.perf_counter, sleep=time.sleep, out=print):
    """frames: an iterable of Frame. Returns the per-frame records."""
    records = []
    log = open(log_path, "w") if log_path else None
    try:
        start = None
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
            result = detector.detect(frame.data, frame_id=frame.frame_id, timestamp=timestamp)
            t = result.stage_times
            record = {"frame_id": frame.frame_id, "timestamp": timestamp, "late": late,
                      "read_ms": frame.read_s * 1e3, "preprocess_ms": t.preprocess_s * 1e3,
                      "inference_ms": t.inference_s * 1e3, "postprocess_ms": t.postprocess_s * 1e3,
                      "total_ms": (frame.read_s + t.library_total_s) * 1e3,
                      "detections": result.detections}
            records.append(record)
            out(_line(frame.frame_id, result, record))
            if log:
                log.write(json.dumps(record) + "\n")
    finally:
        if log:
            log.close()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", help="bundle folder")
    parser.add_argument("--sequence", default=DEFAULT_SEQUENCE, help=f"RADIal sequence (default {DEFAULT_SEQUENCE})")
    pace = parser.add_mutually_exclusive_group()
    pace.add_argument("--fps", type=float, default=5.0,
                      help="replay rate in frames per second (default 5, RADIal's radar rate, FFTRadNet paper Table 5)")
    pace.add_argument("--max-speed", action="store_true", help="no pacing: each frame as soon as the last is done")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    parser.add_argument("--log", help="JSON-lines log file")
    parser.add_argument("--limit", type=int, help="stop after this many frames")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from radar_detector import Detector
    detector = Detector(args.bundle, precision=args.precision)
    print(f"loaded {args.bundle} ({args.precision}) in {detector.load_seconds:.2f} s")
    source = RadialSource(sequence=args.sequence)
    frames = iter(source)
    if args.limit:
        frames = (f for _, f in zip(range(args.limit), frames))
    records = run_replay(detector, frames, None if args.max_speed else args.fps, args.log)
    late = sum(r["late"] for r in records)
    print(f"{len(records)} frames of {args.sequence}, {late} late")


if __name__ == "__main__":
    main()
