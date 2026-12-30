"""A run folder in the layout cpp_benchmark writes, made by hand for the tests that read one:

    run.json                    what ran, and the times of every input frame
    <recording>/results.json    one entry per result
    <recording>/detections.npy  float64 (detections of all results, 6)
    <recording>/candidates.npy  float64 (candidates of all results, columns)
    <recording>/map.<name>.npy  the map of every result, one after the other"""
import json

import numpy as np

DETECTION_FIELDS = ["score", "class_id", "range_m", "azimuth_deg", "x_m", "y_m"]


def entry(frame_id, detections=(), candidates=None, maps=None, emitted_at=None, delay_frames=0,
          n_predictions=1, partial=False, source_frame_ids=None, timestamp_s=None) -> dict:
    """One result. detections: rows of DETECTION_FIELDS; emitted_at: the input frame, counted
    over the run, whose call returned it, None for a flushed one."""
    return {"frame_id": frame_id, "detections": [list(row) for row in detections], "candidates": candidates,
            "maps": maps or {}, "emitted_at": emitted_at, "delay_frames": delay_frames,
            "n_predictions": n_predictions, "partial": partial, "timestamp_s": timestamp_s,
            "source_frame_ids": [frame_id] if source_frame_ids is None else source_frame_ids}


def frame_times(read=2.0, wait=2.0, preprocess=1.0, inference=0.0, postprocess=0.0) -> dict:
    return {"read_ms": read, "wait_ms": wait, "preprocess_ms": preprocess, "inference_ms": inference,
            "postprocess_ms": postprocess}


def write_recording(folder, entries):
    folder.mkdir(parents=True)
    detections, candidates, listed = [], [], []
    with_candidates = any(e["candidates"] is not None for e in entries)
    for e in entries:
        item = {key: e[key] for key in ("frame_id", "timestamp_s", "delay_frames", "n_predictions", "partial",
                                        "emitted_at", "source_frame_ids")}
        item["flushed"] = e["emitted_at"] is None
        item["detections"] = [len(detections), len(detections) + len(e["detections"])]
        detections += e["detections"]
        if e["candidates"] is None:
            item["candidates"] = None
        else:
            rows = np.asarray(e["candidates"], np.float64).tolist()
            item["candidates"] = [len(candidates), len(candidates) + len(rows)]
            candidates += rows
        listed.append(item)
    np.save(folder / "detections.npy", np.asarray(detections, np.float64).reshape(len(detections), 6))
    columns = None
    if with_candidates:
        columns = next(np.asarray(e["candidates"]).shape[1] for e in entries if e["candidates"] is not None)
        np.save(folder / "candidates.npy", np.asarray(candidates, np.float64).reshape(len(candidates), columns))
    names = sorted(entries[0]["maps"]) if entries else []
    for name in names:
        np.save(folder / f"map.{name}.npy", np.stack([e["maps"][name] for e in entries]))
    (folder / "results.json").write_text(json.dumps(
        {"detection_fields": DETECTION_FIELDS, "candidate_columns": columns, "maps": names, "results": listed}))


def write_run(folder, recordings: dict, times: list, frames_per_recording: dict | None = None, **run):
    """recordings: {name: [entry(...)]}; times: one frame_times(...) per input frame of the run."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, entries in recordings.items():
        write_recording(folder / name, entries)
    counts = frames_per_recording or {name: len(entries) for name, entries in recordings.items()}
    record = {"library": "cpp", "library_version": "0.1.0", "precision": "fp32",
              "options": {"backend": "tensorrt", "tf32": False, "device_id": 0, "read_ahead": 2,
                          "warmup_frames": 10, "limit": None},
              "load_s": 2.5, "peak_rss_mb": 700.0,
              "recordings": [{"name": name, "frames": counts[name]} for name in recordings],
              "frames": {key: [t[key] for t in times] for key in frame_times()}, **run}
    (folder / "run.json").write_text(json.dumps(record))
    return folder
