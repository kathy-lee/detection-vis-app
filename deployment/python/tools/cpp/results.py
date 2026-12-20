"""Reads the files a run of the C++ benchmark (cpp_benchmark) leaves, into the Python library's
result type, so that one scoring and one set of statistics serve both libraries.

    <folder>/run.json                  what ran, and the times of every input frame
    <folder>/<recording>/results.json  one entry per result, in the order they came
    <folder>/<recording>/detections.npy, candidates.npy, map.<name>.npy

An entry gives the rows of its detections and candidates as [first, one past the last]; a map
file holds the map of every result, one after the other."""
import json
from pathlib import Path

import numpy as np

from radar_detector.results import DetectionResult, StageTimes

STAGE_KEYS = ("preprocess_ms", "inference_ms", "postprocess_ms")


def _recording(folder: Path, times: dict) -> tuple[list, list]:
    listed = json.loads((folder / "results.json").read_text())
    fields = listed["detection_fields"]
    detections = np.load(folder / "detections.npy")
    candidates = np.load(folder / "candidates.npy") if (folder / "candidates.npy").exists() else None
    maps = {name: np.load(folder / f"map.{name}.npy") for name in listed["maps"]}
    results, emitted_at = [], []
    for k, entry in enumerate(listed["results"]):
        first, last = entry["detections"]
        rows = [dict(zip(fields, row)) for row in detections[first:last].tolist()]
        for row in rows:
            row["class_id"] = int(row["class_id"])
        at = entry["emitted_at"]
        # the stages of the call that returned the result; a flushed one was completed by no frame
        stages = (0.0, 0.0, 0.0) if at is None else tuple(times[key][at] / 1e3 for key in STAGE_KEYS)
        kept = None if entry["candidates"] is None else candidates[entry["candidates"][0]:entry["candidates"][1]]
        results.append(DetectionResult(
            frame_id=entry["frame_id"], timestamp=entry["timestamp_s"], detections=rows,
            maps={name: stack[k] for name, stack in maps.items()}, stage_times=StageTimes(*stages),
            candidates=kept, source_frame_ids=entry["source_frame_ids"], delay_frames=entry["delay_frames"],
            n_predictions=entry["n_predictions"], partial=entry["partial"]))
        emitted_at.append(at)
    return results, emitted_at


def load_run(folder) -> tuple[dict, dict]:
    """(run, results): run.json as a dict, and {recording: [DetectionResult]} in feeding order.
    Added to run: "emitted_at" {recording: [the input frame, counted over the whole run, whose
    call returned each result; None for a result from flush()]}."""
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text())
    results, run["emitted_at"] = {}, {}
    for recording in run["recordings"]:
        name = recording["name"]
        results[name], run["emitted_at"][name] = _recording(folder / name, run["frames"])
    return run, results
