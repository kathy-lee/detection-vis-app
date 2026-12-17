"""Runs frames through a network module, the temporal layer and an inference callable.

Per frame: gap check, preprocessing into the window store, and, when the scheduler says so,
one inference call on the window. The aligner turns the call's outputs into per-frame results.

The inference callable is anything that maps the window to the network outputs (a GPU
backend, or PyTorch for a reference), so the same path serves deployment and evaluation.
No backend is imported here."""
import logging
import time

import numpy as np

from radar_detector.errors import BackendError, BundleError
from radar_detector.results import DetectionResult, StageTimes
from radar_detector.temporal.aligner import Aligner
from radar_detector.temporal.contract import check_output_kind
from radar_detector.temporal.gaps import GapDetector
from radar_detector.temporal.scheduler import Scheduler

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, module, preprocessing: dict, postprocessing: dict, contract, store, run):
        """module: the network module (see radar_detector.networks). store: a window store.
        run: window -> dict of output arrays on the host."""
        check_output_kind(contract, module.OUTPUT_KIND)
        if contract.combine == "nms" and not hasattr(module, "merge_detections"):
            raise BundleError("temporal: combine 'nms' needs the network module's merge_detections, "
                              "which this module does not have")
        if contract.window > 1 and module.WINDOW_AXIS is None:
            raise BundleError(f"temporal: window {contract.window}, but the network module takes a single "
                              "frame (no window axis)")
        self.module, self.preprocessing, self.postprocessing = module, preprocessing, postprocessing
        self.contract, self.store, self.run = contract, store, run
        self.gaps = GapDetector(contract.frame_period_s)
        self.scheduler, self.aligner = Scheduler(contract), Aligner(contract)
        # frames are needed until every result naming them as a source is emitted: a pending
        # frame is at most window + stride behind, its sources at most window before it
        self._keep = 2 * contract.window + contract.stride
        self.last_call = StageTimes(0.0, 0.0, 0.0)
        self._last_inference_s = 0.0
        self._restart(after_gap=False)

    def _restart(self, after_gap):
        self.scheduler.reset()
        self.aligner.reset(after_gap=after_gap)
        self.store.reset()
        self._frames, self._count = {}, 0

    def reset(self) -> None:
        """Drops the window and pending results; the next frame starts a new stream."""
        self.gaps.reset()
        self._restart(after_gap=False)

    def break_stream(self) -> None:
        """The next frame is treated as following a gap, e.g. after a frame was rejected."""
        self.gaps.break_stream()

    def detect(self, frame, frame_id, timestamp=None, seq=None, keep_candidates=False,
               started: float | None = None) -> list:
        """started: time.perf_counter() when the caller began with this frame, so its checks
        count as preprocessing; default now."""
        t0 = time.perf_counter() if started is None else started
        out = []
        if self.gaps.is_gap(seq, timestamp):
            if self.contract.window > 1:
                logger.warning("Gap before frame %r (seq %s, timestamp %s s): the window of %d frames starts again",
                               frame_id, seq, timestamp, self.contract.window)
            out += self._results(self.aligner.flush(at_gap=True), 0.0, keep_candidates)
            self._restart(after_gap=True)
        index = self._count
        self._count += 1
        self._frames[index] = (frame_id, timestamp)
        self._frames.pop(index - self._keep, None)
        slot = self.module.preprocess(frame, self.preprocessing, self.store.slot)
        self.store.push(slot)
        t1 = time.perf_counter()
        end = self.scheduler.push()
        if end is None:
            self.last_call = StageTimes(t1 - t0, 0.0, 0.0)
            return out
        outputs = self.run(self.store.input())
        for name, value in outputs.items():
            # an FP16 overflow would otherwise read as "nothing detected"
            if not np.isfinite(value).all():
                raise BackendError(f"non-finite values in network output {name!r} (window ending at frame {frame_id})")
        t2 = time.perf_counter()
        self._last_inference_s = t2 - t1
        emitted = self.aligner.add_call(end, self._call_values(outputs))
        results = self._results(emitted, t1 - t0, keep_candidates)
        t3 = time.perf_counter()
        self.last_call = StageTimes(t1 - t0, t2 - t1, t3 - t2)
        return out + results

    def flush(self, keep_candidates=False) -> list:
        """Emits every pending frame, then resets. The end of a recording alone does not make
        them partial; a frame that was rejected or failed just before it does."""
        results = self._results(self.aligner.flush(at_gap=self.gaps.broken), 0.0, keep_candidates)
        self.reset()
        return results

    def _call_values(self, outputs):
        """Window position -> what the aligner keeps: the position's output maps, or for a
        detections module its post-processed (detections, maps, candidates, seconds)."""
        values = {}
        for position in self.contract.covers:
            share = self.module.frame_outputs(outputs, position)
            if self.module.OUTPUT_KIND == "maps":
                values[position] = share
            else:
                start = time.perf_counter()
                detections, maps, candidates = self.module.postprocess(share, self.postprocessing)
                maps = {name: np.array(value, copy=True) for name, value in maps.items()}
                values[position] = [(detections, maps, candidates, time.perf_counter() - start)]
        return values

    def _postprocess(self, value):
        """-> detections, maps, candidates, seconds."""
        if self.module.OUTPUT_KIND == "maps":
            start = time.perf_counter()
            detections, maps, candidates = self.module.postprocess(value, self.postprocessing)
            maps = {name: np.array(v, copy=True) for name, v in maps.items()}
            return detections, maps, candidates, time.perf_counter() - start
        if len(value) == 1:
            return value[0]
        start = time.perf_counter()
        detections = self.module.merge_detections([d for part in value for d in part[0]], self.postprocessing)
        found = [part[2] for part in value if part[2] is not None]
        candidates = np.concatenate(found) if found else None
        seconds = sum(part[3] for part in value) + time.perf_counter() - start
        return detections, value[-1][1], candidates, seconds

    def _results(self, emitted, preprocess_s, keep_candidates):
        out, current = [], self._count - 1
        for a in emitted:
            detections, maps, candidates, post_s = self._postprocess(a.value)
            frame_id, timestamp = self._frames[a.index]
            sources = [self._frames[i][0] for i in range(a.first_source, a.last_source + 1)]
            out.append(DetectionResult(
                frame_id=frame_id, timestamp=timestamp, detections=detections, maps=maps,
                stage_times=StageTimes(preprocess_s, self._last_inference_s, post_s),
                candidates=candidates if keep_candidates else None, source_frame_ids=sources,
                delay_frames=current - a.index, n_predictions=a.n_predictions, partial=a.partial))
        return out
