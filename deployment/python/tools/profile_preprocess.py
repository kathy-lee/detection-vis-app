"""Time each step of T-FFTRadNet / RADIal preprocessing on real test frames, to see where the
preprocessing time goes. CPU only; the frames are read into memory first, so disk time is not
included.

    uv run python -m tools.profile_preprocess BUNDLE [--frames 100] [--repeats 3]

Steps: real_copy and imag_copy (the layout into the 32-channel network input), subtract and
divide (the per-channel normalisation), and whole (the library's preprocess as one call)."""
import argparse
import time

import numpy as np

from radar_detector.bundle import load_bundle
from radar_detector.networks.t_fftradnet import radial
from tools import metrics
from tools.evaluations.paths import ground_truth_path

STEPS = ("real_copy", "imag_copy", "subtract", "divide", "whole")


def time_steps(frames: list, constants: dict, repeats: int = 1) -> dict:
    """{step: latency summary in ms} over every frame and repeat."""
    mean, std = radial._channel_constants(constants)
    out = np.empty(radial.NETWORK_INPUT_SHAPE, np.float32)
    dst = out[0]
    times = {step: [] for step in STEPS}
    clock = time.perf_counter
    for _ in range(repeats):
        for frame in frames:
            t0 = clock()
            dst[:16] = frame.real.transpose(2, 0, 1)
            t1 = clock()
            dst[16:] = frame.imag.transpose(2, 0, 1)
            t2 = clock()
            np.subtract(dst, mean, out=dst)
            t3 = clock()
            np.divide(dst, std, out=dst)
            t4 = clock()
            radial.preprocess(frame, constants, out)
            t5 = clock()
            for step, (a, b) in zip(STEPS, ((t0, t1), (t1, t2), (t2, t3), (t3, t4), (t4, t5))):
                times[step].append((b - a) * 1e3)
    return {step: metrics.latency_summary(np.array(values)) for step, values in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle")
    parser.add_argument("--frames", type=int, default=100, help="test frames to time (about 17 MB each in memory)")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    from tools.sources.radial_source import RadialSource
    bundle = load_bundle(args.bundle)
    sample_ids = [int(s) for s in np.load(ground_truth_path(bundle.folder), allow_pickle=True)["sample_ids"]]
    frames = [f.data for f in RadialSource(sample_ids=sample_ids[:args.frames])]
    timings = time_steps(frames, bundle.preprocessing, args.repeats)
    print(f"{len(frames)} frames x {args.repeats} repeats, ms (median / p95 / p99):")
    for step, t in timings.items():
        print(f"  {step:10s} {t['median']:6.2f} / {t['p95']:6.2f} / {t['p99']:6.2f}")


if __name__ == "__main__":
    main()
