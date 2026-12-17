# radar_detector — standalone radar object detection

A Python library that runs an exported radar detection model on one frame at a time, outside
the web app: no database, no web UI, no training workers. A model is handed over as a
**bundle** folder; the library loads the bundle and needs nothing else.

```python
from radar_detector import Detector

detector = Detector("/path/to/bundle", backend="onnx", precision="fp16")
for sample in recording:  # sensor samples in acquisition order
    results = detector.detect(sample.data, frame_id=sample.frame_id,
                              timestamp=sample.timestamp, seq=sample.seq)
    for result in results:
        print(result.frame_id, result.delay_frames, result.detections)
for result in detector.flush():
    print(result.frame_id, result.delay_frames, result.detections)
```

- **One Detector per thread.** A Detector reuses its buffers for every frame, so it must not
  be called from two threads at once; for parallel use, create one Detector per thread.
- **Errors** are typed: `BundleError` (unknown format version, schema violation, changed
  files), `InputError` (wrong shape or dtype, NaN or infinity in the frame), `BackendError`
  (unknown backend or precision, CUDA provider not active, precision file missing),
  `EngineError` (TensorRT engine missing, stale or failed to build).
- **Logging** goes through Python's `logging`; the library never prints.

The graphics processing unit (GPU) backends support T-FFTRadNet on RADIal
(range-Doppler input) and T-RODNet on CRUW (range-azimuth input).

| backend | precisions |
|---|---|
| `onnx` (ONNX Runtime) | `fp32`, `fp16` |
| `tensorrt` (TensorRT) | `fp32`, `fp16`, `int8` |

FP32 runs with TF32 off on both, so it is true FP32. Each precision runs its own model file
in the bundle (`model.onnx`, `model_fp16.onnx`, `model_int8.onnx`), so both backends run the
same graph at a given precision; the graph input and outputs are FP32 in all three.

**TensorRT engines.** TensorRT compiles each model file into an engine for this GPU. The
first `Detector(..., backend="tensorrt")` for a precision builds it and keeps it in
`<bundle>/engine_cache/`; later ones load it. An engine is rebuilt when its model file, the GPU,
TensorRT or CUDA changes. `Detector(..., build_engine=False)` refuses to build and needs the
engine already made with `tools.build_engine` (below).

**Convolution algorithm choice.** How cuDNN picks each convolution's algorithm is set per
precision: `DEFAULT` for FP32, `HEURISTIC` for FP16. This was measured on this PC
(versions below); ONNX Runtime's own default, an exhaustive search, chose an FP32 algorithm
with a 19.6 GB workspace that was also 3× slower. Another GPU or ONNX Runtime version may
need a different choice: pass `Detector(..., conv_algo_search="EXHAUSTIVE" | "HEURISTIC" |
"DEFAULT")` and compare with the benchmark. Each benchmark report lists the options used.

## How it works

### 0.1.0: one frame in, one result out

Every `detect()` call runs the whole chain on the frame it was given. The model sees one frame
at a time, so nothing is kept between calls.

**`Detector(bundle_dir)`, once:** the bundle is read and checked, then the network module
(T-FFTRadNet/RADIal) and the backend (ONNX Runtime or TensorRT) are picked.

```mermaid
flowchart LR
    B[bundle.json<br/>+ model files] --> L[load_bundle<br/>schema + hashes]
    L --> M[network module<br/>module_for network, dataset]
    L --> K[backend<br/>ONNX Runtime or TensorRT]
```

**`detector.detect(frame)`, every frame:** the frame is checked, pre-processed, run through
the model and post-processed into one result.

```mermaid
flowchart LR
    F[frame] --> C[check<br/>shape, dtype, finite]
    C --> P[module.preprocess<br/>into a reused buffer]
    P --> R["backend.run(tensor)"]
    R --> Q[module.postprocess]
    Q --> D[DetectionResult<br/>for this frame]
```

### 0.2.0: a window of frames, results per frame

A model may now look at several consecutive frames at once (T-RODNet takes 16). The
`Detector` hands each frame to a `Pipeline`, which keeps the recent frames, decides when the
model runs, and turns each window's output back into per-frame results. The `temporal` block
in `bundle.json` says how: `window` (frames per model run), `stride` (new frames between
runs), `covers` (which frames of the window the output predicts) and `combine` (how
predictions of the same frame from different runs are merged).

```mermaid
flowchart TB
    F["detector.detect(frame, frame_id, timestamp, seq)"] --> C[check<br/>shape, dtype, finite]
    C --> G{GapDetector<br/>frame missing or<br/>time jumped?}
    G -- yes --> X[flush the old stream's results,<br/>start a new window]
    X --> P
    G -- no --> P[module.preprocess<br/>into the store's slot]
    P --> S[(window store<br/>host: CPU RAM<br/>device: GPU memory)]
    S --> SC{temporal settings<br/>does a window<br/>end on this frame?}
    SC -- "no (still filling,<br/>or between strides)" --> E["return [ ]"]
    SC -- yes --> R["backend.run(store.input())<br/>whole window, one call"]
    R --> A[Aligner<br/>spread the output onto its frames,<br/>combine overlaps: mean, max, nms, latest]
    A --> Q[module.postprocess<br/>for each frame now final]
    Q --> D["return [DetectionResult, ...]<br/>0, 1 or several, each naming its frame"]
```

What changes for the caller:

- `detect()` returns a **list**. While the first window fills it is empty; later it may hold
  results for earlier frames (`DetectionResult.delay_frames` says how far back).
- `flush()` returns pending results and resets the detector. Use `reset()` to discard
  pending results and start a fresh recording.
- Each result also says how many model runs predicted its frame (`n_predictions`) and whether
  a gap reduced the available predictions or padding was used (`partial`). Natural
  recording boundaries alone do not mark a result partial.
- A single-frame bundle (window 1, as T-FFTRadNet) takes the same path and still returns
  exactly one result per call.

`frame_id` is your label for the frame. Results carry that label and the original
timestamp, even when they arrive later. Pass the sensor counter as `seq` so skipped
frames remain visible. If both consecutive samples have counters, any increment other
than one breaks the window. Otherwise, when the frame period is known, a timestamp
that goes backwards or advances by more than 1.5 periods signals a gap. On a gap,
`detect()` returns any pending results from the old window, starts a fresh one and logs a
warning. Timestamps must be in seconds. In milliseconds every frame looks like a gap, so
the window never fills and no results come.
Without counters or usable timestamps, call `flush()` or `reset()` at discontinuities.

### Temporal settings in bundle.json

Bundles without `temporal` use a single frame per call.

| Field | Meaning |
|---|---|
| `window` | Number of consecutive frames the network consumes in one inference call. |
| `stride` | Number of new frames between inference calls. |
| `covers` | Predicted positions inside each window, either `"all"` or a list of zero-based indices. |
| `combine` | Required only for overlapping predictions. Use `mean` or `max` for maps, `nms` for non-maximum suppression of detections, or `latest` to keep the newest prediction. |
| `fill` | `none` waits for a full window. `repeat_first` pads the initial window with the first frame. |
| `frame_period_s` | Optional interval in seconds between sensor frames, used for gap detection and default replay and benchmark rates. |

### Choosing a T-RODNet bundle

Both bundles use 16 frames at 30 Hz with `fill` set to `none`. They first produce
results when frame 15 arrives, counting from zero.

- **`_eval`** runs every eight frames, predicts all positions and averages overlapping
  confidence maps before peak detection. Results normally arrive 8–15 frames later.
  Flush the last predictions at the end. Up to seven trailing frames can fall outside
  the last complete window and receive no prediction.
- **`_stream`** runs every frame and predicts only position 15. The first 15 frames
  of each uninterrupted sequence receive no prediction. Subsequent results describe
  the current frame with zero additional frame delay.

The following measurements cover 4,394 CRUW frames on the RTX 3090 with host storage
and epoch 99. Average precision (AP) and average recall (AR) are percentages.
The 99th percentile (p99) measures library time per input frame, excluding disk waits
and the delay before a result becomes available.

| Setting | Eval AP / AR | Stream AP / AR | Stream p99 (ms) |
|---|---|---|---:|
| PyTorch reference | 81.18 / 86.00 | 75.90 / 82.89 | — |
| ONNX Runtime FP32 | 81.18 / 86.00 | 75.90 / 82.89 | 59.28 |
| ONNX Runtime FP16 | 81.25 / 86.02 | 75.92 / 82.86 | 47.51 |
| TensorRT FP32 | 81.18 / 86.00 | 75.90 / 82.89 | 32.22 |
| TensorRT FP16 | 81.21 / 86.00 | 75.91 / 82.85 | 20.10 |
| TensorRT INT8 | 80.93 / 85.62 | 76.21 / 82.82 | 19.54 |

All five settings passed the one-point accuracy tolerance against their own bundle's
reference. Using unrounded references, streaming costs 5.27 AP and 3.11 AR points
relative to eval. The AP drop exceeds the five-point target by 0.27. All three TensorRT
stream settings met the 33.3 ms p99 target on this machine.

Host memory is the default window store. To keep the window on the GPU, pass
`window_store="device"` to `Detector` or `--window-store device` to replay or benchmark.
Device storage used 4 MB more GPU memory and saved 0.32 ms of median total time
for TensorRT FP16 streaming. No setting saved more than 0.5 ms on both bundles.
Single-frame models ignore the store selection.

## Environment (this PC)

The library has its own uv environment, independent of the app's `.venv`:

```
uv sync --project deployment/python
```

CUDA and cuDNN come as pip packages inside the environment; nothing is installed on the
system. Versions measured with (from `uv.lock`):

| Component | Version |
|---|---|
| GPU, driver | NVIDIA GeForce RTX 3090, 580.178.04 (CUDA 13.0) |
| Python | 3.12.13 (uv-managed, pinned in `.python-version`) |
| onnxruntime-gpu | 1.32.0 (CUDA 13 build) |
| nvidia-cuda-runtime / nvidia-cublas | 13.5.37 / 13.10.1.6 |
| nvidia-cudnn-cu13 | 9.28.1.4 |
| onnx | 1.23.2 |
| numpy | 2.5.5 |
| tensorrt-cu13 | 11.5.0.63 |
| cuda-python (cuda-bindings) | 13.5.0 |
| nvidia-modelopt[onnx] (`deployment/modelopt` environment only, used at export time) | 0.48.0, with onnxruntime-gpu 1.30.0, onnx 1.21.0, torch 2.15.0 |

Export runs in the app's `.venv` (torch 2.1.2+cu121, onnx 1.22.0, onnxruntime-gpu 1.18.1),
because it needs the network's PyTorch code.

## Bundle

```
MODEL_ROOTDIR/bundles/                     # not in git
├── <training run>/                        # the bundle: exactly what is delivered
│   ├── bundle.json                        # identity, provenance, input, constants, outputs, checksums
│   ├── model.onnx                         # the network, FP32
│   ├── model_fp16.onnx                    # FP16, a few nodes kept FP32 (made by make_precision_models)
│   ├── model_int8.onnx                    # INT8 with quantize/dequantize pairs (same)
│   ├── model.pth                          # T-FFTRadNet weights only
│   └── engine_cache/                      # TensorRT engines for this PC, rebuildable, not delivered
└── <training run>_evaluation/             # about the bundle, never delivered
    ├── radial_test_ground_truth.npz       # RADIal labels or cruw_test_ground_truth.json for CRUW
    ├── calibration_sample_ids.csv         # training frames or window starts for calibration
    └── benchmark/<date>/                  # report.md and report.json of each benchmark run
```

`deployment/bundle_schema.json` defines `bundle.json`; the library checks the format
version, the schema and every file's checksum before it runs anything.

For T-FFTRadNet, `preprocessing.in_graph` says which input steps the model does itself: `["layout",
"normalize"]` (the default export: the model takes the stored frame as a float32 view),
`["normalize"]`, or `[]` (the library does both and `preprocessing` holds `input_mean` and
`input_std`). Those constants appear only when the normalisation is not in the graph, so it
is never applied twice.

## Commands

Data locations come from the repository's `.env`. The tools are not part of the installed
package (the wheel holds `radar_detector` only), so they run from `deployment/python`, where
Python finds the `tools` folder; only the export runs from the repository root.

Export a T-FFTRadNet training run (repository root, app `.venv`; the reference evaluation runs the 1035
test frames on the GPU). By default the input layout and normalisation are exported inside
`model.onnx`, which then takes the stored frame as a float32 view, so the library's
preprocessing only checks the frame and hands it over: on the RTX 3090 PC this cut TensorRT
FP16's preprocess + inference from 18.4 to 7.2 ms median at equal accuracy.
`--input-transform numpy` keeps both in the library's NumPy preprocessing instead:

```
.venv/bin/python deployment/python/tools/export.py T_FFTRadNet_RADIal_Nov-24-2026_22:01:40 --epoch 131
```

Export both T-RODNet bundles from the repository root with the app environment.

```bash
.venv/bin/python deployment/python/tools/export.py T_RODNet_CRUW_Oct-21-2026_10:04:46 --epoch 99
```

For the remaining commands, change to `deployment/python` and replace `BUNDLE` with
the desired bundle folder. Process `_eval` and `_stream` separately.

Make the FP16 and INT8 model files and record them in `bundle.json` (runs NVIDIA Model
Optimizer (ModelOpt) in the `deployment/modelopt` environment, on calibration frames or windows;
needs the GPU and the bundle's calibration dataset):

```
uv run python -m tools.make_precision_models BUNDLE
```

**For both T-RODNet bundles, use the following command instead.** Keeping the final
convolution in FP32 preserves small differences between neighbouring peaks. Rounding
them to the same value can cause strict peak detection to discard both cells.

```
uv run python -m tools.make_precision_models BUNDLE --keep-fp32 /body/swin_unet/convlast/Conv
```

The FP16 record lists the explicit requests in `settings.keep_fp32` and all retained
nodes in `fp32_nodes`. INT8 inherits that list, including when built later with
`--precisions int8`. Supply the flag each time you regenerate T-RODNet FP16.
Regenerating FP16 alone removes the old INT8 entry from the bundle manifest.

Build the TensorRT engines ahead of time (every precision the bundle has a file for):

```
uv run python -m tools.build_engine BUNDLE
```

Replay the first test recording at its default rate (5 Hz for RADIal, 30 Hz for CRUW).
The log contains one JSON line per result, including results emitted by `flush()`.

```
uv run python -m tools.replay BUNDLE --log replay.jsonl
```

Benchmark every backend and precision the bundle has a model file for on the test frames
(refuses to run while a training run or another GPU job is active; TensorRT engines must be
built first with `tools.build_engine`, a missing one gives a failed row):

```
uv run python -m tools.benchmark BUNDLE
```

`tools/benchmark_settings.json` holds the accuracy tolerance (default: at most 1.0 point
below the bundle's `reference_accuracy` per metric, overridable per network and metric or
with `--max-drop`) and the sensor rate for the deadline line (5 Hz for RADIal).

The report gives two separate verdicts. `meets accuracy` is `yes` when every metric is within
that tolerance; `report.json` stores it as `result` (PASS or FAIL), and release notes
recommend only settings that pass. `meets deadline` covers speed on the measuring PC, from the library's
own time per frame:

| Value | Meaning |
|---|---|
| `yes` | The 99th percentile fits in one frame period. |
| `with buffering` | Some frames miss the deadline, but the average fits, so the library catches up if waiting frames are buffered. |
| `no` | The average does not fit, so the library falls further and further behind. |

For a window model, the 99th percentile covers only the frames on which the network runs, as do the
`inference`, `postprocess`, `total` and `library` columns. The average, `FPS` and `deadline misses`
cover every input frame.

Replay (`--backend onnx|tensorrt`, `--precision fp32|fp16|int8`) and the benchmark read the
next frames from disk while the current one is processed (`--read-ahead N`, default 2;
`0` = off), as a sensor delivers frames independently of the processing. Each frame then
reports `read` (the disk time) and `wait` (the time the processing waited for the frame);
the total is wait + the library's three stages. With `--read-ahead 0` the wait equals the
read, as before.

Make a release: the library wheel, the bundle as delivered (without its engine cache), the
benchmark report that accepted it, the environment record and release notes, in one folder
under `MODEL_ROOTDIR/releases`. It first runs both test suites and refuses when they fail,
when the report was measured on other model files than the bundle holds (benchmark again
after remaking a model file), when temporal settings differ, or when no setting passes
the accuracy tolerance. The newest report is selected by default. If a later run covered
only a subset of settings, specify the full report explicitly.

```
uv run python -m tools.release BUNDLE --report PATH_TO_REPORT_JSON
```

Next to the wheel, `library/constraints.txt` lists the exact versions of every package the
library pulls in, as installed when the release was made, including the CUDA and CUDA Deep
Neural Network library (cuDNN) packages. Installing with
`uv pip install <wheel> -c constraints.txt` reproduces the acceptance numbers; without `-c`,
newer versions may be installed (a newer cuDNN made ONNX Runtime FP16 5 ms slower).

## Tests

The library suite from `deployment/python`, the equivalence tests (which need PyTorch and the
training code) from the repository root in the app `.venv`:

```
(cd deployment/python && uv run pytest tests --ignore=tests/equivalence -q)
PYTHONPATH=deployment/python .venv/bin/python -m pytest deployment/python/tests/equivalence -q
```

The first set runs in the library's environment. The second compares the library's
processing, scoring and exported model with the app's code, so it runs in the app's `.venv`;
it needs the GPU and the RADIal and CRUW datasets.

## Installation

This guide uses the **T-RODNet CRUW eval** release as an example to show how to
install `radar_detector` on Linux with `uv` and an NVIDIA GPU with a compatible
driver. The wheel contains the library. The release supplies the model separately
in `bundle/`.

Allow approximately 7 GB of disk space for the Python environment, primarily for
TensorRT, CUDA and cuDNN dependencies, plus additional space for the model bundle
and locally built TensorRT engines.

### Install the wheel and copy the bundle

Run these commands in the same shell. Adjust `ROOT` and `RELEASE` to match
your release location. Each run creates a fresh directory and leaves the
original release untouched.

```bash
ROOT="$HOME/dataset/trained_models"
BUNDLE_NAME="T_RODNet_CRUW_Oct-21-2026_10:04:46_eval"
RELEASE=$(ls -d "$ROOT/releases/radar_detector-0.2.1_${BUNDLE_NAME}_"* | tail -n 1)

TEST=$(mktemp -d "$ROOT/release-test.XXXXXXXX") &&
cd "$TEST" &&
uv venv --python 3.12.13 .venv &&
uv pip install --python .venv/bin/python \
    -c "$RELEASE/library/constraints.txt" "$RELEASE"/library/*.whl &&
mkdir -p bundles &&
cp -a "$RELEASE/bundle" bundles/eval
```

Check the dependencies and confirm that Python imports version `0.2.1` from
the new environment's `.venv/lib/python3.12/site-packages/` directory.

```bash
uv pip check --python .venv/bin/python
.venv/bin/python -I -c '
from importlib.metadata import version
import radar_detector
print(version("radar-detector"))
print(radar_detector.__file__)
'
```

You can now use `Detector("bundles/eval", backend="tensorrt", precision="fp16")`
from this directory. The first call to construct a TensorRT detector builds
its engine in `bundles/eval/engine_cache/`.

### Optional verification with the full benchmark

The benchmark also needs the matching repository tools, the CRUW recordings
under `$DATASET_ROOTDIR/CRUW`, and the ground truth generated during export.
Adjust the paths below for your machine. Copy only `tools/` from the repository
so the benchmark uses the installed library. The extra `nvidia-ml-py` package
measures GPU memory during benchmarking.

```bash
REPO="$HOME/projects/detection-vis-app"
export DATASET_ROOTDIR="$HOME/dataset"

cp -a "$REPO/deployment/python/tools" .
mkdir -p bundles/eval_evaluation
cp "$ROOT/bundles/${BUNDLE_NAME}_evaluation/cruw_test_ground_truth.json" \
    bundles/eval_evaluation/
uv pip install --python .venv/bin/python nvidia-ml-py==13.615.71
```

Close other GPU-intensive applications before building the engines and running
all five backend and precision combinations. The flags `-E -s` ignore Python
environment variables such as `PYTHONPATH` and exclude user site-packages.

```bash
.venv/bin/python -E -s -m tools.build_engine bundles/eval &&
.venv/bin/python -E -s -m tools.benchmark bundles/eval
```

Compare `report.md` and `report.json` under
`bundles/eval_evaluation/benchmark/<timestamp>/` with the reports in
`$RELEASE/acceptance/`. The release passed all five accuracy checks across
4,394 frames, shown as `yes` in the `meets accuracy` column. The `meets deadline` column
covers speed, which depends on your PC.
