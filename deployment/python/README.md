# radar_detector — standalone radar object detection

## 1. What it is

`radar_detector` is a Python library that runs an exported radar detection model outside the web
app: no database, no web UI, no training workers. You pass it the radar frames one by one and it
returns the detections. A model is handed over as a **bundle**, a folder with `bundle.json` and
the model files. The library needs nothing else.

Supported models:

| Model | Dataset | Input | Frames per model run |
|---|---|---|---|
| T-FFTRadNet | RADIal | range-Doppler | 1 |
| T-RODNet | CRUW | range-azimuth | 16 |

Both run on an NVIDIA graphics processing unit (GPU), with one of two backends:

| Backend | Precisions |
|---|---|
| `onnx` (ONNX Runtime) | `fp32`, `fp16` |
| `tensorrt` (TensorRT) | `fp32`, `fp16`, `int8` |

FP32 and FP16 are 32-bit and 16-bit floating point, INT8 is 8-bit integer.

**Where to read on.** To run a bundle you received, read sections 2 to 4. Section 5 explains what
happens inside. To make a bundle from a training run, read section 6.

**A C++ library** for the same bundles is in [`../cpp`](../cpp/README.md). It is for programs
written in C++ and for PCs without Python. It runs on TensorRT only, returns the same detections
as this library, and has its own version number. Its README describes how to build and use it and
lists the differences; bundles are still made, scored and released with the Python tools described
here.

## 2. Install

You need Linux, `uv`, an NVIDIA GPU with a compatible driver (section 7 lists the tested one) and
about 7 GB of disk space for the Python environment, plus space for the bundle and the TensorRT
engines. CUDA and the CUDA Deep Neural Network library (cuDNN) come as pip packages inside the
environment; nothing is installed on the system.

A release folder holds the library in `library/` (a wheel) and the model in `bundle/`. This
example installs the **T-RODNet CRUW eval** release. Run the commands in the same shell and adjust
`ROOT` and `RELEASE` to your release location. Each run creates a fresh directory and leaves the
release untouched.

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

`constraints.txt` lists the exact versions of every package the library pulls in, as they were
when the release was made, so the installation reproduces the numbers the release was accepted
with. Without `-c`, newer versions may be installed: a newer cuDNN, for example, made ONNX Runtime
FP16 5 ms slower.

Check the dependencies and confirm that Python imports version `0.2.1` from the new environment's
`.venv/lib/python3.12/site-packages/` directory:

```bash
uv pip check --python .venv/bin/python
.venv/bin/python -I -c '
from importlib.metadata import version
import radar_detector
print(version("radar-detector"))
print(radar_detector.__file__)
'
```

To check accuracy and speed on your PC as well, see "Repeat the benchmark of a release" in
section 6.6.

## 3. Use the library

### 3.1 First example

```python
from radar_detector import Detector

detector = Detector("bundles/eval", backend="tensorrt", precision="fp16")
for sample in recording:  # sensor samples in acquisition order
    results = detector.detect(sample.data, frame_id=sample.frame_id,
                              timestamp=sample.timestamp, seq=sample.seq)
    for result in results:
        print(result.frame_id, result.delay_frames, result.detections)
for result in detector.flush():
    print(result.frame_id, result.delay_frames, result.detections)
```

`recording` stands for your own data source. The first detector made with `backend="tensorrt"`
builds an engine for your GPU, which takes longer; later ones load it (section 5.6).

### 3.2 What you pass in

| Argument of `detect()` | Meaning |
|---|---|
| `frame` | One radar frame as a NumPy array, in the shape and data type that `input` in `bundle.json` names. T-FFTRadNet takes `complex64` (512 range, 256 Doppler, 16 receivers), T-RODNet takes `float32` (128 range, 128 azimuth, 2 real and imaginary). |
| `frame_id` | Your label for the frame. Its results carry the same label. |
| `timestamp` | Optional. The frame's time **in seconds**. |
| `seq` | Optional. The sensor's frame counter, which rises by 1 per frame. It lets the library notice a missing frame. |

### 3.3 What you get back

`detect()` returns a **list** of results. A single-frame model returns exactly one per call. A
window model returns an empty list while its first window fills; later the list may hold results
for earlier frames.

Each result describes one frame:

| Field | Meaning |
|---|---|
| `frame_id`, `timestamp` | The label and time of the frame that the result describes. |
| `detections` | The detected objects, highest score first (below). |
| `delay_frames` | How many frames after the described frame the result came out. |
| `n_predictions` | How many model runs predicted this frame. |
| `partial` | `True` if a gap reduced the predictions or padding was used. The natural start and end of a recording do not count. |
| `maps` | Further outputs of the model: T-FFTRadNet's `freespace` map. Empty for T-RODNet. |
| `source_frame_ids` | The frames the result was computed from. |
| `stage_times` | Seconds spent on preprocessing, inference and postprocessing. |

Each detection is a dictionary:

| Key | Meaning |
|---|---|
| `score` | How confident the model is; higher is more confident. |
| `class_id` | Position in the bundle's class list: 0 vehicle for T-FFTRadNet; 0 pedestrian, 1 cyclist, 2 car for T-RODNet. |
| `range_m`, `azimuth_deg` | Distance in metres and horizontal angle in degrees, 0 straight ahead. |
| `x_m`, `y_m` | The same position in metres: `x_m` sideways, `y_m` straight ahead. |

### 3.4 Recordings and gaps

Between two recordings, call one of these, so that no window joins frames from both:

- `flush()` returns the results still pending, then resets the detector.
- `reset()` discards pending results and starts afresh.

A missing frame within a recording is a **gap**. On a gap, `detect()` returns any pending results
from the old window, starts a new window and logs a warning. The library notices a gap in two ways:

- **With `seq` on both frames:** any step other than 1 is a gap.
- **Otherwise, with timestamps and a known frame period:** a time that goes backwards or advances
  by more than 1.5 periods is a gap.

Timestamps must be in seconds. In milliseconds every frame looks like a gap, so the window never
fills and no results come. Without counters or usable timestamps, call `flush()` or `reset()`
yourself where frames are missing.

### 3.5 Errors, threads and logging

| Error | Cause |
|---|---|
| `BundleError` | Unknown format version, schema violation or changed files. |
| `InputError` | Wrong shape or data type, NaN or infinity in the frame. |
| `BackendError` | Unknown backend or precision, CUDA provider not active, precision file missing. |
| `EngineError` | TensorRT engine missing, stale or failed to build. |

A frame that is refused, or whose inference fails, breaks the window as a gap does.

**One Detector per thread.** A Detector reuses its buffers for every frame, so it must not be
called from two threads at once. For parallel use, create one Detector per thread.

**Logging** goes through Python's `logging`; the library never prints.

## 4. Choose a bundle and a setting

### 4.1 T-RODNet: `_eval` or `_stream`

T-RODNet comes as two bundles with the same model. Both use windows of 16 frames at 30 Hz and
first produce results when frame 15 arrives, counting from zero.

| | `_eval` | `_stream` |
|---|---|---|
| Use it for | recordings, best accuracy | live use, no waiting |
| Model runs | every 8 frames | every frame |
| Predicts | all 16 frames; overlapping confidence maps are averaged before peak detection | only the newest frame |
| Results arrive | normally 8–15 frames later | with the frame itself |
| Frames without a result | up to 7 at the end, after the last complete window | the first 15 of each uninterrupted sequence |

With `_eval`, call `flush()` at the end to get the last predictions.

### 4.2 Measured accuracy and speed

Measured on 4,394 CRUW frames with epoch 99 on the test PC (RTX 3090, section 7). Average precision
(AP) and average recall (AR) are percentages. The 99th percentile (p99) is the library's time for
a frame on which the model runs, without disk waits: 99 % of these frames are faster.

| Setting | Eval AP / AR | Eval p99 (ms) | Stream AP / AR | Stream p99 (ms) |
|---|---|---:|---|---:|
| PyTorch reference | 81.18 / 86.00 | — | 75.90 / 82.89 | — |
| ONNX Runtime FP32 | 81.18 / 86.00 | 62.6 | 75.90 / 82.89 | 59.4 |
| ONNX Runtime FP16 | 81.25 / 86.02 | 49.9 | 75.92 / 82.86 | 47.7 |
| TensorRT FP32 | 81.18 / 86.00 | 34.5 | 75.90 / 82.89 | 32.5 |
| TensorRT FP16 | 81.21 / 86.00 | 23.3 | 75.91 / 82.85 | 20.3 |
| TensorRT INT8 | 80.93 / 85.62 | 22.5 | 76.21 / 82.82 | 19.7 |

- **Accuracy:** all five settings are within the tolerance of one point below their own bundle's
  reference. Streaming costs 5.27 AP and 3.11 AR points relative to eval (from unrounded
  references), 0.27 more than the five-point target for AP.
- **Speed at 30 Hz (33.3 ms per frame):** with `_stream`, all three TensorRT settings meet the
  deadline and both ONNX Runtime settings are too slow for live use. With `_eval`, TensorRT FP16
  and INT8 meet it; the other three are late on some frames but keep up on average, so waiting
  frames must be buffered.

### 4.3 Where the window is kept

The window stays in normal (host) memory by default. `window_store="device"` in `Detector`, or
`--window-store device` in replay and benchmark, keeps it on the GPU. This used 4 MB more GPU
memory and saved 0.32 ms of median total time for TensorRT FP16 streaming. No setting saved more
than 0.5 ms on both bundles. Single-frame models ignore this option.

## 5. How it works

The library grew in steps. Since 0.2.0 every model takes the path described in section 5.2; a
single-frame model is simply a window of 1. Section 5.1 shows the simpler first version, which is
the easiest way in.

### 5.1 Version 0.1.0: one frame in, one result out

Every `detect()` call ran the whole chain on the frame it was given. The model saw one frame at a
time, so nothing was kept between calls.

**`Detector(bundle_dir)`, once:** the bundle is read and checked, then the network module and the
backend (ONNX Runtime or TensorRT) are picked. This has not changed since.

```mermaid
flowchart LR
    B[bundle.json<br/>+ model files] --> L[load_bundle<br/>schema + hashes]
    L --> M[network module<br/>module_for network, dataset]
    L --> K[backend<br/>ONNX Runtime or TensorRT]
```

**`detector.detect(frame)`, every frame:** the frame was checked, preprocessed, run through the
model and postprocessed into one result.

```mermaid
flowchart LR
    F[frame] --> C[check<br/>shape, dtype, finite]
    C --> P[module.preprocess<br/>into a reused buffer]
    P --> R["backend.run(tensor)"]
    R --> Q[module.postprocess]
    Q --> D[DetectionResult<br/>for this frame]
```

### 5.2 Version 0.2.0: a window of frames, results per frame

A model may now look at several consecutive frames at once (T-RODNet takes 16). The `Detector`
hands each frame to a `Pipeline`, which keeps the recent frames, decides when the model runs, and
turns each window's output back into per-frame results. `detect()` therefore returns a list instead
of one result.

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

### 5.3 Version 0.2.1: fixes and clearer reports

The path through the library is the same as in 0.2.0. What changed:

- A gap logs a warning, and any error during a frame breaks the window, so a later result can
  never carry the wrong frame's label.
- Deleting a `Detector` frees its GPU memory at once.
- The benchmark reports accuracy and speed as two separate verdicts (section 6.6).

### 5.4 Version 0.2.2: equal scores in a defined order

T-FFTRadNet's box suppression sorts the candidates by score. Up to 0.2.1 the order of candidates
with exactly the same score was left to NumPy's default sorting method. From 0.2.2 it is defined:
of equal scores, the candidate that comes later in the detection map stands first. Where two
overlapping boxes have the same score, a different one of the two may now be kept than before. The
C++ library follows the same rule, so both libraries return the same detections in the same order.

### 5.5 Temporal settings in bundle.json

The `temporal` block in `bundle.json` describes the window. Bundles without it use a single frame
per call.

| Field | Meaning |
|---|---|
| `window` | Number of consecutive frames the model takes in one run. |
| `stride` | Number of new frames between runs. |
| `covers` | Which frames of the window the output predicts: `"all"` or a list of positions, counted from zero. |
| `combine` | How predictions of the same frame from different runs are merged; required only when they overlap. `mean` or `max` for maps, `nms` for non-maximum suppression of detections, `latest` to keep the newest prediction. |
| `fill` | `none` waits for a full window. `repeat_first` pads the first window with copies of the first frame. |
| `frame_period_s` | Optional seconds between sensor frames, used to notice gaps and as the default rate in replay and benchmark. |

Example: with `window` 16 and `stride` 8, the model runs on frames 0–15, then 8–23, then 16–31.
Frames 8–15 are predicted twice, and `combine` `mean` averages the two.

### 5.6 TensorRT engines

TensorRT compiles each model file into an engine for one GPU. The first
`Detector(..., backend="tensorrt")` for a precision builds it and keeps it in
`<bundle>/engine_cache/`; later ones load it. An engine is rebuilt when its model file, the GPU,
TensorRT or CUDA changes.

`Detector(..., build_engine=False)` refuses to build, so a program never spends time on it by
surprise. The engine must then already exist (section 6.4).

### 5.7 Precision and convolution algorithms

Each precision runs its own model file (`model.onnx`, `model_fp16.onnx`, `model_int8.onnx`), so
both backends run the same graph at a given precision. The graph's input and outputs are FP32 in
all three. TF32, a faster and less exact mode of the GPU, is off on both backends, so FP32 is true
FP32.

ONNX Runtime lets cuDNN pick an algorithm for each convolution. The library uses `DEFAULT` for FP32
and `HEURISTIC` for FP16, as measured on the test PC. ONNX Runtime's own default, an exhaustive
search, chose an FP32 algorithm there with a 19.6 GB workspace that was also 3× slower. Another GPU
or ONNX Runtime version may need a different choice: pass `Detector(..., conv_algo_search=
"EXHAUSTIVE" | "HEURISTIC" | "DEFAULT")` and compare. Each benchmark report lists the options used.

## 6. Make and release a bundle

The steps, in order:

```mermaid
flowchart LR
    T[training run] --> E[6.2 export<br/>FP32 bundle]
    E --> P[6.3 precision models<br/>FP16, INT8]
    P --> B[6.4 TensorRT engines]
    B --> R[6.5 replay<br/>a quick look]
    R --> M[6.6 benchmark<br/>accuracy and speed]
    M --> L[6.7 release]
```

**Setup.** The library has its own `uv` environment, independent of the app's `.venv`. Create it
from the repository root:

```bash
uv sync --project deployment/python
```

Data locations come from the repository's `.env`. The export runs from the repository root in the
app's `.venv`, because it needs the network's PyTorch code. All other steps run from
`deployment/python`: the tools are not part of the installed package, and Python finds the `tools`
folder there. Replace `BUNDLE` with the bundle folder, and process T-RODNet's `_eval` and `_stream`
separately.

### 6.1 The bundle folder

```
MODEL_ROOTDIR/bundles/                     # not in git
├── <bundle>/                              # exactly what is delivered, except engine_cache/
│   ├── bundle.json                        # identity, provenance, input, constants, outputs, checksums
│   ├── model.onnx                         # the network, FP32
│   ├── model_fp16.onnx                    # FP16, a few nodes kept FP32
│   ├── model_int8.onnx                    # INT8 with quantize/dequantize pairs
│   ├── model.pth                          # T-FFTRadNet weights only
│   └── engine_cache/                      # TensorRT engines for one GPU, rebuildable, not delivered
└── <bundle>_evaluation/                   # about the bundle, never delivered
    ├── radial_test_ground_truth.npz       # RADIal labels; cruw_test_ground_truth.json for CRUW
    ├── calibration_sample_ids.csv         # training frames or window starts for calibration
    └── benchmark/<date>/                  # report.md and report.json of each benchmark run
```

`<bundle>` is the name of the training run, with `_eval` or `_stream` added for T-RODNet.

`deployment/bundle_schema.json` defines `bundle.json`. The library checks the format version, the
schema and every file's checksum before it runs anything.

### 6.2 Export a training run

T-FFTRadNet gives one bundle, T-RODNet gives both `_eval` and `_stream`. From the repository root:

```bash
.venv/bin/python deployment/python/tools/export.py T_FFTRadNet_RADIal_Nov-24-2026_22:01:40 --epoch 131
.venv/bin/python deployment/python/tools/export.py T_RODNet_CRUW_Oct-21-2026_10:04:46 --epoch 99
```

The export also measures the reference accuracy with PyTorch on the test frames, which needs the
GPU.

**T-FFTRadNet input steps.** By default the input layout and normalisation are exported inside
`model.onnx`, which then takes the stored frame as a float32 view. The library's preprocessing only
checks the frame and hands it over. On the test PC this cut TensorRT FP16's preprocess + inference
from 18.4 to 7.2 ms median at equal accuracy. `--input-transform numpy` keeps both steps in the
library's NumPy preprocessing instead.

`preprocessing.in_graph` in `bundle.json` says which steps the model does itself:
`["layout", "normalize"]` (the default), `["normalize"]`, or `[]` (the library does both). The
constants `input_mean` and `input_std` appear only when the normalisation is not in the graph, so it
is never applied twice.

### 6.3 Make the FP16 and INT8 models

This runs NVIDIA Model Optimizer (ModelOpt) in the `deployment/modelopt` environment, on calibration
frames or windows. It needs the GPU and the bundle's calibration dataset, and records the new files
in `bundle.json`.

For T-FFTRadNet:

```bash
uv run python -m tools.make_precision_models BUNDLE
```

**For both T-RODNet bundles**, keep the final convolution in FP32:

```bash
uv run python -m tools.make_precision_models BUNDLE --keep-fp32 /body/swin_unet/convlast/Conv
```

This preserves small differences between neighbouring peaks. Rounded to the same value, they can
cause strict peak detection to discard both cells.

- Supply the flag each time you regenerate T-RODNet FP16. `bundle.json` lists the explicit
  requests in `settings.keep_fp32` and all nodes kept in FP32 in `fp32_nodes`.
- INT8 inherits that list, including when built later with `--precisions int8`.
- Regenerating FP16 alone removes the old INT8 entry from `bundle.json`.

### 6.4 Build the TensorRT engines

Builds an engine for every precision the bundle has a file for. The benchmark needs them.

```bash
uv run python -m tools.build_engine BUNDLE
```

### 6.5 Replay a recording

Plays the first test recording at the sensor's rate (5 Hz for RADIal, 30 Hz for CRUW) and prints
each result. The log holds one JSON line per result, including those from `flush()`.

```bash
uv run python -m tools.replay BUNDLE --backend tensorrt --precision fp16 --log replay.jsonl
```

Without `--backend` and `--precision` it uses ONNX Runtime FP32.

### 6.6 Benchmark accuracy and speed

Measures every backend and precision the bundle has a model file for on the test frames. It refuses
to run while a training run or another GPU job is active. A missing TensorRT engine gives a failed
row.

```bash
uv run python -m tools.benchmark BUNDLE
```

**The two verdicts.** `report.md` judges accuracy and speed separately.

`meets accuracy` is `yes` when no metric is further below the bundle's `reference_accuracy` than
allowed. `tools/benchmark_settings.json` holds this tolerance (1.0 point by default, adjustable per
network and metric or with `--max-drop`). `report.json` stores the verdict as `result` (PASS or
FAIL).

`meets deadline` says whether the PC that ran the benchmark can keep up with the sensor, from the
library's own time per frame. The deadline is one frame period, 33.3 ms at 30 Hz; without a
`frame_period_s` in the bundle, the rate comes from the settings file (5 Hz for RADIal).

| Value | Meaning |
|---|---|
| `yes` | The 99th percentile fits in one frame period. |
| `with buffering` | Some frames miss the deadline, but the average fits, so the library catches up if waiting frames are buffered. |
| `no` | The average does not fit, so the library falls further and further behind. |

For a window model, the 99th percentile covers only the frames on which the network runs, as do the
`inference`, `postprocess`, `total` and `library` columns. The average, `FPS` and `deadline misses`
cover every input frame.

**Reading ahead.** While one frame is processed, replay and benchmark already read the next ones
from disk, because a sensor also delivers frames independently of the processing. `read` is the disk
time and `wait` is how long the processing waited for the frame. `--read-ahead N` sets how many
frames are read ahead (default 2). With `0`, reading ahead is off and `wait` equals `read`.

**Compare two reports.** After a change of the library or of the PC (a new driver, for example),
this shows what moved between an earlier and a new benchmark of the same bundle:

```bash
uv run python -m tools.compare_reports EARLIER_REPORT_FOLDER NEW_REPORT_FOLDER
```

A report folder is `<bundle>_evaluation/benchmark/<date>`. The tool only reads the two
`report.json` files. It prints each report's date and, where the report records it, the folder name
of its bundle (reports made before 30 December 2026 do not). It prints the entries of the environment that differ, and for every setting
both reports measured, the accuracy and the speed of the library in the earlier and the new run. It
does not judge the differences: two runs on the same PC differ a little in speed by themselves, so
run the benchmark again before concluding from an unexpected difference. If the two runs were made
with other settings, such as `--limit`, the tool says that their numbers are not comparable. If
they measured different bundles, it names the model files whose content differs; the differences
in the numbers then include the effect of the other model. A value that an early report does not
have is shown as `-`.

**Repeat the benchmark of a release.** This checks an installation from section 2 on your own PC.
It also needs the matching repository's tools, the CRUW recordings under `$DATASET_ROOTDIR/CRUW`
and the ground truth generated during export. Continue in the shell and directory of section 2 and
adjust the paths. Copy only `tools/`, so that the benchmark uses the installed library. The extra
`nvidia-ml-py` package measures GPU memory.

```bash
REPO="$HOME/projects/detection-vis-app"
export DATASET_ROOTDIR="$HOME/dataset"

cp -a "$REPO/deployment/python/tools" .
mkdir -p bundles/eval_evaluation
cp "$ROOT/bundles/${BUNDLE_NAME}_evaluation/cruw_test_ground_truth.json" \
    bundles/eval_evaluation/
uv pip install --python .venv/bin/python nvidia-ml-py==13.615.71
```

Close other GPU-intensive applications first. The flags `-E -s` ignore Python environment variables
such as `PYTHONPATH` and exclude user site-packages.

```bash
.venv/bin/python -E -s -m tools.build_engine bundles/eval &&
.venv/bin/python -E -s -m tools.benchmark bundles/eval
```

Compare the new report under `bundles/eval_evaluation/benchmark/<timestamp>/` with the one in
`$RELEASE/acceptance/`. All five settings should show `yes` under `meets accuracy`. `meets deadline`
depends on your PC.

### 6.7 Make a release

```bash
uv run python -m tools.release BUNDLE
```

This creates one folder under `MODEL_ROOTDIR/releases` with the library wheel and its
`constraints.txt`, the bundle without its engine cache, the benchmark report that accepted it, the
environment record and the release notes. The notes recommend only settings that meet the accuracy
tolerance and name those that miss the deadline.

It uses the bundle's newest benchmark report. If that run covered only some of the settings, name
the full report with `--report PATH_TO_REPORT_JSON`.

It first runs both test suites, and refuses to make a release when:

- a test fails,
- the report was measured on other model files than the bundle holds (benchmark again after remaking
  a model file),
- the temporal settings of report and bundle differ,
- the report was made with `--limit`, so it covers only part of the test frames, or
- no setting meets the accuracy tolerance.

Only the rows of the Python library are read. Rows of the C++ library in the same report are
neither needed nor judged.

**Release the C++ library.** The same tool makes a release of the C++ library in `../cpp`, in a
folder of its own:

```bash
uv run python -m tools.release BUNDLE --library cpp
```

The folder is named `radar_detector_cpp-<version>_<bundle>_<date>`. It holds the C++ source in
`library/cpp/`, the bundle, the benchmark report and the release notes, and no wheel. The report is
copied whole, so the rows of the Python library stand beside the C++ rows as the baseline of the
speed comparison. `release.json` names the commit of the source and the versions of TensorRT, the
CUDA runtime, the compiler and CMake it was built with.

Only the C++ rows are judged, and the Python test suites are not run. Beyond the report checks
above, the release is refused when:

- the report has no measured C++ row for one of the bundle's TensorRT precisions (run the benchmark
  with `--cpp-build`),
- the report's C++ rows were measured with another version of the C++ library than the source
  now holds (a change in the library's behaviour gets a new version number, and then a new
  benchmark),
- the C++ source has uncommitted changes,
- the previous C++ release of this bundle has the same version number but other source files
  (the message names them; give the changed library a new version number, or delete that
  release if it was never delivered),
- nothing changed since the previous C++ release of this bundle: the same version number, source
  files, `bundle.json` and report, or
- the source as packed does not configure, build and pass its unit tests. This compiles the
  whole library in a temporary build folder and needs `DETECTION_SDK_ROOTDIR` in `.env`.

A recommended C++ setting whose time inside the library is not below that of the same Python
setting is listed under "Known limits" in the notes. Speed never blocks a release.

## 7. Tested environment

The measurements in this README were made on one PC with the versions below, taken from `uv.lock`.
Other versions may work, but speed and memory use can differ.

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

Two steps of section 6 run in other environments:

| Step | Environment | Versions |
|---|---|---|
| Export (6.2) | the app's `.venv` | torch 2.1.2+cu121, onnx 1.22.0, onnxruntime-gpu 1.18.1 |
| Precision models (6.3) | `deployment/modelopt` | nvidia-modelopt[onnx] 0.48.0, onnxruntime-gpu 1.30.0, onnx 1.21.0, torch 2.15.0 |

## 8. Tests

Run both from the repository root:

```bash
(cd deployment/python && uv run pytest tests --ignore=tests/equivalence -q)
PYTHONPATH=deployment/python .venv/bin/python -m pytest deployment/python/tests/equivalence -q
```

- **The library suite** runs in the library's own environment.
- **The equivalence suite** compares the library's processing, scoring and exported models with the
  app's code, so it runs in the app's `.venv`. It needs the GPU and the RADIal and CRUW datasets.
