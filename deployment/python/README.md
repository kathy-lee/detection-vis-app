# radar_detector — standalone radar object detection

A Python library that runs an exported radar detection model on one frame at a time, outside
the web app: no database, no web UI, no training workers. A model is handed over as a
**bundle** folder; the library loads the bundle and needs nothing else.

```python
from radar_detector import Detector

detector = Detector("/path/to/bundle", backend="onnx", precision="fp16")
result = detector.detect(frame, frame_id=42, timestamp=8.4)   # frame: the bundle's input array
result.detections      # [{"score", "class_id", "range_m", "azimuth_deg", "x_m", "y_m"}, ...]
result.maps            # {"freespace": bool array (256, 224)}
result.stage_times     # preprocess_s, inference_s, postprocess_s
```

- **One Detector per thread.** A Detector reuses its buffers for every frame, so it must not
  be called from two threads at once; for parallel use, create one Detector per thread.
- **Errors** are typed: `BundleError` (unknown format version, schema violation, changed
  files), `InputError` (wrong shape or dtype, NaN or infinity in the frame), `BackendError`
  (unknown backend or precision, CUDA provider not active, precision file missing),
  `EngineError` (TensorRT engine missing, stale or failed to build).
- **Logging** goes through Python's `logging`; the library never prints.

Supported so far: T-FFTRadNet on RADIal (RD input), on the GPU:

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
│   ├── model.pth                          # weights for the PyTorch backends (later)
│   └── engine_cache/                      # TensorRT engines for this PC, rebuildable, not delivered
└── <training run>_evaluation/             # about the bundle, never delivered
    ├── radial_test_ground_truth.npz       # test frames' labels, written by export
    ├── calibration_sample_ids.csv         # training frames for FP16 range checks and INT8 calibration
    └── benchmark/<date>/                  # report.md and report.json of each benchmark run
```

`deployment/bundle_schema.json` defines `bundle.json`; the library checks the format
version, the schema and every file's checksum before it runs anything.

`preprocessing.in_graph` says which input steps the model does itself: `["layout",
"normalize"]` (the default export: the model takes the stored frame as a float32 view),
`["normalize"]`, or `[]` (the library does both and `preprocessing` holds `input_mean` and
`input_std`). Those constants appear only when the normalisation is not in the graph, so it
is never applied twice.

## Commands

Data locations come from the repository's `.env`. The tools are not part of the installed
package (the wheel holds `radar_detector` only), so they run from `deployment/python`, where
Python finds the `tools` folder; only the export runs from the repository root.

Export a training run (repository root, app `.venv`; the reference evaluation runs the 1035
test frames on the GPU). By default the input layout and normalisation are exported inside
`model.onnx`, which then takes the stored frame as a float32 view, so the library's
preprocessing only checks the frame and hands it over: on the RTX 3090 PC this cut TensorRT
FP16's preprocess + inference from 18.4 to 7.2 ms median at equal accuracy.
`--input-transform numpy` keeps both in the library's NumPy preprocessing instead:

```
.venv/bin/python deployment/python/tools/export.py T_FFTRadNet_RADIal_Nov-24-2026_22:01:40 --epoch 131
```

The other commands, from `deployment/python`:

Make the FP16 and INT8 model files and record them in `bundle.json` (runs NVIDIA Model
Optimizer (ModelOpt) in the `deployment/modelopt` environment, on the 256 calibration frames;
needs the GPU and the RADIal data):

```
cd deployment/python && uv run python -m tools.make_precision_models BUNDLE
```

Build the TensorRT engines ahead of time (every precision the bundle has a file for):

```
cd deployment/python && uv run python -m tools.build_engine BUNDLE [--precisions fp32,fp16,int8]
```

Replay a RADIal sequence at the radar's 5 frames per second, printing detections and stage
times and logging them as JSON lines:

```
cd deployment/python && uv run python -m tools.replay BUNDLE --fps 5 --log replay.jsonl
```

Benchmark every backend and precision the bundle has a model file for on the test frames
(refuses to run while a training run or another GPU job is active; TensorRT engines must be
built first with `tools.build_engine`, a missing one gives a failed row):

```
cd deployment/python && uv run python -m tools.benchmark BUNDLE [--backends onnx,tensorrt] [--precisions fp32,fp16,int8]
```

`tools/benchmark_settings.json` holds the accuracy tolerance (default: at most 1.0 point
below the bundle's `reference_accuracy` per metric, overridable per network and metric or
with `--max-drop`) and the sensor rate for the deadline line (5 Hz for RADIal).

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
after remaking a model file), or when no setting passes the accuracy tolerance:

```
cd deployment/python && uv run python -m tools.release BUNDLE [--report PATH] [--out DIR]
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
cd deployment/python && uv run pytest tests --ignore=tests/equivalence -q
PYTHONPATH=deployment/python .venv/bin/python -m pytest deployment/python/tests/equivalence -q
```

The first set runs in the library's environment. The second compares the library's
processing, scoring and exported model with the app's code, so it runs in the app's `.venv`;
it needs the GPU and the RADIal data.
