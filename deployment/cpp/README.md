# radar_detector for C++ — standalone radar object detection

## 1. What it is

The C++ counterpart of the Python library in [`../python`](../python/README.md). It runs the same
model bundles and returns the same detections, without Python. Version 0.1.0.

A bundle is a folder with the network (`model.onnx` and its variants per precision) and a
`bundle.json` that describes the input, the processing constants and the reference accuracy. The
bundles are made by the Python tools; this library only reads them.

What it supports today:

| | |
|---|---|
| Networks | T-FFTRadNet on RADIal (one frame per call), bundles whose preprocessing is inside the network graph; T-RODNet on CRUW (a window of 16 frames) |
| Backend | TensorRT on an NVIDIA GPU (graphics processing unit) |
| Precisions | 32-bit floating point (fp32), 16-bit floating point (fp16), 8-bit integer (int8) |

Of the window settings in the Python library, `combine` `nms` and `fill` `repeat_first` are not
supported; a bundle that asks for them is refused.

The C++ library returns the same detections in the same order as the Python library 0.2.2, in all
three precisions: on the 1,035 RADIal test frames for T-FFTRadNet, and on the four CRUW test
recordings (about 4,400 frames) for T-RODNet, also when a frame is missing from a recording.

## 2. Build from source and run the tests

This section is for someone working in this repository: it builds the library and its programs in
place and runs the tests. It does not install the library for another program.

Needed: a C++20 compiler, CMake 3.24 or newer, Ninja, an NVIDIA driver of branch 580 or later, and
TensorRT and the CUDA runtime (section 2.1). The helper libraries are in `third_party/`; the build
downloads nothing.

### 2.1 Set up TensorRT and CUDA

The library is built against TensorRT and the CUDA runtime. Neither is installed system-wide:
both are unpacked archives under one folder, here called `<DETECTION_SDK_ROOTDIR>`. It was tested
with TensorRT 11.5.0.63 and CUDA 13.5.37.

1. Download from NVIDIA:
   - the TensorRT archive for Linux x86_64 and CUDA 13 (a `.tar.zst` file, behind NVIDIA's licence
     page);
   - two CUDA archives from NVIDIA's redistributable packages: `cuda_cudart` (the runtime) and
     `cuda_crt` (headers the runtime's headers need).
2. Unpack the TensorRT archive into `<DETECTION_SDK_ROOTDIR>/tensorrt` and both CUDA archives into
   `<DETECTION_SDK_ROOTDIR>/cuda`, each without the archive's own top folder, so that `include`
   and `lib` lie directly inside.
3. Name the folder in the repository's `.env`: `DETECTION_SDK_ROOTDIR=<the folder>`.

The build looks for these files and stops with a message naming the first one that is missing:

| Folder | Files it needs | Used for |
|---|---|---|
| `<DETECTION_SDK_ROOTDIR>/tensorrt` | `include/NvInfer.h`, `include/NvOnnxParser.h`, `lib/libnvinfer.so`, `lib/libnvonnxparser.so` | running the network and reading `model.onnx` |
| `<DETECTION_SDK_ROOTDIR>/cuda` | `include/cuda_runtime.h`, `include/crt/host_config.h`, `lib/libcudart.so` | GPU memory and copying data to and from the GPU |

It also checks that TensorRT's major version is 11 and refuses any other.

### 2.2 Build and test

From `deployment/cpp`. The first line loads `DETECTION_SDK_ROOTDIR` from `.env` into the shell, so
that the build finds the two folders:

```bash
set -a; source ../../.env; set +a
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build --output-on-failure -L unit    # no GPU needed
ctest --test-dir build --output-on-failure -L gpu     # needs the GPU
ctest --test-dir build --output-on-failure -L data    # needs the bundles and their reference files
```

The build gives the library `radar_detector` and four programs:

| Program | Source | What it does |
|---|---|---|
| `build/tools/cpp_build_engine` | `tools/build_engine.cpp` | Builds the TensorRT engines of a bundle ahead of time |
| `build/tools/cpp_benchmark` | `tools/benchmark.cpp` | Plays the test frames through the library and writes results and times to files |
| `build/tools/cpp_replay` | `tools/replay.cpp` | Plays one recording at the sensor's frame rate, as a live sensor would, and prints every result |
| `build/tests/cpp_tests` | `tests/` | The tests |

The programs are built only when this folder is the top-level project. A project that includes
the library with `add_subdirectory` gets the library alone.

## 3. Use the library

```cpp
#include <radar_detector/detector.hpp>

radar_detector::Options options;
options.precision = "fp16";
radar_detector::Detector detector("/path/to/bundle", options);

// frame: the bytes of one frame in the bundle's input layout
radar_detector::FrameInfo info;
info.frame_id = 42;                      // returned unchanged with the frame's result
std::vector<radar_detector::Result> results = detector.detect(frame, info);
for (const radar_detector::Result& result : results) {
    for (const radar_detector::Detection& detection : result.detections) {
        // detection.range_m, detection.azimuth_deg, detection.score, ...
    }
}
```

The public interface is the six headers in `include/radar_detector/`. They include nothing from
TensorRT or CUDA.

| Header | Content |
|---|---|
| `detector.hpp` | `Detector` and its `Options` |
| `types.hpp` | `Result`, `Detection`, `Map`, `Candidates`, `FrameInfo`, `DetectOptions`, `StageTimes` |
| `bundle.hpp` | `Bundle`: what `bundle.json` says |
| `errors.hpp` | `BundleError`, `InputError`, `BackendError`, `EngineError` |
| `logging.hpp` | Where the library's messages go |
| `version.hpp` | The version string |

## 4. How it works

### 4.1 Creating a detector

```mermaid
flowchart TD
    U["Detector(bundle folder, options)"] --> B["read bundle.json,<br/>check it against the schema,<br/>check the files' checksums"]
    B --> M["pick the network module<br/>for the bundle's network and dataset"]
    M --> C{"engine for this precision<br/>in bundle/engine_cache<br/>and still valid?"}
    C -- yes --> L[load the engine]
    C -- "no, build_engine = true" --> N["build the engine from the model file<br/>(minutes), store it in the cache"]
    C -- "no, build_engine = false" --> X[EngineError]
    N --> L
    L --> W["run the warm-up frames"]
    W --> R[detector ready]
```

An engine is TensorRT's compiled form of a model file for one GPU model. It is valid only for the
model file, GPU model, TensorRT version and CUDA version it was built with. The cache is shared
with the Python library: an engine built by one is used by the other.

The checksums are SHA-256 (Secure Hash Algorithm, 256 bits) over every file listed in `bundle.json`
and over the cached engine, several hundred megabytes in all. On a processor with the SHA
instructions the library computes them with those instructions (about 2 GB per second on the
workstation); on any other processor it uses PicoSHA2, which gives the same checksums about 14 times
more slowly. The library asks the processor when it runs, so one build serves both.

### 4.2 One frame

```mermaid
flowchart TD
    F["detect(frame, info)"] --> K{"right size,<br/>no NaN or infinite values?"}
    K -- no --> E1[InputError]
    K -- yes --> P["module.preprocess<br/>frame into the network input"]
    P --> I["backend.run<br/>the network on the GPU"]
    I --> O{"outputs free of<br/>NaN and infinite values?"}
    O -- no --> E2[BackendError]
    O -- yes --> Q["module.postprocess<br/>outputs to detections and maps"]
    Q --> D["return the results<br/>(one for a single-frame model)"]
```

The detector stays usable after an `InputError` or a `BackendError`. `last_call()` gives the times
of the three stages: preprocess (with the check), inference, postprocess.

For T-FFTRadNet on RADIal, `module.postprocess` does this:

1. decode the detection map into candidate points (range, azimuth, score);
2. remove overlapping boxes, highest score first; of equal scores the later candidate first;
3. turn the segmentation output into the free-space map.

### 4.3 A model that takes a window of frames

Some networks take the last frames together, for example 16. The bundle's `temporal` block says
how many frames a window holds (`window`), after how many new frames the network runs again
(`stride`), which positions of the window each run predicts (`covers`) and how predictions of the
same frame by several runs are combined (`combine`: `mean`, `max` or `latest`). The meaning of the
fields is the same as in the Python library.

`detect()` is still called once per frame. It returns no result, one, or several, and each result
names the frame it describes.

```mermaid
flowchart TD
    F["detect(frame, info)"] --> K{"right size,<br/>no NaN or infinite values?"}
    K -- no --> E1["InputError,<br/>the next frame counts as a gap"]
    K -- yes --> G{"frames missing<br/>before this one?"}
    G -- yes --> FL["return the pending results marked partial,<br/>start the window again"]
    FL --> P
    G -- no --> P["module.preprocess into the window store"]
    P --> C{"does a window<br/>end on this frame?"}
    C -- "no (still filling,<br/>or between strides)" --> N["return nothing new"]
    C -- yes --> A["window store writes the window<br/>into the network input"]
    A --> I["backend.run<br/>the whole window, one call"]
    I --> AL["aligner: spread the outputs onto their frames,<br/>combine overlapping predictions"]
    AL --> Q["module.postprocess<br/>for each frame that is final now"]
    Q --> D["return the results,<br/>each naming its frame"]
```

Example: with `window` 4 and `stride` 2, the network runs on frames 0–3, then 2–5, then 4–7.
Frames 2 and 3 are predicted twice and `combine` `mean` averages the two. The result for frame 2
is returned with frame 5, three frames after it came in (`delay_frames` 3).

A gap is noticed from `info.seq`, a counter that rises by 1 per sensor frame, or from
`info.timestamp_s` together with the frame period in the bundle. A frame that is refused, or whose
inference fails, breaks the window in the same way. After a gap no window joins frames from both
sides of it, and the results that lost a prediction because of it are marked `partial`. At the end
of a recording, `flush()` returns the results still pending; these are not partial.

For T-RODNet on CRUW, the network returns three confidence maps per frame (pedestrian, cyclist,
car), and `module.postprocess` does this for each frame:

1. find the peaks of each map: cells over the threshold that are higher than their neighbours;
2. per class, remove peaks too close to a stronger one (object location similarity);
3. keep the 20 strongest over all classes.

### 4.4 The files in src/

An arrow means "uses".

```mermaid
flowchart TD
    subgraph public["include/radar_detector/ (public headers)"]
        H["detector.hpp, bundle.hpp, types.hpp,<br/>errors.hpp, logging.hpp, version.hpp"]
    end

    subgraph entry["entry"]
        DET["detector.cpp<br/>Detector: puts the parts together"]
    end

    subgraph bundle["reading the bundle"]
        BUN["bundle.cpp<br/>reads and checks bundle.json"]
        SCH["bundle_schema.cpp.in<br/>the schema, built into the library"]
        ART["precision_artifacts.cpp<br/>which model file per precision"]
        CON["temporal/contract.cpp<br/>checks the window settings"]
    end

    subgraph run["running frames"]
        PIP["pipeline.cpp<br/>one frame: check, preprocess,<br/>inference, check, postprocess"]
        CHK["checks.cpp<br/>finds NaN and infinite values"]
    end

    subgraph temporal["temporal/ (windows of frames)"]
        GAP["gaps.cpp<br/>notices missing frames"]
        STO["window_store.cpp<br/>keeps the last frames,<br/>writes the window"]
        ALI["aligner.cpp<br/>outputs to their frames,<br/>combines overlaps"]
    end

    subgraph networks["networks/ (one module per network and dataset)"]
        MOD["module.hpp<br/>interface NetworkModule"]
        REG["registry.cpp<br/>picks the module for a bundle"]
        RAD["t_fftradnet/radial.cpp<br/>T-FFTRadNet on RADIal"]
        COM["t_fftradnet/common.cpp<br/>decode, box suppression"]
        CRU["t_rodnet/cruw.cpp<br/>T-RODNet on CRUW:<br/>frame layout, peaks, suppression"]
    end

    subgraph backends["backends/ (running the network)"]
        BAC["backend.hpp<br/>interface Backend"]
        TRT["tensorrt_backend.cpp<br/>TensorRT and CUDA calls"]
        ENG["engine_cache.cpp<br/>engines on disk and their records"]
    end

    subgraph helpers["helpers"]
        SHA["sha256.cpp<br/>checksums"]
        LOG["logging.cpp, log.hpp<br/>messages"]
    end

    H --> DET
    DET --> BUN
    DET --> REG
    DET --> TRT
    DET --> PIP
    BUN --> SCH
    BUN --> CON
    BUN --> SHA
    DET --> ART
    PIP --> MOD
    PIP --> BAC
    PIP --> CHK
    PIP --> CON
    PIP --> GAP
    PIP --> STO
    PIP --> ALI
    REG --> RAD
    REG --> CRU
    CRU --> MOD
    RAD --> MOD
    RAD --> COM
    TRT --> BAC
    TRT --> ENG
    TRT --> LOG
    ENG --> SHA
    DET --> LOG
```

The two interfaces keep the parts apart:

- **`NetworkModule`** (`networks/module.hpp`) is everything that depends on the network and the
  dataset: the input size, preprocessing and postprocessing. A new network is a new module, listed
  in `registry.cpp`.
- **`Backend`** (`backends/backend.hpp`) is everything that runs the network: it offers the memory
  of the network input and a `run()` that returns the outputs. Only `tensorrt_backend.cpp` and
  `engine_cache.cpp` include TensorRT and CUDA headers.

`pipeline.cpp` knows only these two interfaces. The tests therefore run the whole path of a frame
with a small made-up backend, without a GPU.

### 4.5 The files in tools/

```mermaid
flowchart TD
    subgraph lib["the library"]
        DETECTOR["Detector<br/>(public headers)"]
        INTERNAL["tensorrt_backend, bundle data<br/>(internal headers in src/)"]
    end

    subgraph be["cpp_build_engine"]
        BE["build_engine.cpp<br/>main"]
        BEO["build_engine_options.hpp<br/>reads the command line"]
    end

    subgraph bm["cpp_benchmark"]
        BM["benchmark.cpp<br/>main"]
        BMO["benchmark_options.hpp<br/>reads the command line"]
        FR["frame_reader.cpp<br/>frame list, reads frames<br/>ahead on a second thread"]
        RF["run_files.cpp<br/>writes run.json and the<br/>results per recording"]
        NPY["npy.hpp<br/>reads and writes .npy files"]
    end

    subgraph rp["cpp_replay"]
        RP["replay.cpp<br/>main"]
        RPO["replay_options.hpp<br/>reads the command line,<br/>picks rate and recording"]
        RPL["replay_loop.cpp<br/>paces the frames, marks late ones,<br/>prints and logs the results"]
    end

    PYF["Python: tools.cpp.frame_list<br/>writes frames.json"]
    PYB["Python: tools.benchmark, tools.cpp.compare<br/>score the results, compare with Python"]
    CACHE[("bundle/engine_cache")]
    OUT[("output folder")]

    BE --> BEO
    BE --> INTERNAL
    BE --> CACHE
    BM --> BMO
    BM --> FR
    BM --> RF
    BM --> DETECTOR
    RP --> RPO
    RP --> RPL
    RP --> FR
    RP --> DETECTOR
    FR --> NPY
    RF --> NPY
    PYF --> FR
    RF --> OUT
    OUT --> PYB
    CACHE --> DETECTOR
```

- **`cpp_build_engine <bundle> [--precisions fp32,fp16,int8] [--check]`** builds the engines into
  `<bundle>/engine_cache`, so that a detector with `build_engine = false` starts without building.
  It is the only tool that uses internal headers of the library; a program of your own needs the
  public ones only.
- **`cpp_benchmark <bundle> --frames <frames.json> --out <folder> [--precision fp32]`** plays the
  frames of a frame list through a `Detector` and writes the times of every frame and all results
  to files. It uses the library through the public headers, as your own program would. It scores
  nothing itself: the Python benchmark starts it, reads its files and puts a row for C++ beside
  the Python rows in the report:

  ```bash
  # from ../python
  uv run python -m tools.benchmark <bundle> --backends tensorrt --cpp-build ../cpp/build
  uv run python -m tools.cpp.compare <bundle> --cpp-build ../cpp/build --precision fp16
  ```

- **`cpp_replay <bundle> --frames <frames.json> [--recording <name>] [--fps F | --max-speed]
  [--precision fp32] [--log <file>] [--limit N]`** plays one recording of the frame list at the
  sensor's frame rate, to show whether the library keeps up with a live sensor. Frame number k is
  handed to the detector no earlier than k / rate seconds after the start. A frame that starts
  later than that, because the frames before it took too long, is marked `LATE`; no frame is
  skipped. The tool prints one line per result and a summary at the end, and with `--log` writes
  every result as one line of JSON (JavaScript Object Notation):

  ```bash
  # from ../python: write the frame list once
  uv run python -m tools.cpp.frame_list <bundle>
  # from this folder
  build/tools/cpp_replay <bundle> --frames <bundle>_evaluation/cpp/frames.json --precision fp16
  ```

  ```text
  recording 2019_04_09_BMS1001, 897 frames, 30.0 frames per second
  frame 15 (delay 0)  1 det  read 0.5 wait 0.0 pre 0.0 inf 18.6 post 0.1 total 18.8 ms  r=4.5m az=-29.7° s=0.92
  frame 16 (delay 0)  1 det  read 0.5 wait 0.0 pre 0.0 inf 18.6 post 0.1 total 18.7 ms  r=4.5m az=-29.7° s=0.94
  ...
  897 frames in, 882 results out, 0 frames late
  ```

  This is the T-RODNet stream bundle in FP16 on the RTX 3090. The first result is for frame 15,
  because the network needs 16 frames before its first run; that is why 15 fewer results come out
  than frames go in. Each line gives the time to read the frame from disk, the time the loop
  waited for it, the library's three stages, their total, and up to three detections (range,
  azimuth, score).

  The rate is the one in the bundle (`temporal.frame_period_s`) unless `--fps` gives another. A
  bundle without it, such as the T-FFTRadNet one, needs `--fps` (RADIal's radar delivers 5 frames
  per second) or `--max-speed`. `replay.cpp` is also a longer example of a program that uses the
  library.

  `frame_reader.cpp`, `run_files.cpp` and `replay_loop.cpp` are built as a small static library,
  `rd_tools`, so that the tests can use them too.
