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

**If you received this folder in a release.** A release folder holds this folder as
`library/cpp/`, the model as `bundle/`, the benchmark report that accepted the pair in
`acceptance/`, and `RELEASE_NOTES.md` with the recommended settings. The folder builds on its own:
it carries the bundle schema (`bundle_schema.json`) and the small test models
(`tests/data/models/`). Read sections 2 to 4, and where a command names a bundle, pass the
release's `bundle/` folder. The release is made with the Python tool `tools.release --library cpp`,
described in the README of the Python library.

**Where to read on.** To use the library in a program of your own, read sections 2 to 4. Section 5
explains what happens inside. Section 6 is for work on the library itself, section 7 tries a whole
release as its receiver would, and section 8 lists the differences from the Python library.

## 2. What you need to build and run the library

The library always comes as source code and is built with CMake on the PC that runs it. That is
so in a release, where this folder is `library/cpp/`, and in the repository, where it is
`deployment/cpp/`. This section holds for both.

| Needed | Tested with |
|---|---|
| Linux on x86_64 | glibc 2.39 |
| An NVIDIA GPU and driver of branch 580 or later | GeForce RTX 3090, drivers 580.178.04 and 580.196.11 |
| A C++20 compiler | g++ 13.3 |
| CMake 3.24 or newer, and Ninja or Make | CMake 3.28.3 with Ninja |
| TensorRT 11 with its C++ headers | 11.5.0.63 |
| The CUDA runtime with its headers | 13.5.37 |

The helper libraries (a JSON parser, a JSON schema validator, a checksum routine, a test framework)
are in `third_party/` as source; the build downloads nothing. No Python is needed to build or run
the library. Python is needed only for the tools that make bundles and score results, which are
part of the Python library.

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
3. Tell the build where the folder is, through the environment variable `DETECTION_SDK_ROOTDIR`.
   In this repository it is a line in `.env`: `DETECTION_SDK_ROOTDIR=<the folder>`. Elsewhere,
   `export DETECTION_SDK_ROOTDIR=<the folder>` does the same. Instead of the variable, the two
   folders can be given to CMake directly: `-DTENSORRT_ROOT=<folder> -DCUDA_ROOT=<folder>`.

The build looks for these files and stops with a message naming the first one that is missing:

| Folder | Files it needs | Used for |
|---|---|---|
| `<DETECTION_SDK_ROOTDIR>/tensorrt` | `include/NvInfer.h`, `include/NvOnnxParser.h`, `lib/libnvinfer.so`, `lib/libnvonnxparser.so` | running the network and reading `model.onnx` |
| `<DETECTION_SDK_ROOTDIR>/cuda` | `include/cuda_runtime.h`, `include/crt/host_config.h`, `lib/libcudart.so` | GPU memory and copying data to and from the GPU |

It also checks that TensorRT's major version is 11 and refuses any other.

## 3. Build the library and install it for your program

This section is for someone who wants the library in a program of their own. It builds the source
and installs the result into a folder that the program is then linked against.

### 3.1 Build the library and install it

From the folder that holds this README (`library/cpp/` in a release, `deployment/cpp/` in the
repository), with `DETECTION_SDK_ROOTDIR` set (section 2.1):

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure -L unit      # optional; needs no GPU
cmake --install build --prefix <install folder>
```

The install folder then holds everything another project needs:

| Path under the install folder | Content |
|---|---|
| `include/radar_detector/` | the six public headers |
| `lib/libradar_detector.a` | the library, as a static library |
| `lib/cmake/radar_detector/` | the files with which CMake finds the library |
| `share/doc/radar_detector/licenses/` | the licences of the helper libraries built into the library |

Besides the library, the build gives five programs. They are not installed; they stay in `build/`:

| Program | Source | What it does |
|---|---|---|
| `build/tools/cpp_build_engine` | `tools/build_engine.cpp` | Builds the TensorRT engines of a bundle ahead of time |
| `build/tools/cpp_benchmark` | `tools/benchmark.cpp` | Plays the test frames through the library and writes results and times to files |
| `build/tools/cpp_replay` | `tools/replay.cpp` | Plays one recording at the sensor's frame rate, as a live sensor would, and prints every result |
| `build/tools/cpp_example` | `tools/example.cpp` | The smallest complete program: frames in, detections printed |
| `build/tests/cpp_tests` | `tests/` | The tests |

Section 5.5 describes the four tools and their options, section 6 the tests. The programs are built
only when this folder is the top-level project; a project that includes the library with
`add_subdirectory` (section 3.2) gets the library alone.

### 3.2 Link it into your program

A project that uses the installed library needs these lines in its `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.24)
project(my_program LANGUAGES CXX)

find_package(radar_detector 0.1 REQUIRED)

add_executable(my_program main.cpp)
target_link_libraries(my_program PRIVATE radar_detector::radar_detector)
```

and is configured with the install folder named:

```bash
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=<install folder>
cmake --build build
```

The one target brings the header folder, C++20 and the libraries of TensorRT and CUDA with it. Your
own code includes only headers of `radar_detector`; it needs no header of TensorRT or CUDA.
`tests/outside_project/` is such a project, and a test builds it against a fresh installation.

Because the library is static, your program is linked with TensorRT and the CUDA runtime, so
`find_package` looks for the two folders again. It takes them from `-DTENSORRT_ROOT` and
`-DCUDA_ROOT` if given, else from `DETECTION_SDK_ROOTDIR` if set, else from where they were when
the library was built.

**Without installing.** A project can also include this folder directly. It then gets the library
alone, without the tools and tests, under the same target name:

```cmake
add_subdirectory(<path to this folder> radar_detector)
target_link_libraries(my_program PRIVATE radar_detector::radar_detector)
```

The library then takes the build type of your project. Built on its own, it defaults to `Release`.

### 3.3 Where your program finds TensorRT and CUDA when it runs

TensorRT and the CUDA runtime are shared libraries (`libnvinfer.so`, `libnvonnxparser.so`,
`libcudart.so`) in the two folders of section 2.1. They are not copied anywhere.

- **A program in its build folder** finds them by itself: CMake writes the two `lib` folders into
  the program as its library search path.
- **A program you install or copy elsewhere** loses that search path, because CMake removes it on
  installation by default. Either keep it, by setting `CMAKE_INSTALL_RPATH` to the two `lib`
  folders in your project, or name the folders when you start the program:

  ```bash
  LD_LIBRARY_PATH=<DETECTION_SDK_ROOTDIR>/tensorrt/lib:<DETECTION_SDK_ROOTDIR>/cuda/lib ./my_program
  ```

- **If the two folders are moved** after the build, the same applies.

One detail explains a linker option that the library passes on to your program
(`--disable-new-dtags`). While it builds an engine, TensorRT loads further libraries from its own
folder by name. The search path that linkers write by default serves only the libraries a program
names itself, not those loaded later by another library. The option selects the older form of the
search path, which serves both.

## 4. Use the library in your program

Sections 4.1 to 4.3 follow one call from start to end: an example, what you pass in and what you
get back. Sections 4.4 to 4.6 cover what a real program needs in addition: what to do between
recordings and at missing frames, how to handle errors, and an optional way to save time per frame.

### 4.1 First example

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

`tools/example.cpp` is this as a complete program, with error handling. It reads frames from
`.npy` files (NumPy's array format, in which the Python tools store frames) and prints the
detections:

```bash
build/tools/cpp_example <bundle> <frame.npy> [<frame.npy> ...]
```

The public interface is the six headers in `include/radar_detector/`. They include nothing from
TensorRT or CUDA.

| Header | Content |
|---|---|
| `detector.hpp` | `Detector` and its `Options` |
| `types.hpp` | `Result`, `Detection`, `Map`, `Candidates`, `FrameInfo`, `DetectOptions`, `StageTimes` |
| `bundle.hpp` | `Bundle`: what `bundle.json` says, for example the class names, and the shape and value type a frame must have (`input_shape()`, `input_dtype()`, `input_layout()`) |
| `errors.hpp` | `BundleError`, `InputError`, `BackendError`, `EngineError` |
| `logging.hpp` | Where the library's messages go |
| `version.hpp` | The version string |

### 4.2 What you pass in

`Detector(bundle folder, options)` loads the bundle. The options:

| Option | Default | Meaning |
|---|---|---|
| `precision` | `"fp32"` | `"fp32"`, `"fp16"` or `"int8"`; each runs the bundle's own model file for it. |
| `device_id` | 0 | Which GPU. |
| `warmup_frames` | 10 | Network runs at loading, so that the first real frame is not slow. |
| `build_engine` | `true` | `false` refuses to build a TensorRT engine and needs one made earlier with `cpp_build_engine`, so that a deployed program never spends minutes building by surprise. |

`detect(frame, info)` takes one frame:

| Argument | Meaning |
|---|---|
| `frame` | The bytes of one radar frame, as a view (`std::span<const std::byte>`) of your memory, in the shape and data type that `input` in `bundle.json` names. T-FFTRadNet takes complex numbers of two 32-bit floats (512 range, 256 Doppler, 16 receivers; 16.8 MB). T-RODNet takes 32-bit floats (128 range, 128 azimuth, 2 for real and imaginary part; 0.13 MB). The library does not keep the view after the call. |
| `info.frame_id` | Your label for the frame. Its result carries the same label. |
| `info.timestamp_s` | Optional. The frame's time **in seconds**. |
| `info.seq` | Optional. The sensor's frame counter, which rises by 1 per frame. It lets the library notice a missing frame. |
| `options.keep_candidates` | Optional. Also return the points before thresholding, which accuracy scoring needs. |

### 4.3 What you get back

`detect()` returns a **vector** of results, oldest first. A single-frame model returns exactly one
per call. A window model returns an empty vector while its first window fills; later the vector
may hold results for earlier frames. The results own their data and stay valid after the detector
is gone.

Each `Result` describes one frame:

| Field | Meaning |
|---|---|
| `frame_id`, `timestamp_s` | The label and time of the frame that the result describes. |
| `detections` | The detected objects, highest score first (below). |
| `delay_frames` | How many frames after the described frame the result came out. |
| `n_predictions` | How many network runs predicted this frame. |
| `partial` | `true` if a gap reduced the predictions. The natural start and end of a recording do not count. |
| `maps` | Further outputs of the model by name: T-FFTRadNet's `freespace` map. Empty for T-RODNet. A `Map` holds a shape, an element type and the elements as bytes in row-major order. |
| `source_frame_ids` | The frames the result was computed from. |
| `stage_times` | Seconds spent on preprocessing, inference and post-processing. |
| `candidates` | Only with `keep_candidates`: the points before thresholding. |

Each `Detection`:

| Field | Meaning |
|---|---|
| `score` | How confident the model is; higher is more confident. |
| `class_id` | Position in the bundle's class list (`detector.bundle().class_names()`): 0 vehicle for T-FFTRadNet; 0 pedestrian, 1 cyclist, 2 car for T-RODNet. |
| `range_m`, `azimuth_deg` | Distance in metres and horizontal angle in degrees, 0 straight ahead. |
| `x_m`, `y_m` | The same position in metres: `x_m` to the right of the sensor, `y_m` ahead of it. |

`detector.last_call()` gives the three stage times of the last `detect()` call, and
`detector.load_seconds()` how long creating the detector took.

### 4.4 Between recordings and at missing frames: `flush()` and `reset()`

Between two recordings, call one of these, so that no window joins frames from both:

- `flush()` returns the results still pending, then resets the detector.
- `reset()` discards pending results and starts afresh.

A missing frame within a recording is a **gap**. On a gap, `detect()` returns the results still
pending from the old window, marked `partial`, starts a new window and logs a warning. The library
notices a gap in two ways:

- **With `seq` on both frames:** any step other than 1 is a gap.
- **Otherwise, with timestamps and a frame period in the bundle:** a time that goes backwards or
  advances by more than 1.5 periods is a gap.

Timestamps must be in seconds. In milliseconds every frame looks like a gap, so the window never
fills and no results come. Without counters or usable timestamps, call `flush()` or `reset()`
yourself where frames are missing.

### 4.5 Handling errors, threads and logging

The library reports problems by exceptions. All four derive from `radar_detector::Error`, which
derives from `std::runtime_error`:

| Error | Cause |
|---|---|
| `BundleError` | The bundle folder is missing or damaged, a file was changed, or the bundle asks for something this library does not support. |
| `InputError` | A frame of the wrong size, or with NaN (not a number) or infinite values. |
| `BackendError` | The network cannot run as asked (an unknown precision, or the bundle has no model file for it), or NaN or infinite values in the network's output. |
| `EngineError` | No usable TensorRT engine: none is cached and building was not allowed, or the build failed. Also a failure of CUDA or TensorRT while loading or running the network. |

After an `InputError` or a `BackendError` from `detect()` the detector stays usable. For a window
model the refused or failed frame counts as a gap.

`detect()` can also throw an `EngineError`, when CUDA or TensorRT fails while the network runs, for
example because the GPU stopped responding. The frame counts as a gap in the same way, but such a
failure seldom goes away with the next frame. A program that skips bad frames should therefore
catch `InputError` and `BackendError` for the frame, and treat `EngineError` as a reason to stop.

**One Detector per thread.** A detector reuses its buffers for every frame, so it must not be
called from two threads at once. For parallel use, create one detector per thread.

**Logging.** By default the library writes warnings and errors to the standard error output and
drops the rest. `radar_detector::set_log_function` (in `logging.hpp`) sends every message, with
its level, to a function of yours instead.

### 4.6 Saving one copy of the frame: `frame_buffer()`

`detect()` copies the frame into memory from which the GPU can fetch it. For a large frame this
copy is measurable: about 0.9 ms for a RADIal frame of 16.8 MB.

`detector.frame_buffer()` returns that memory, sized for exactly one frame. A program that writes
the frame there in the first place (for example as the destination of its read from the sensor)
and passes the same memory to `detect()` saves the copy:

```cpp
std::span<std::byte> buffer = detector.frame_buffer();
read_next_frame_into(buffer);            // your own function
detector.detect(buffer, info);
```

This holds for a single-frame model whose frame is the network's input as it is, which is the case
for the T-FFTRadNet bundles this library supports. For a window model the frame is copied into the
window as usual, and the call works the same way.

## 5. How it works

### 5.1 Creating a detector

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

### 5.2 One frame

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

The detector stays usable after an `InputError` or a `BackendError`. If CUDA or TensorRT fails in
`backend.run`, the call ends with an `EngineError` (section 4.5). `last_call()` gives the times
of the three stages: preprocess (with the check), inference, postprocess.

For T-FFTRadNet on RADIal, `module.postprocess` does this:

1. decode the detection map into candidate points (range, azimuth, score);
2. remove overlapping boxes, highest score first; of equal scores the later candidate first;
3. turn the segmentation output into the free-space map.

### 5.3 A model that takes a window of frames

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
    G -- yes --> FL["keep the results still pending, marked partial,<br/>for this call's return; start the window again"]
    FL --> P
    G -- no --> P["module.preprocess into the window store"]
    P --> C{"does a window<br/>end on this frame?"}
    C -- "no (still filling,<br/>or between strides)" --> N["return what a gap left pending,<br/>otherwise nothing"]
    C -- yes --> A["window store writes the window<br/>into the network input"]
    A --> I["backend.run<br/>the whole window, one call"]
    I --> AL["aligner: spread the outputs onto their frames,<br/>combine overlapping predictions"]
    AL --> Q["module.postprocess<br/>for each frame that is final now"]
    Q --> D["return the results, after any a gap left pending,<br/>each naming its frame"]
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

### 5.4 The files in src/ and how they use each other

A solid arrow means "uses". A dotted arrow means "implements what the public headers declare".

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

    DET -. implements .-> H
    BUN -. implements .-> H
    LOG -. implements .-> H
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
    PIP --> LOG
    ALI --> MOD
    MOD --> BAC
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

### 5.5 The files in tools/ and how they use each other

An arrow means "uses", or for the two stores "reads" or "writes".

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
    end

    subgraph shared["shared by the tools"]
        FR["frame_reader.cpp<br/>frame list, reads frames<br/>ahead on a second thread"]
        RF["run_files.cpp<br/>writes run.json and the<br/>results per recording"]
        NPY["npy.hpp<br/>reads and writes .npy files"]
    end

    subgraph ex["cpp_example"]
        EX["example.cpp<br/>main"]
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
    RPO --> BMO
    RPO --> FR
    EX --> NPY
    EX --> DETECTOR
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

- **`cpp_example <bundle> <frame.npy> [<frame.npy> ...]`** is the smallest complete program
  (section 4.1).

  `frame_reader.cpp`, `run_files.cpp` and `replay_loop.cpp` are built as a small static library,
  `rd_tools`, so that the tests can use them too.

## 6. Work on the library: build in place and run the tests

This section is for someone who changes the library in this repository. The build is the same as
in section 3.1, without the install step: the library and its programs stay in `build/`, and the
tests are run from there.

In a release, the `unit` and `gpu` groups run in the same way once `DETECTION_SDK_ROOTDIR` is set
(section 2.1); a release has no `.env`. The `data` group needs the repository's bundles and their
reference files and is not for a release.

From `deployment/cpp`. The first line loads `DETECTION_SDK_ROOTDIR` and `MODEL_ROOTDIR` from `.env`
into the shell, so that the build finds TensorRT and CUDA and the tests find the bundles:

```bash
set -a; source ../../.env; set +a
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build --output-on-failure -L unit    # no GPU needed
ctest --test-dir build --output-on-failure -L gpu     # needs the GPU
ctest --test-dir build --output-on-failure -L data    # needs the bundles and their reference files
```

The build gives the library `radar_detector` and the five programs listed in section 3.1. The
tests are the program `build/tests/cpp_tests`, which `ctest` runs. They come in three groups:

| Group | Needs | What it checks |
|---|---|---|
| `unit` | nothing beyond the build | The bundle reader, the window logic, the post-processing on invented cases, the tools' file formats and command lines. Four further cases check the build itself: two that the configure step names a missing or wrong TensorRT folder; one, "outside project builds", that installs the library into a scratch folder and builds and runs `tests/outside_project/` against it; and one, "including project builds", that configures `tests/including_project/`, which includes the library with `add_subdirectory`, checks that it keeps its own build type, and builds and runs its program. |
| `gpu` | the GPU | Engine building and caching, and the detector on a small test model. The small models are read from `tests/data/models/` in a release and from `../python/tests/data` in the repository. |
| `data` | the bundles under `MODEL_ROOTDIR` and the reference files beside them | The post-processing on real network outputs, against values the Python library computed. The reference files are written by `uv run python -m tools.cpp.reference <bundle>` in `../python`. |

Whether the whole library returns what the Python library returns, on all test frames and on the
GPU, is checked by `tools.cpp.compare` (section 5.5).

### 6.1 After a change

This section lists what to do after something changed, so that the changed library is tested,
measured and released again in the same way every time. It has eight steps, from running the tests
to trying a release. Which of them apply depends on what changed:

| What changed | Steps | Version number and earlier release |
|---|---|---|
| The source of the C++ library (`deployment/cpp`), this README included | all eight; steps 3, 4 and 5 only when their condition holds | Steps 2 and 7 decide. |
| What the library runs on, with the source untouched: a new driver branch, another TensorRT 11 or CUDA runtime, another PC | 1, 4, 5, 7, 8 | The number stays and the earlier release is kept, because the source is the same. The notes of the new release list how its speeds differ from those of the earlier one. |
| A bundle, with the source untouched: its model files or `bundle.json` | 1, 4, 5, 7, 8, for that bundle only | As in the row above. |

When more than one row applies, take the steps of all of them.

The steps do not apply to a change of anything else:

- **The Python library.** It has its own release description in section 6.7 of the
  [Python README](../python/README.md).
- **The Python tools only** (`tools.benchmark`, `tools.release`, `tools.compare_reports` and so
  on). They are not packed into a C++ release, so the C++ releases stay valid; the Python test
  suite is the check.
- **The rest of the repository**, such as the app or the training code.

A changed bundle is made with the tools of the Python library first (section 6 of the
[Python README](../python/README.md)). Before step 1, write the reference files of the `data`
tests again, with `uv run python -m tools.cpp.reference <bundle>` in `../python`: they hold what
the Python library computes on the bundle's model files. The engine files in
`<bundle>/engine_cache` need no step of their own. They are not part of a release and a report
does not name them: an engine that no longer fits its model file is built again when the setting
is next loaded (section 5.1).

1. **Run the tests** (above), all three groups.
2. **Decide on the version number.** A change in what the library does gets a new number. So does
   any change of the source, even of this README, once a release with the current number was
   delivered: the release tool refuses two releases of one version with different source. If no
   release with the current number was ever delivered, the number may stay; step 7 then deletes
   the releases that carry it.
3. **If step 2 gave a new number, write it in all its places:** `project(... VERSION ...)` in
   `CMakeLists.txt`, `include/radar_detector/version.hpp`, the test "the version is the version of
   the project" in `tests/test_errors.cpp`, and sections 1 and 8 of this README. When the middle
   number changes, the lines `find_package(radar_detector 0.1 REQUIRED)` change too: in section
   3.2, in `tests/outside_project/CMakeLists.txt` and in `tools/release_trial/run_trial.sh`.
4. **Benchmark each bundle, when one of these holds:**

   - the version number is new: the release tool accepts only a report that was measured with
     the version it releases;
   - code that runs when a detector is created or for each frame changed;
   - what the library runs on changed;
   - the bundle changed: the release tool accepts only a report that was measured on the model
     files it releases.

   When none holds, as after a change of only the documentation or the tests with the number
   kept, the last report stays valid and steps 4 and 5 are left out. Otherwise, with nothing else
   using the GPU (section 5.5):

   ```bash
   # from ../python
   uv run python -m tools.benchmark <bundle> --backends tensorrt --cpp-build ../cpp/build
   ```
5. **If step 4 was run, compare the new report with the previous one** of the same bundle, and
   decide whether to release with these numbers:

   ```bash
   # from ../python; a report folder is <bundle>_evaluation/benchmark/<date>
   uv run python -m tools.compare_reports <earlier report folder> <new report folder>
   ```

   The tool prints what differs in the environment, and the accuracy and the speed of every
   setting in the earlier and the new run, for both libraries. It does not judge them:

   - The accuracy should be unchanged, unless the change was meant to alter it.
   - Two runs on the same PC differ a little in speed by themselves. Before concluding from an
     unexpected difference, run the benchmark again.
   - When the two runs measured different model files, the tool names them. The differences then
     include the effect of the other model, in accuracy and in speed.
   - The rows of the Python library help to tell causes apart. A change of the C++ source does
     not touch the Python library, so a shift that shows in its rows too comes from what both
     run on.
   - After a change of the library's code, `tools.cpp.compare` (section 5.5) checks in addition
     that every detection still equals the Python library's.

   If the result is not acceptable, correct the code and start again at step 1. A new version
   number stays the same through this, as long as nothing was delivered with it.
6. **Commit.** A release packs only the files that git tracks, and records the commit.
7. **Make the release** of each bundle (section 6.7 of the [Python README](../python/README.md)).
   What happens to the earlier releases depends on the number and the source:

   | Version number | Source | Earlier C++ releases |
   |---|---|---|
   | new | changed | Kept. The new release stands beside them. |
   | the same | unchanged | Kept. The new release stands beside them, and its notes list how its speeds differ. |
   | the same | changed | Delete those with this number first; the release tool refuses otherwise. Allowed only while none of them was delivered. |

   When nothing changed since the previous release of a bundle (the same version, source, bundle
   and report), there is nothing to release, and the release tool refuses.
8. **Try one release** (section 7); in the container when the build files, the tests or the list of
   what is needed (section 2) changed.

## 7. Try a release as a receiver would

This section is for someone who has made a release and wants to try it before it is delivered, and
for a receiver who wants to try a delivery on their own PC. It works on a release folder, not on
the repository; the script is part of every release, in `library/cpp/tools/release_trial/`: `run_trial.sh` takes a release folder and does by itself what a receiver does
with it:

1. copies the source and the bundle out of the release;
2. builds the source (section 3.1), as a shared library;
3. runs the `unit` and `gpu` tests (section 6);
4. installs the library (section 3.1);
5. builds `example.cpp` as a project of its own against the installed library (section 3.2);
6. builds one engine with `cpp_build_engine` (section 5.5);
7. runs that example on the bundle (section 4.1): the one step in which the installed library
   runs;
8. plays 100 frames with `cpp_benchmark` (section 5.5) and writes all results to files, which the
   comparison with the Python library below reads.

The release folder is only read; everything is written to an output folder. The script adds no
other way of using the library: a pass shows that section 3 and the release folder are complete.

The script builds the library shared (`-DBUILD_SHARED_LIBS=ON`), where section 3.1 builds it
static. Of the four ways of using the library, the trial and the tests try three:

| | static, the default | shared |
|---|---|---|
| **installed, found with `find_package`** (section 3.2) | the `unit` test "outside project builds", when the tests run in a default build (section 6) | the trial: steps 4, 5 and 7 |
| **included with `add_subdirectory`** (section 3.2, "Without installing") | the `unit` test "including project builds", in a default build and in step 3 of the trial | not tried |

So a trial alone does not try the installed static library, the main way of section 3. That one is
covered when the tests are run in a default build, as section 6.1 asks for after every change.

The script can be run in two ways, with the same steps:

- **Directly**, on a PC that has the compiler, CMake, Ninja and the SDK. `FRAME_LIST` is a frame
  list as `cpp_benchmark` takes it, and `OUT` a new folder:

  ```bash
  bash tools/release_trial/run_trial.sh "$RELEASE" "$FRAME_LIST" "$OUT"
  ```

- **In a container** made from `tools/release_trial/Dockerfile`, which holds only g++, CMake and
  Ninja. The container sees the GPU, the release folder, the SDK folder and the frames, and nothing
  else of the PC, so a pass shows that section 2 lists everything that is needed. The two commands,
  `docker build` and `docker run`, are at the top of `run_trial.sh`. This way needs Docker with the
  NVIDIA Container Toolkit.

The engine precision (default fp16) and the number of frames played (default 100) are set with the
environment variables `PRECISION` and `LIMIT`.

A test that lacks what it needs passes without running and says "skipped:". The script lists those
lines, and stops if a GPU test did not run. Where the German locale is not installed, as in
the container's image, the two tests of the German number format appear in that list.

**Comparing the trial's results with the Python library** is a separate step, outside the
container. The Python library must run the engine the trial built, so it is pointed at the trial's
copy of the bundle. That copy needs the bundle's evaluation folder beside it, under the name
`bundle_evaluation`:

```bash
# from ../python
ln -s <the bundle's folder>_evaluation "$OUT/bundle_evaluation"
uv run python -m tools.cpp.compare "$OUT/bundle" --existing-cpp-results "$OUT/run" --precision fp16 --limit 100
```

`--existing-cpp-results` makes the tool read the results the trial wrote, where `--cpp-build` would
run the C++ library itself. `--precision` and `--limit` must be those of the trial.

## 8. Differences from the Python library

Both libraries read the same bundles, share the engine cache and return the same detections. They
differ in this:

| | Python library | C++ library |
|---|---|---|
| Backends | ONNX Runtime and TensorRT | TensorRT only |
| T-FFTRadNet bundles | with preprocessing inside or outside the network graph | only with preprocessing inside the graph (the `_in_graph` bundles) |
| Window settings | all | `combine` `nms` and `fill` `repeat_first` are refused with a `BundleError` |
| Where a window model keeps its frames | in host or GPU memory (`window_store`) | in host memory |
| A frame | a NumPy array; shape and data type are checked | bytes; the size is checked |
| A detection | a dictionary | a struct |
| Making and scoring bundles | export, precision models, benchmark with scoring, release | none; `cpp_benchmark` writes files that the Python benchmark scores |
| Replay without a frame rate in the bundle | plays at 5 frames per second | asks for `--fps` or `--max-speed` |
| Version | 0.2.2 | 0.1.0, counted separately |

**Speed.** Measured on 2026-12-21 on the RTX 3090, both libraries in the same session on TensorRT:
the time of one `detect()` call in which the network runs, in milliseconds, as median / 99th
percentile.

| Bundle | Precision | Python | C++ |
|---|---|---|---|
| T-FFTRadNet | fp32 | 13.7 / 14.1 | 13.3 / 13.8 |
| T-FFTRadNet | fp16 | 7.7 / 8.1 | 7.2 / 7.5 |
| T-FFTRadNet | int8 | 6.7 / 7.3 | 6.2 / 6.5 |
| T-RODNet `_eval` | fp32 | 33.2 / 34.2 | 30.6 / 31.0 |
| T-RODNet `_eval` | fp16 | 22.2 / 23.3 | 19.5 / 19.8 |
| T-RODNet `_eval` | int8 | 21.4 / 22.3 | 18.5 / 18.7 |
| T-RODNet `_stream` | fp32 | 31.5 / 32.0 | 31.0 / 31.4 |
| T-RODNet `_stream` | fp16 | 19.7 / 20.0 | 19.1 / 19.3 |
| T-RODNet `_stream` | int8 | 19.2 / 19.5 | 18.5 / 18.8 |

Most of each call is the network on the GPU, which takes the same time in both. The C++ library
gains in the steps around it, most for the `_eval` bundle, whose post-processing takes 0.5 ms
instead of 3.0 ms. Creating a detector takes about 1 second in both. Accuracy is the same in both,
since the detections are the same; the Python README lists it per bundle and precision.
