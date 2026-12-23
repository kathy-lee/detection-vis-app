#!/usr/bin/env bash
# Tries a release of the C++ library as a receiver would: builds the packed
# source as a shared library, runs its tests, installs it, builds the example
# against the installed library, builds an engine and runs the bundle. The
# release folder is only read.
#
#   run_trial.sh [release folder] [frames.json] [output folder]
#
# Directly on a PC that has a C++20 compiler, CMake, Ninja and the GPU, with
# DETECTION_SDK_ROOTDIR set; the output folder must be new or empty:
#
#   bash run_trial.sh "$RELEASE" "$FRAME_LIST" "$OUT"
#
# Or in a container that has only the compiler, CMake and Ninja, to show that
# nothing else of the PC is needed. Build the image once, from this folder:
#
#   docker build -t radar_detector_clean_machine .
#
# Then start a container that sees the GPU and these folders, and nothing else.
# The arguments default to the places they are mounted at. The frames folder
# is mounted at the path the frame list names its files with.
#
#   docker run --rm --gpus all --user "$(id -u):$(id -g)" \
#     --mount "type=bind,source=$RELEASE,target=/release,readonly" \
#     --mount "type=bind,source=$DETECTION_SDK_ROOTDIR,target=/sdk,readonly" \
#     --mount "type=bind,source=$FRAMES_DIR,target=$FRAMES_DIR,readonly" \
#     --mount "type=bind,source=$FRAME_LIST,target=/frames.json,readonly" \
#     --mount "type=bind,source=$PWD/run_trial.sh,target=/run_trial.sh,readonly" \
#     --mount "type=bind,source=$OUT,target=/out" \
#     radar_detector_clean_machine bash /run_trial.sh
#
# The output folder then holds the copied source and bundle, the build, the
# installed library, the engine, and the results in example.txt and run/.
# PRECISION (default fp16) and LIMIT (default 100 frames) are read from the
# environment.
set -euo pipefail

RELEASE=${1:-/release}
FRAME_LIST=${2:-/frames.json}
OUT=${3:-/out}
PRECISION=${PRECISION:-fp16}
LIMIT=${LIMIT:-100}
export DETECTION_SDK_ROOTDIR=${DETECTION_SDK_ROOTDIR:-/sdk}

for needed in "$RELEASE/library/cpp/CMakeLists.txt" "$RELEASE/bundle/bundle.json" "$FRAME_LIST" \
              "$DETECTION_SDK_ROOTDIR/tensorrt" "$DETECTION_SDK_ROOTDIR/cuda"; do
  [ -e "$needed" ] || { echo "run_trial.sh: $needed does not exist" >&2; exit 2; }
done
mkdir -p "$OUT"
[ -z "$(ls -A "$OUT")" ] || { echo "run_trial.sh: the output folder $OUT is not empty" >&2; exit 2; }
OUT=$(cd "$OUT" && pwd)
# A container started with --user has no home folder to write to.
[ -w "${HOME:-/nonexistent}" ] || export HOME=$OUT

step() { echo "== $*"; }

step "1. copy the source and the bundle out of the release"
cp -r "$RELEASE/library/cpp" "$OUT/source"
cp -r "$RELEASE/bundle" "$OUT/bundle"

step "2. build as a shared library"
cmake -S "$OUT/source" -B "$OUT/build" -G Ninja -DBUILD_SHARED_LIBS=ON > "$OUT/configure.log" 2>&1 \
  || { tail -n 30 "$OUT/configure.log"; exit 1; }
cmake --build "$OUT/build" > "$OUT/build.log" 2>&1 || { tail -n 30 "$OUT/build.log"; exit 1; }
echo "warnings in the build: $(grep -c 'warning:' "$OUT/build.log" || true)"

step "3. the tests that need no GPU, then those on the GPU"
# A test that lacks what it needs says "skipped:" and passes. Those lines are
# shown, so that "passed" is not read as "ran"; on the GPU none may skip,
# because the release brings the models those tests need.
for group in unit gpu; do
  ctest --test-dir "$OUT/build" -L "$group" -V > "$OUT/$group.log" 2>&1 \
    || { tail -n 30 "$OUT/$group.log"; exit 1; }
  grep "tests passed" "$OUT/$group.log" \
    || { echo "run_trial.sh: no result of the $group tests in $OUT/$group.log" >&2; exit 1; }
  SKIPPED=$(grep -o "skipped: .*" "$OUT/$group.log" | sort | uniq -c || true)
  if [ -n "$SKIPPED" ]; then
    echo "tests of the $group group that did not run:"
    echo "$SKIPPED"
    [ "$group" != gpu ] || { echo "run_trial.sh: a GPU test did not run" >&2; exit 1; }
  fi
done

step "4. install"
cmake --install "$OUT/build" --prefix "$OUT/prefix" > "$OUT/install.log" 2>&1 \
  || { tail -n 30 "$OUT/install.log"; exit 1; }
ls "$OUT/prefix/lib" "$OUT/prefix/include/radar_detector"

step "5. build the example as a project of its own against the installed library"
mkdir "$OUT/example"
cp "$OUT/source/tools/example.cpp" "$OUT/source/tools/npy.hpp" "$OUT/example/"
cat > "$OUT/example/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.24)
project(receiver_example LANGUAGES CXX)
find_package(radar_detector 0.1 REQUIRED)
add_executable(receiver_example example.cpp)
target_link_libraries(receiver_example PRIVATE radar_detector::radar_detector)
EOF
cmake -S "$OUT/example" -B "$OUT/example/build" -G Ninja "-DCMAKE_PREFIX_PATH=$OUT/prefix" \
  > "$OUT/example_configure.log" 2>&1 || { tail -n 30 "$OUT/example_configure.log"; exit 1; }
cmake --build "$OUT/example/build" > "$OUT/example_build.log" 2>&1 \
  || { tail -n 30 "$OUT/example_build.log"; exit 1; }
ldd "$OUT/example/build/receiver_example" | grep -E "radar_detector|nvinfer|cudart|not found"

step "6. build the $PRECISION engine; the release brings no engine cache"
[ ! -e "$OUT/bundle/engine_cache" ] || { echo "the release holds an engine cache" >&2; exit 1; }
"$OUT/build/tools/cpp_build_engine" "$OUT/bundle" --precisions "$PRECISION" > "$OUT/engine.log" 2>&1 \
  || { tail -n 30 "$OUT/engine.log"; exit 1; }
tail -n 1 "$OUT/engine.log"

step "7. run the example on the first 20 frames of the list"
mapfile -t FIRST < <(grep -o '"path": *"[^"]*"' "$FRAME_LIST" | head -n 20 | sed 's/^"path": *"//; s/"$//')
"$OUT/example/build/receiver_example" "$OUT/bundle" "${FIRST[@]}" > "$OUT/example.txt" 2>&1 \
  || { tail -n 30 "$OUT/example.txt"; exit 1; }
echo "lines printed: $(wc -l < "$OUT/example.txt")"

step "8. play the first $LIMIT frames and write the results"
"$OUT/build/tools/cpp_benchmark" "$OUT/bundle" --frames "$FRAME_LIST" --out "$OUT/run" \
  --precision "$PRECISION" --limit "$LIMIT" > "$OUT/benchmark.log" 2>&1 \
  || { tail -n 30 "$OUT/benchmark.log"; exit 1; }
ls "$OUT/run"

step "done: $OUT"
