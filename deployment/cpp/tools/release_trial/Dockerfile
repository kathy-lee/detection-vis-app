# A machine that has nothing but what the README lists under "What you need
# to build and run the library": a C++20 compiler, CMake and Ninja. TensorRT,
# the CUDA runtime, the release folder and the GPU are passed in when the
# container starts (run_trial.sh).
FROM ubuntu:24.04

RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ cmake ninja-build \
 && rm -rf /var/lib/apt/lists/*
