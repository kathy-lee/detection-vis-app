#pragma once

// TensorRT engines kept on disk, one per precision: <precision>.engine and its
// record <precision>.engine.json. The Python library reads and writes the same
// files.
//
// An engine is tied to the model it was built from, the GPU model and the
// TensorRT and CUDA versions; the record holds those, and an engine is used
// only when all of them equal the current ones. The record is written last,
// so that a crash in the middle leaves an engine without a record, which
// counts as missing.

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace radar_detector::detail::engine_cache {

struct Environment {
    std::string gpu;
    std::string compute_capability;  // "major.minor"
    std::string tensorrt;            // "major.minor.patch.build"
    std::string cuda_runtime;        // "major.minor"
};

// Keeps the order of its keys, so that the file reads the same whichever
// library wrote it.
using Record = nlohmann::ordered_json;

// The GPU and the libraries of this process. Throws EngineError if the GPU
// cannot be read.
Environment current_environment(int device_id);

Record expected_record(std::string_view precision, std::string_view source_sha256,
                       const Environment& environment);

// The cached engine, or nothing when it is missing, unreadable, damaged or
// made for something else; nothing means build it again.
std::optional<std::vector<char>> load_valid(const std::filesystem::path& cache_dir,
                                            std::string_view precision, const Record& expected);

// `record` is the expected record plus "build_date" and "build_seconds", which
// are kept for people reading the file and are not compared.
void store(const std::filesystem::path& cache_dir, std::string_view precision,
           std::string_view engine, Record record);

void discard(const std::filesystem::path& cache_dir, std::string_view precision);

}  // namespace radar_detector::detail::engine_cache
