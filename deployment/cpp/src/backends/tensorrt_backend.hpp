#pragma once

// TensorRT on the GPU, at FP32, FP16 or INT8.
//
// TensorRT 11 networks are strongly typed: each layer runs at the precision
// its ONNX file gives it, so the precision comes from the bundle's model file
// for that precision, not from builder flags. TF32 is off, so "fp32" means
// FP32.
// Building takes from seconds to minutes; the engine is kept in the cache
// folder and reused while its record matches (see engine_cache.hpp).

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include "backends/backend.hpp"

namespace nvinfer1 {
class IBuilderConfig;
}

namespace radar_detector::detail {

struct BackendOptions {
    int device_id = 0;
    bool tf32 = false;
    std::string engine;                   // "cached" or "built"
    std::optional<double> build_seconds;  // set when the engine was built
};

class TensorRTBackend final : public Backend {
public:
    // `source_sha256` is the checksum of `onnx` as bundle.json lists it. With
    // `build_engine` false a missing or unusable cached engine is an
    // EngineError; otherwise the engine is built and stored. Throws
    // BackendError for an unknown precision or a network this library cannot
    // feed, EngineError for anything TensorRT or CUDA refuses.
    TensorRTBackend(const std::filesystem::path& onnx, std::string source_sha256,
                    const std::filesystem::path& cache_dir, std::string precision,
                    int device_id = 0, bool build_engine = true);
    ~TensorRTBackend() override;

    TensorRTBackend(const TensorRTBackend&) = delete;
    TensorRTBackend& operator=(const TensorRTBackend&) = delete;

    std::span<std::byte> input_memory() override;
    std::vector<std::size_t> input_shape() const override;
    const Outputs& run() override;

    const BackendOptions& options() const;

    // Whether a backend with build_engine = false would find its engine. Only
    // looks: an engine that cannot be loaded is left in place.
    static bool engine_is_usable(const std::string& source_sha256,
                                 const std::filesystem::path& cache_dir,
                                 const std::string& precision, int device_id = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The builder settings every engine of this library is built with.
void apply_build_settings(nvinfer1::IBuilderConfig& config);

}  // namespace radar_detector::detail
