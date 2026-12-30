#include "backends/engine_cache.hpp"

#include <unistd.h>

#include <array>
#include <cstring>
#include <fstream>
#include <iterator>
#include <system_error>

#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <radar_detector/errors.hpp>

#include "sha256.hpp"

namespace radar_detector::detail::engine_cache {

namespace {

constexpr std::array<std::string_view, 3> not_compared = {"build_date", "build_seconds",
                                                          "engine_sha256"};

struct Paths {
    std::filesystem::path engine;
    std::filesystem::path record;
};

Paths paths(const std::filesystem::path& cache_dir, std::string_view precision) {
    const std::string name = std::string(precision) + ".engine";
    return {cache_dir / name, cache_dir / (name + ".json")};
}

std::optional<std::vector<char>> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (in.bad()) {
        return std::nullopt;
    }
    return bytes;
}

void remove_quietly(const std::filesystem::path& path) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

// Writes beside the target and renames, so that a reader never sees half a
// file.
void write_atomic(const std::filesystem::path& path, std::string_view data) {
    std::filesystem::path temporary = path;
    temporary += ".tmp-" + std::to_string(::getpid());
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        out.flush();
        if (!out) {
            remove_quietly(temporary);
            throw EngineError("cannot write " + path.string());
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
        remove_quietly(temporary);
        throw EngineError("cannot write " + path.string() + ": " + error.message());
    }
}

}  // namespace

Environment current_environment(int device_id) {
    cudaDeviceProp properties;
    const cudaError_t error = cudaGetDeviceProperties(&properties, device_id);
    if (error != cudaSuccess) {
        throw EngineError("cannot read the properties of GPU " + std::to_string(device_id) + ": " +
                          cudaGetErrorString(error));
    }
    int version = 0;
    cudaRuntimeGetVersion(&version);

    Environment environment;
    environment.gpu.assign(properties.name, ::strnlen(properties.name, sizeof(properties.name)));
    environment.compute_capability =
        std::to_string(properties.major) + "." + std::to_string(properties.minor);
    environment.tensorrt = std::to_string(getInferLibMajorVersion()) + "." +
                           std::to_string(getInferLibMinorVersion()) + "." +
                           std::to_string(getInferLibPatchVersion()) + "." +
                           std::to_string(getInferLibBuildVersion());
    environment.cuda_runtime =
        std::to_string(version / 1000) + "." + std::to_string(version % 1000 / 10);
    return environment;
}

Record expected_record(std::string_view precision, std::string_view source_sha256,
                       const Environment& environment) {
    Record record;
    record["precision"] = precision;
    record["source_sha256"] = source_sha256;
    record["gpu"] = environment.gpu;
    record["compute_capability"] = environment.compute_capability;
    record["tensorrt"] = environment.tensorrt;
    record["cuda_runtime"] = environment.cuda_runtime;
    return record;
}

std::optional<std::vector<char>> load_valid(const std::filesystem::path& cache_dir,
                                            std::string_view precision, const Record& expected) {
    const Paths files = paths(cache_dir, precision);
    const auto record_bytes = read_bytes(files.record);
    if (!record_bytes) {
        return std::nullopt;
    }
    // Compared without regard to the order of the keys.
    nlohmann::json stored =
        nlohmann::json::parse(record_bytes->begin(), record_bytes->end(), nullptr, false);
    if (!stored.is_object()) {
        return std::nullopt;
    }
    auto engine = read_bytes(files.engine);
    if (!engine) {
        return std::nullopt;
    }
    // The engine's own checksum: a damaged or swapped engine file is not taken
    // for this one.
    const auto checksum = stored.find("engine_sha256");
    if (checksum == stored.end() || !checksum->is_string() ||
        checksum->get<std::string>() != sha256_of_bytes({engine->data(), engine->size()})) {
        return std::nullopt;
    }
    for (std::string_view key : not_compared) {
        stored.erase(std::string(key));
    }
    if (stored != nlohmann::json(expected)) {
        return std::nullopt;
    }
    return engine;
}

void store(const std::filesystem::path& cache_dir, std::string_view precision,
           std::string_view engine, Record record) {
    std::error_code error;
    std::filesystem::create_directories(cache_dir, error);
    if (error) {
        throw EngineError("cannot create " + cache_dir.string() + ": " + error.message());
    }
    const Paths files = paths(cache_dir, precision);
    remove_quietly(files.record);
    write_atomic(files.engine, engine);
    record["engine_sha256"] = sha256_of_bytes(engine);
    // Two spaces and escaped non-ASCII characters, as Python's json module writes it.
    write_atomic(files.record, record.dump(2, ' ', true));
}

void discard(const std::filesystem::path& cache_dir, std::string_view precision) {
    const Paths files = paths(cache_dir, precision);
    remove_quietly(files.engine);
    remove_quietly(files.record);
}

}  // namespace radar_detector::detail::engine_cache
