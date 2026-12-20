#pragma once

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>
#include <picosha2.h>

#include <radar_detector/errors.hpp>

namespace rd_test {

using json = nlohmann::json;

// A folder that exists as long as the object does.
class TempDir {
public:
    TempDir() {
        static int counter = 0;
        path_ = std::filesystem::temp_directory_path() /
                ("rd_test_" + std::to_string(::getpid()) + "_" + std::to_string(counter++));
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

inline void write_bytes(const std::filesystem::path& path, std::string_view bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

inline void append_bytes(const std::filesystem::path& path, std::string_view bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::app);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

inline std::string sha256_hex(std::string_view bytes) {
    return picosha2::hash256_hex_string(bytes.begin(), bytes.end());
}

inline bool contains(std::string_view text, std::string_view part) {
    return text.find(part) != std::string_view::npos;
}

inline json minimal_bundle_json(const std::string& onnx_sha) {
    return json::parse(R"({
        "bundle_format_version": 1,
        "network": "T_FFTRadNet",
        "dataset": "RADIal",
        "provenance": {
            "training_run": "run",
            "checkpoint": {"file": "c.pth", "epoch": 1,
                           "sha256": "0000000000000000000000000000000000000000000000000000000000000000"},
            "code": {"git_commit": "abc1234", "uncommitted_changes": false},
            "export": {"date": "2026-11-30T10:00:00", "tools": {"torch": "2.1.2"}},
            "reference_accuracy": {"split": "test", "frames": 1, "backend": "torch_eager",
                                   "precision": "fp32", "metrics": {"AP": 90.0}}
        },
        "files": {"model.onnx": {"sha256": ")" + onnx_sha + R"("}},
        "input": {"shape": [512, 256, 16], "dtype": "complex64", "layout": "range,doppler,receiver"},
        "preprocessing": {"in_graph": []},
        "postprocessing": {},
        "precision": {"artifacts": {}},
        "outputs": {"classes": ["vehicle"], "detection_fields": ["score", "class_id"], "maps": {}}
    })");
}

inline void write_bundle_json(const std::filesystem::path& folder, const json& data) {
    write_bytes(folder / "bundle.json", data.dump());
}

// Writes a small valid bundle into `folder`. Each key of `overrides` replaces
// the top-level entry of that name; a null value removes the entry.
inline std::filesystem::path make_bundle(const std::filesystem::path& folder,
                                         const json& overrides = json::object()) {
    const std::string onnx_bytes = "not really onnx";
    write_bytes(folder / "model.onnx", onnx_bytes);
    json data = minimal_bundle_json(sha256_hex(onnx_bytes));
    for (const auto& [key, value] : overrides.items()) {
        if (value.is_null()) {
            data.erase(key);
        } else {
            data[key] = value;
        }
    }
    write_bundle_json(folder, data);
    return folder;
}

// Writes into `folder` a bundle around the two-convolution test model
// `model` (input and output float32 (1, 16, 8, 8)), for network "Tiny" on
// dataset "Test", which only a test's own module can process.
inline std::filesystem::path tiny_bundle(const std::filesystem::path& folder,
                                         const std::filesystem::path& model) {
    std::ifstream in(model, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    write_bytes(folder / "model.onnx", bytes);
    json data = minimal_bundle_json(sha256_hex(bytes));
    data["network"] = "Tiny";
    data["dataset"] = "Test";
    data["input"] = {{"shape", {16, 8, 8}}, {"dtype", "float32"}, {"layout", "channel,y,x"}};
    write_bundle_json(folder, data);
    return folder;
}

inline json precision_record(const std::string& file, const std::string& source_sha256) {
    return json{{"file", file},
                {"source_sha256", source_sha256},
                {"tool", "modelopt.autocast"},
                {"tool_version", "0.48.0"},
                {"settings", {{"data_max", 512}}},
                {"fp32_nodes", json::array()},
                {"measured", json::object()},
                {"calibration_frames", 256},
                {"date", "2026-12-03T10:00:00"}};
}

// A bundle listing model_fp16.onnx, with a precision record made from
// model.onnx unless `record_source_sha` says otherwise. Returns bundle.json's
// content, so that a test can change it and write it again.
inline json bundle_with_fp16(const std::filesystem::path& folder,
                             const std::optional<std::string>& record_source_sha = std::nullopt) {
    make_bundle(folder);
    std::ifstream in(folder / "bundle.json");
    json data = json::parse(in);
    const std::string fp16_bytes = "not really fp16";
    write_bytes(folder / "model_fp16.onnx", fp16_bytes);
    data["files"]["model_fp16.onnx"] = {{"sha256", sha256_hex(fp16_bytes)}};
    const std::string source =
        record_source_sha.value_or(data["files"]["model.onnx"]["sha256"].get<std::string>());
    data["precision"] = {{"artifacts", {{"fp16", precision_record("model_fp16.onnx", source)}}}};
    write_bundle_json(folder, data);
    return data;
}

// The message of the error of type E that `action` throws; empty if it throws
// nothing or something else.
template <typename E, typename Action>
std::string message_of(Action&& action) {
    try {
        action();
    } catch (const E& error) {
        return error.what();
    } catch (...) {
        return {};
    }
    return {};
}

}  // namespace rd_test
