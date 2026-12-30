#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <radar_detector/bundle.hpp>

namespace radar_detector::detail {

struct BundleData {
    std::filesystem::path folder;
    std::string network;
    std::string dataset;
    std::vector<std::string> class_names;
    TemporalContract temporal;
    std::vector<std::int64_t> input_shape;
    std::string input_dtype;
    std::string input_layout;
    nlohmann::json raw;  // the whole of bundle.json
};

// The text of bundle_schema.json, embedded when the library is built.
extern const char* const bundle_schema_text;

}  // namespace radar_detector::detail
