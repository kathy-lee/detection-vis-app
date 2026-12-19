// Which of the bundle's model files runs at each precision. Every precision
// has its own file, made ahead of time, so that every library and backend
// runs the same graph at the same precision.
#include <array>
#include <string>
#include <utility>

#include <radar_detector/bundle.hpp>
#include <radar_detector/errors.hpp>

#include "bundle_data.hpp"

namespace radar_detector {

namespace {

constexpr std::array<std::pair<std::string_view, std::string_view>, 3> artifacts = {{
    {"fp32", "model.onnx"},
    {"fp16", "model_fp16.onnx"},
    {"int8", "model_int8.onnx"},
}};

}  // namespace

std::filesystem::path Bundle::artifact_for(std::string_view precision) const {
    for (const auto& [name, file] : artifacts) {
        if (name != precision) {
            continue;
        }
        if (!data_->raw.at("files").contains(std::string(file))) {
            throw BackendError("bundle has no " + std::string(file) + " for " + std::string(name) +
                               "; make it with: python -m tools.make_precision_models " +
                               data_->folder.string());
        }
        return path(file);
    }
    throw BackendError("precision '" + std::string(precision) +
                       "' is unknown (known: fp32, fp16, int8)");
}

}  // namespace radar_detector
