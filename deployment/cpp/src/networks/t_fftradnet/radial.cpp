#include "networks/t_fftradnet/radial.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include <radar_detector/errors.hpp>

#include "bundle_data.hpp"
#include "networks/t_fftradnet/common.hpp"

namespace radar_detector::detail::t_fftradnet {

namespace {

using json = nlohmann::json;

// The stored frame: complex64 (512 range, 256 Doppler, 16 receivers). The
// network takes it as float32 (real, imaginary) pairs.
const std::vector<std::size_t> frame_shape = {512, 256, 16};
const std::vector<std::size_t> input_shape = {1, 512, 256, 16, 2};
constexpr std::size_t frame_values = std::size_t{512} * 256 * 16 * 2;
constexpr std::string_view frame_dtype = "complex64";

constexpr std::array<std::string_view, 5> postprocessing_keys = {
    "candidate_threshold", "score_threshold", "nms_iou", "freespace_threshold", "grid"};
constexpr std::array<std::string_view, 5> grid_keys = {
    "range_resolution_m", "azimuth_resolution_deg", "stride", "reg_mean", "reg_std"};

bool lists(const json& array, std::string_view item) {
    return std::find(array.begin(), array.end(), json(item)) != array.end();
}

std::array<double, 2> pair_of(const json& grid, const char* key) {
    const json& values = grid.at(key);
    if (!values.is_array() || values.size() != 2 || !values[0].is_number() || !values[1].is_number()) {
        throw BundleError(std::string("postprocessing grid.") + key +
                          " must list 2 numbers, for range and azimuth");
    }
    return {values[0].get<double>(), values[1].get<double>()};
}

double number_of(const json& object, const char* key, const char* where) {
    const json& value = object.at(key);
    if (!value.is_number()) {
        throw BundleError(std::string(where) + key + " must be a number");
    }
    return value.get<double>();
}

// The output `name` with `dims` dimensions. Throws BackendError.
const OutputView& output(const FrameOutputs& outputs, std::string_view name, std::size_t dims) {
    const auto found = outputs.find(name);
    if (found == outputs.end()) {
        throw BackendError("the network returned no output '" + std::string(name) + "'");
    }
    const OutputView& view = found->second;
    std::size_t count = 1;
    for (const std::size_t d : view.shape) {
        count *= d;
    }
    if (view.shape.size() != dims || count != view.values.size()) {
        throw BackendError("the network's output '" + std::string(name) + "' has " +
                           std::to_string(view.shape.size()) + " dimensions and " +
                           std::to_string(view.values.size()) + " values, which is not the " +
                           std::to_string(dims) + "-dimensional map expected");
    }
    return view;
}

class RadialModule final : public NetworkModule {
public:
    explicit RadialModule(const Bundle& bundle) {
        const json& raw = bundle.data().raw;
        check_input(raw.at("input"));
        check_preprocessing(raw.at("preprocessing"));
        read_postprocessing(raw.at("postprocessing"));
    }

    std::vector<std::size_t> network_input_shape() const override { return input_shape; }

    std::size_t frame_bytes() const override { return frame_values * sizeof(float); }

    void preprocess(std::span<const std::byte> frame, std::span<float> slot) const override {
        std::memcpy(slot.data(), frame.data(), std::min(frame.size(), slot.size_bytes()));
    }

    bool frame_is_network_input() const override { return true; }

    // A single-frame model: the outputs belong to the one frame.
    FrameOutputs frame_outputs(const Outputs& outputs, int) const override { return outputs; }

    Processed postprocess(const FrameOutputs& outputs, bool keep_candidates) const override {
        // "detection" (1, 3, range cells, azimuth cells): score and the two regressions
        const OutputView& detection = output(outputs, "detection", 4);
        if (detection.shape[0] != 1 || detection.shape[1] != 3) {
            throw BackendError("the network's output 'detection' does not hold 3 channels for one frame");
        }
        // "segmentation" (1, 1, range cells, azimuth cells): freespace logits
        const OutputView& segmentation = output(outputs, "segmentation", 4);
        if (segmentation.shape[0] != 1 || segmentation.shape[1] != 1) {
            throw BackendError("the network's output 'segmentation' does not hold 1 channel for one frame");
        }

        Processed result;
        std::vector<double> candidates = decode(detection.values, detection.shape[2],
                                                detection.shape[3], candidate_threshold_, grid_);
        const std::vector<double> kept = box_nms(candidates, score_threshold_, nms_iou_);
        result.detections.reserve(kept.size() / point_columns);
        for (std::size_t k = 0; k < kept.size(); k += point_columns) {
            const double range_m = kept[k];
            const double azimuth_deg = kept[k + 1];
            const double rad = azimuth_deg * (std::numbers::pi / 180.0);
            result.detections.push_back(Detection{.score = kept[k + 2],
                                                  .class_id = 0,
                                                  .range_m = range_m,
                                                  .azimuth_deg = azimuth_deg,
                                                  .x_m = range_m * std::sin(rad),
                                                  .y_m = range_m * std::cos(rad)});
        }
        if (keep_candidates) {
            result.candidates = Candidates{point_columns, std::move(candidates)};
        }

        Map freespace;
        freespace.shape = {segmentation.shape[2], segmentation.shape[3]};
        freespace.type = Map::Type::boolean;
        freespace.data.resize(segmentation.values.size());
        const float limit = freespace_logit_;
        const float* logits = segmentation.values.data();
        for (std::size_t i = 0; i < freespace.data.size(); ++i) {
            freespace.data[i] = logits[i] >= limit ? 1 : 0;
        }
        result.maps.emplace("freespace", std::move(freespace));
        return result;
    }

    OutputKind output_kind() const override { return OutputKind::detections; }

    std::optional<int> window_axis() const override { return std::nullopt; }

private:
    static void check_input(const json& input) {
        if (input.at("shape") != json(frame_shape)) {
            throw BundleError("input shape " + input.at("shape").dump() +
                              " is not RADIal's stored range-Doppler shape " + json(frame_shape).dump());
        }
        if (input.at("dtype") != json(frame_dtype)) {
            throw BundleError("input dtype " + input.at("dtype").dump() + " is not " +
                              std::string(frame_dtype));
        }
    }

    static void check_preprocessing(const json& pre) {
        const json& in_graph = pre.at("in_graph");
        if (!lists(in_graph, "layout") || !lists(in_graph, "normalize")) {
            throw BundleError(
                "T-FFTRadNet is supported by the C++ library only with layout and normalize in "
                "preprocessing in_graph (found " + in_graph.dump() + "); export the bundle with the "
                "preprocessing in the model");
        }
        for (const char* key : {"input_mean", "input_std"}) {
            if (pre.contains(key)) {
                throw BundleError(std::string("preprocessing lists ") + key +
                                  " although normalize is in the graph; the constants would be "
                                  "applied twice");
            }
        }
    }

    void read_postprocessing(const json& post) {
        std::string missing;
        const auto add = [&](const std::string& name) {
            missing += (missing.empty() ? "" : ", ") + name;
        };
        for (const std::string_view key : postprocessing_keys) {
            if (!post.contains(key)) {
                add(std::string(key));
            }
        }
        if (post.contains("grid") && post["grid"].is_object()) {
            for (const std::string_view key : grid_keys) {
                if (!post["grid"].contains(key)) {
                    add("grid." + std::string(key));
                }
            }
        }
        if (!missing.empty()) {
            throw BundleError("postprocessing lacks " + missing);
        }
        if (!post["grid"].is_object()) {
            throw BundleError("postprocessing grid must be an object");
        }

        candidate_threshold_ = number_of(post, "candidate_threshold", "postprocessing ");
        score_threshold_ = number_of(post, "score_threshold", "postprocessing ");
        nms_iou_ = number_of(post, "nms_iou", "postprocessing ");
        const double t = number_of(post, "freespace_threshold", "postprocessing ");
        if (!(t > 0 && t < 1)) {
            throw BundleError("postprocessing freespace_threshold must lie strictly between 0 and 1");
        }
        // sigmoid(logit) >= t  <=>  logit >= log(t / (1 - t)); the logits are
        // single precision and so is the comparison
        freespace_logit_ = static_cast<float>(std::log(t / (1 - t)));

        const json& grid = post["grid"];
        grid_.range_resolution_m = number_of(grid, "range_resolution_m", "postprocessing grid.");
        grid_.azimuth_resolution_deg = number_of(grid, "azimuth_resolution_deg", "postprocessing grid.");
        grid_.stride = number_of(grid, "stride", "postprocessing grid.");
        grid_.reg_mean = pair_of(grid, "reg_mean");
        grid_.reg_std = pair_of(grid, "reg_std");
    }

    double candidate_threshold_ = 0.0;
    double score_threshold_ = 0.0;
    double nms_iou_ = 0.0;
    float freespace_logit_ = 0.0F;
    Grid grid_;
};

}  // namespace

std::unique_ptr<NetworkModule> make_radial_module(const Bundle& bundle) {
    return std::make_unique<RadialModule>(bundle);
}

}  // namespace radar_detector::detail::t_fftradnet
