#pragma once

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <radar_detector/errors.hpp>
#include <radar_detector/types.hpp>

#include "networks/module.hpp"

namespace rd_test {

// How often a TinyModule was asked to work; shared with the test.
struct Calls {
    int preprocess = 0;
    int postprocess = 0;
};

// A single-frame module for the two-convolution test models and the fake
// backend: frames and network input are float32 (1, 16, 8, 8); the network
// output "output" becomes a float32 map of the same name, its first value the
// score of one detection, its first four values the candidates.
class TinyModule final : public radar_detector::detail::NetworkModule {
public:
    static constexpr std::size_t values = 1 * 16 * 8 * 8;

    explicit TinyModule(std::shared_ptr<Calls> calls, bool frame_is_network_input = false)
        : calls_(std::move(calls)), frame_is_network_input_(frame_is_network_input) {}

    std::vector<std::size_t> network_input_shape() const override { return {1, 16, 8, 8}; }
    std::size_t frame_bytes() const override { return values * sizeof(float); }

    void preprocess(std::span<const std::byte> frame, std::span<float> slot) const override {
        ++calls_->preprocess;
        std::memcpy(slot.data(), frame.data(), std::min(frame.size(), slot.size_bytes()));
    }

    bool frame_is_network_input() const override { return frame_is_network_input_; }

    radar_detector::detail::FrameOutputs frame_outputs(const radar_detector::detail::Outputs& outputs,
                                                       int) const override {
        return outputs;
    }

    radar_detector::detail::Processed postprocess(const radar_detector::detail::FrameOutputs& outputs,
                                                  bool keep_candidates) const override {
        ++calls_->postprocess;
        const auto found = outputs.find("output");
        if (found == outputs.end()) {
            throw radar_detector::BackendError("the network returned no output 'output'");
        }
        const std::span<const float> out = found->second.values;
        radar_detector::detail::Processed result;
        result.detections.push_back(radar_detector::Detection{.score = out[0]});
        radar_detector::Map map;
        map.shape = found->second.shape;
        map.type = radar_detector::Map::Type::float32;
        map.data.resize(out.size_bytes());
        std::memcpy(map.data.data(), out.data(), out.size_bytes());
        result.maps.emplace("output", std::move(map));
        if (keep_candidates) {
            result.candidates = radar_detector::Candidates{1, {out[0], out[1], out[2], out[3]}};
        }
        return result;
    }

    radar_detector::detail::OutputKind output_kind() const override {
        return radar_detector::detail::OutputKind::detections;
    }
    std::optional<int> window_axis() const override { return std::nullopt; }

private:
    std::shared_ptr<Calls> calls_;
    bool frame_is_network_input_;
};

// The float32 values of a map.
inline std::vector<float> floats_of(const radar_detector::Map& map) {
    std::vector<float> out(map.data.size() / sizeof(float));
    std::memcpy(out.data(), map.data.data(), out.size() * sizeof(float));
    return out;
}

}  // namespace rd_test
