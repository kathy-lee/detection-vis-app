#pragma once

#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <radar_detector/errors.hpp>
#include <radar_detector/types.hpp>

#include "networks/module.hpp"

namespace rd_test {

// What a WindowModule was asked to do and how it should behave; shared with
// the test.
struct WindowCalls {
    int preprocess = 0;
    bool fail_preprocess = false;  // preprocess() throws something that is not a library error
};

// A window module for the fake backend, so that the temporal path is tested
// without a real network. Frames are float32 (2, 2); the network input is
// (1, 1, 4, 2, 2) with the window on axis 2. With a backend that returns its
// input, frame k filled with the value k gives back k at every position it
// occupies, so each result shows which frame it came from: the map "m".
class WindowModule final : public radar_detector::detail::NetworkModule {
public:
    static constexpr std::size_t frame_values = 4;

    struct Settings {
        radar_detector::detail::OutputKind kind = radar_detector::detail::OutputKind::maps;
        std::optional<int> window_axis = 2;
    };

    explicit WindowModule(std::shared_ptr<WindowCalls> calls) : calls_(std::move(calls)) {}
    WindowModule(std::shared_ptr<WindowCalls> calls, Settings settings)
        : calls_(std::move(calls)), settings_(settings) {}

    std::vector<std::size_t> network_input_shape() const override { return {1, 1, 4, 2, 2}; }
    std::size_t frame_bytes() const override { return frame_values * sizeof(float); }

    void preprocess(std::span<const std::byte> frame, std::span<float> slot) const override {
        ++calls_->preprocess;
        if (calls_->fail_preprocess) {
            throw std::runtime_error("the test's preprocessing failed");
        }
        std::memcpy(slot.data(), frame.data(), frame_values * sizeof(float));
    }

    bool frame_is_network_input() const override { return false; }

    radar_detector::detail::FrameOutputs frame_outputs(const radar_detector::detail::Outputs& outputs,
                                                       int position) const override {
        const auto found = outputs.find("output");
        if (found == outputs.end()) {
            throw radar_detector::BackendError("the network returned no output 'output'");
        }
        radar_detector::detail::FrameOutputs share;
        share["m"] = radar_detector::detail::OutputView{
            found->second.values.subspan(static_cast<std::size_t>(position) * frame_values, frame_values),
            {2, 2}};
        return share;
    }

    radar_detector::detail::Processed postprocess(const radar_detector::detail::FrameOutputs& outputs,
                                                  bool) const override {
        const radar_detector::detail::OutputView& m = outputs.at("m");
        radar_detector::detail::Processed result;
        radar_detector::Map map;
        map.shape = m.shape;
        map.type = radar_detector::Map::Type::float32;
        map.data.resize(m.values.size_bytes());
        std::memcpy(map.data.data(), m.values.data(), m.values.size_bytes());
        result.maps.emplace("m", std::move(map));
        return result;
    }

    radar_detector::detail::OutputKind output_kind() const override { return settings_.kind; }
    std::optional<int> window_axis() const override { return settings_.window_axis; }

private:
    std::shared_ptr<WindowCalls> calls_;
    Settings settings_;
};

}  // namespace rd_test
