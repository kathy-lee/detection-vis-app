#include "temporal/window_store.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace radar_detector::detail {

WindowStore::WindowStore(std::vector<std::size_t> input_shape, int window_axis) {
    if (window_axis < 0 || static_cast<std::size_t>(window_axis) >= input_shape.size()) {
        throw std::logic_error("window axis " + std::to_string(window_axis) +
                               " is not an axis of a network input with " +
                               std::to_string(input_shape.size()) + " axes");
    }
    const std::size_t axis = static_cast<std::size_t>(window_axis);
    for (std::size_t i = 0; i < input_shape.size(); ++i) {
        if (i < axis) {
            outer_ *= input_shape[i];
        } else if (i > axis) {
            inner_ *= input_shape[i];
        }
    }
    window_ = input_shape[axis];
    slot_.assign(outer_ * inner_, 0.0F);
    ring_.assign(window_ * slot_.size(), 0.0F);
}

void WindowStore::push() {
    std::memcpy(ring_.data() + (count_ % window_) * slot_.size(), slot_.data(),
                slot_.size() * sizeof(float));
    ++count_;
}

void WindowStore::assemble(std::span<float> network_input) const {
    if (count_ == 0) {
        throw std::logic_error("no frame pushed since the last reset");
    }
    if (network_input.size() != outer_ * window_ * inner_) {
        throw std::logic_error("the network input holds " + std::to_string(network_input.size()) +
                               " values, the window " + std::to_string(outer_ * window_ * inner_));
    }
    for (std::size_t position = 0; position < window_; ++position) {
        // The ring position of the frame at this window position, oldest
        // first; while the window is not full, the first frame stands in for
        // the missing oldest ones.
        std::size_t ring_position = 0;
        if (count_ >= window_) {
            ring_position = (count_ + position) % window_;
        } else if (position >= window_ - count_) {
            ring_position = position - (window_ - count_);
        }
        const float* frame = ring_.data() + ring_position * slot_.size();
        for (std::size_t o = 0; o < outer_; ++o) {
            std::memcpy(network_input.data() + (o * window_ + position) * inner_, frame + o * inner_,
                        inner_ * sizeof(float));
        }
    }
}

}  // namespace radar_detector::detail
