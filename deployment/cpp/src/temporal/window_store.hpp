#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace radar_detector::detail {

// Holds the last `window` preprocessed frames of a model that takes several
// frames, and writes them into the network input as one window.
//
// A slot is one frame: the network input without its window axis.
// Preprocessing writes into slot() and the frame is pushed; assemble() writes
// the window, oldest frame first. Until the window is full, the missing
// oldest positions repeat the first frame.
class WindowStore {
public:
    // input_shape: the shape of the network input; window_axis: the axis of
    // it that holds the frames of a window. Throws std::logic_error if the
    // axis is not one of the shape.
    WindowStore(std::vector<std::size_t> input_shape, int window_axis);

    // How many frames a window holds.
    int window() const { return static_cast<int>(window_); }

    // Where preprocessing writes the next frame. The memory stays the same
    // for the life of the store and may be overwritten after push().
    std::span<float> slot() { return slot_; }

    // Takes what slot() holds as the newest frame.
    void push();

    // Writes the window into `network_input`, which has the network input's
    // size. Throws std::logic_error if no frame was pushed since the last
    // reset or if the size is another.
    void assemble(std::span<float> network_input) const;

    // Forgets every frame.
    void reset() { count_ = 0; }

private:
    std::size_t outer_ = 1;   // elements before the window axis
    std::size_t window_ = 1;
    std::size_t inner_ = 1;   // elements after the window axis
    std::vector<float> slot_;
    std::vector<float> ring_;  // push number k lies at position k modulo window
    std::size_t count_ = 0;    // pushes since the last reset
};

}  // namespace radar_detector::detail
