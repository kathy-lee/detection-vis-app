#pragma once

#include <cstddef>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace radar_detector::detail {

// One output of the network, in memory that belongs to the backend.
struct OutputView {
    std::span<const float> values;
    std::vector<std::size_t> shape;
};

using Outputs = std::map<std::string, OutputView, std::less<>>;

// Runs the network of one model file. The caller writes the network input
// into input_memory() and calls run().
class Backend {
public:
    virtual ~Backend() = default;

    // The memory of the single network input, float32 values in the order of
    // input_shape(). It stays at the same address for the life of the backend.
    virtual std::span<std::byte> input_memory() = 0;

    virtual std::vector<std::size_t> input_shape() const = 0;

    // Runs the network on what input_memory() holds and returns when the
    // outputs are ready. The outputs are overwritten by the next call.
    virtual const Outputs& run() = 0;
};

}  // namespace radar_detector::detail
