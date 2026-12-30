#pragma once

#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <radar_detector/errors.hpp>

#include "backends/backend.hpp"

namespace rd_test {

// A backend without a GPU: the output "output" is the input times `factor`
// (two unless changed), by default in the shape (1, 16, 8, 8) of the
// two-convolution test models.
class FakeBackend final : public radar_detector::detail::Backend {
public:
    explicit FakeBackend(std::vector<std::size_t> shape = {1, 16, 8, 8}) : shape_(std::move(shape)) {
        std::size_t count = 1;
        for (const std::size_t d : shape_) {
            count *= d;
        }
        input_.assign(count, 0.0F);
        output_.assign(count, 0.0F);
        outputs_["output"] = radar_detector::detail::OutputView{output_, shape_};
    }

    std::span<std::byte> input_memory() override { return std::as_writable_bytes(std::span<float>(input_)); }
    std::vector<std::size_t> input_shape() const override { return shape_; }

    const radar_detector::detail::Outputs& run() override {
        ++runs;
        if (fail) {
            throw radar_detector::BackendError("the fake network failed");
        }
        if (fail_unexpectedly) {
            throw std::runtime_error("the fake network failed unexpectedly");
        }
        for (std::size_t i = 0; i < input_.size(); ++i) {
            output_[i] = factor * input_[i];
        }
        if (poison) {
            output_[5] = std::numeric_limits<float>::quiet_NaN();
        }
        return outputs_;
    }

    int runs = 0;
    float factor = 2.0F;             // output = factor * input
    bool fail = false;               // run() throws a BackendError
    bool fail_unexpectedly = false;  // run() throws something that is not a library error
    bool poison = false;             // run() returns a value that is not a number

private:
    std::vector<std::size_t> shape_;
    std::vector<float> input_, output_;
    radar_detector::detail::Outputs outputs_;
};

}  // namespace rd_test
