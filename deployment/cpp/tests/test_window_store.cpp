// The store of the last frames, which assembles the window for the network.
#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "temporal/window_store.hpp"

using radar_detector::detail::WindowStore;

namespace {

// A window of 4 on axis 2, as T-RODNet's (1, 2, 16, 128, 128); a slot is
// (1, 2, 3, 3).
const std::vector<std::size_t> input_shape = {1, 2, 4, 3, 3};
constexpr int axis = 2;
constexpr std::size_t outer = 2, window = 4, inner = 9;
constexpr std::size_t slot_values = outer * inner;

// Frame k: values distinct from every other frame's.
std::vector<float> slot(int k) {
    std::vector<float> values(slot_values);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = 100.0F * static_cast<float>(k) + static_cast<float>(i);
    }
    return values;
}

void push(WindowStore& store, int k) {
    const std::vector<float> values = slot(k);
    std::copy(values.begin(), values.end(), store.slot().begin());
    store.push();
}

// The network input holding these four frames, oldest first.
std::vector<float> window_of(int a, int b, int c, int d) {
    const std::vector<std::vector<float>> frames = {slot(a), slot(b), slot(c), slot(d)};
    std::vector<float> input(outer * window * inner);
    for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t w = 0; w < window; ++w) {
            for (std::size_t i = 0; i < inner; ++i) {
                input[(o * window + w) * inner + i] = frames[w][o * inner + i];
            }
        }
    }
    return input;
}

std::vector<float> assembled(const WindowStore& store) {
    std::vector<float> input(outer * window * inner, -7.0F);
    store.assemble(input);
    return input;
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("slot is one frame") {
    WindowStore store(input_shape, axis);
    CHECK(store.slot().size() == slot_values);
    CHECK(store.window() == 4);
}

TEST_CASE("order after wraparound") {
    WindowStore store(input_shape, axis);
    for (int k = 0; k < 6; ++k) {
        push(store, k);
    }
    CHECK(assembled(store) == window_of(2, 3, 4, 5));
}

TEST_CASE("missing slots repeat the first") {
    WindowStore store(input_shape, axis);
    push(store, 0);
    push(store, 1);
    CHECK(assembled(store) == window_of(0, 0, 0, 1));
}

TEST_CASE("reset forgets") {
    WindowStore store(input_shape, axis);
    for (int k = 0; k < 4; ++k) {
        push(store, k);
    }
    store.reset();
    push(store, 9);
    CHECK(assembled(store) == window_of(9, 9, 9, 9));
}

TEST_CASE("the slot may be overwritten after a push") {
    WindowStore store(input_shape, axis);
    push(store, 0);
    std::fill(store.slot().begin(), store.slot().end(), -1.0F);
    push(store, 1);
    CHECK(assembled(store) == window_of(0, 0, 0, 1));
}

TEST_CASE("a full window in order") {
    WindowStore store(input_shape, axis);
    for (int k = 0; k < 4; ++k) {
        push(store, k);
    }
    CHECK(assembled(store) == window_of(0, 1, 2, 3));
}

TEST_CASE("assembling without a frame is refused") {
    WindowStore store(input_shape, axis);
    std::vector<float> input(outer * window * inner);
    CHECK_THROWS_AS(store.assemble(input), std::logic_error);
    push(store, 0);
    store.reset();
    CHECK_THROWS_AS(store.assemble(input), std::logic_error);
}

TEST_CASE("assembling into memory of another size is refused") {
    WindowStore store(input_shape, axis);
    push(store, 0);
    std::vector<float> small(10);
    CHECK_THROWS_AS(store.assemble(small), std::logic_error);
}

TEST_SUITE_END();
