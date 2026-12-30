#include <doctest/doctest.h>

#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#include "checks.hpp"

using radar_detector::detail::all_finite;

namespace {

const float nan = std::numeric_limits<float>::quiet_NaN();
const float infinity = std::numeric_limits<float>::infinity();

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("all_finite accepts ordinary values") {
    const std::vector<float> values = {0.0F, -0.0F, 1.5F, -3.0e30F,
                                       std::numeric_limits<float>::max(),
                                       std::numeric_limits<float>::lowest(),
                                       std::numeric_limits<float>::denorm_min()};
    CHECK(all_finite(std::span<const float>(values)));
}

TEST_CASE("all_finite accepts an empty span") {
    CHECK(all_finite(std::span<const float>()));
}

TEST_CASE("all_finite finds NaN and both infinities") {
    for (const float bad : {nan, -nan, infinity, -infinity}) {
        const std::vector<float> values = {1.0F, bad, 2.0F};
        CHECK_FALSE(all_finite(std::span<const float>(values)));
    }
}

TEST_CASE("all_finite finds a bad value at every position") {
    // 17 values: more than one block of any width the loop may be compiled to, plus a rest
    for (std::size_t at = 0; at < 17; ++at) {
        std::vector<float> values(17, 1.0F);
        values[at] = at % 2 == 0 ? nan : infinity;
        CAPTURE(at);
        CHECK_FALSE(all_finite(std::span<const float>(values)));
    }
}

TEST_CASE("all_finite reads bytes that are not aligned to a float") {
    std::vector<float> values(9, 1.0F);
    std::vector<std::byte> bytes(values.size() * sizeof(float) + 1);
    std::memcpy(bytes.data() + 1, values.data(), values.size() * sizeof(float));
    const std::span<const std::byte> shifted(bytes.data() + 1, values.size() * sizeof(float));
    CHECK(all_finite(shifted));
    values[8] = nan;
    std::memcpy(bytes.data() + 1, values.data(), values.size() * sizeof(float));
    CHECK_FALSE(all_finite(shifted));
}

TEST_SUITE_END();
