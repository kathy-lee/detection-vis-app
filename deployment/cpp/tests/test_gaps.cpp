// Noticing missing frames between two calls.
#include <doctest/doctest.h>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "temporal/gaps.hpp"

using radar_detector::detail::GapDetector;

namespace {

using Seq = std::optional<std::int64_t>;
using Time = std::optional<double>;
const std::nullopt_t none = std::nullopt;

std::vector<bool> gaps(GapDetector& detector, const std::vector<std::pair<Seq, Time>>& frames) {
    std::vector<bool> out;
    for (const auto& [seq, timestamp] : frames) {
        out.push_back(detector.is_gap(seq, timestamp));
    }
    return out;
}

std::vector<bool> gaps(GapDetector&& detector, const std::vector<std::pair<Seq, Time>>& frames) {
    return gaps(detector, frames);
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("seq decides") {
    CHECK(gaps(GapDetector(none), {{1, none}, {2, none}, {4, none}, {4, none}, {5, none}}) ==
          std::vector<bool>{false, false, true, true, false});
    // consecutive seq wins over a timestamp jump
    CHECK(gaps(GapDetector(0.1), {{1, 0.0}, {2, 5.0}}) == std::vector<bool>{false, false});
}

TEST_CASE("timestamps") {
    CHECK(gaps(GapDetector(0.1), {{none, 0.0}, {none, 0.14}, {none, 0.30}}) ==
          std::vector<bool>{false, false, true});
}

TEST_CASE("timestamps used when only one frame has seq") {
    CHECK(gaps(GapDetector(0.1), {{none, 0.0}, {7, 0.5}}) == std::vector<bool>{false, true});
}

TEST_CASE("backwards timestamp is a gap") {
    CHECK(gaps(GapDetector(0.1), {{none, 1.0}, {none, 0.9}}) == std::vector<bool>{false, true});
}

TEST_CASE("no information no gap") {
    CHECK(gaps(GapDetector(none), {{none, none}, {none, none}}) == std::vector<bool>{false, false});
    CHECK(gaps(GapDetector(none), {{none, 0.0}, {none, 9.0}}) == std::vector<bool>{false, false});
}

TEST_CASE("first frame after reset is never a gap") {
    GapDetector detector(none);
    gaps(detector, {{1, none}});
    detector.reset();
    CHECK_FALSE(detector.is_gap(9, none));
}

TEST_CASE("break stream") {
    GapDetector detector(none);
    gaps(detector, {{1, none}});
    CHECK_FALSE(detector.broken());
    detector.break_stream();
    CHECK(detector.broken());
    CHECK(gaps(detector, {{2, none}, {3, none}}) == std::vector<bool>{true, false});
    CHECK_FALSE(detector.broken());
}

TEST_SUITE_END();
