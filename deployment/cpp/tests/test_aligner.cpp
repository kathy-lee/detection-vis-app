// Assigning the outputs of window calls to their frames and combining the
// predictions of a frame made by several calls.
#include <doctest/doctest.h>

#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <radar_detector/bundle.hpp>

#include "temporal/aligner.hpp"

using namespace radar_detector;
using namespace radar_detector::detail;

namespace {

std::vector<int> all(int window) {
    std::vector<int> covers(static_cast<std::size_t>(window));
    std::iota(covers.begin(), covers.end(), 0);
    return covers;
}

TemporalContract contract(int window, int stride, std::vector<int> covers,
                          std::optional<std::string> combine = std::nullopt) {
    TemporalContract c;
    c.window = window;
    c.stride = stride;
    c.covers = std::move(covers);
    c.combine = std::move(combine);
    return c;
}

const TemporalContract eval = contract(16, 8, all(16), "mean");
const TemporalContract stream = contract(16, 1, {15});
const TemporalContract middle = contract(16, 1, {11});

// Each covered position's output of one call: the map "m" with the single
// value `value`, as a view of it.
PositionValues call_values(const TemporalContract& c, const float& value) {
    PositionValues values;
    for (const int position : c.covers) {
        FrameOutputs outputs;
        outputs["m"] = OutputView{std::span<const float>(&value, 1), {1}};
        values.push_back(PositionValue{position, std::move(outputs)});
    }
    return values;
}

float m_of(const Aligned& aligned) {
    return std::get<OwnedOutputs>(aligned.value).at("m").values.at(0);
}

std::vector<std::int64_t> indices(const std::vector<Aligned>& results) {
    std::vector<std::int64_t> out;
    for (const Aligned& r : results) {
        out.push_back(r.index);
    }
    return out;
}

std::vector<std::int64_t> range(std::int64_t from, std::int64_t to) {
    std::vector<std::int64_t> out(static_cast<std::size_t>(to - from));
    std::iota(out.begin(), out.end(), from);
    return out;
}

struct Driven {
    std::map<std::int64_t, std::vector<std::int64_t>> emitted;  // call end -> frames it emitted
    std::vector<Aligned> results;
};

// Pushes n frames; every call's value is its end index, so a combined value
// shows which calls contributed.
Driven drive(Aligner& aligner, const TemporalContract& c, int n) {
    Driven driven;
    for (int end = 0; end < n; ++end) {
        if (!c.call_ends_on(end)) {
            continue;
        }
        const float value = static_cast<float>(end);
        std::vector<Aligned> out = aligner.add_call(end, call_values(c, value));
        driven.emitted[end] = indices(out);
        for (Aligned& r : out) {
            driven.results.push_back(std::move(r));
        }
    }
    return driven;
}

std::vector<Aligned> run(const TemporalContract& c, int n) {
    Aligner aligner(c);
    return drive(aligner, c, n).results;
}

using Emitted = std::map<std::int64_t, std::vector<std::int64_t>>;

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("eval setting alignment") {
    const std::vector<Aligned> results = run(eval, 32);
    CHECK(indices(results) == range(0, 24));
    for (std::size_t i = 0; i < results.size(); ++i) {
        CHECK(results[i].n_predictions == (i < 8 ? 1 : 2));
        CHECK_FALSE(results[i].partial);
    }
    CHECK(m_of(results[8]) == doctest::Approx((15.0 + 23.0) / 2.0));
}

TEST_CASE("eval emission times and flush") {
    Aligner aligner(eval);
    const Driven driven = drive(aligner, eval, 32);
    CHECK(driven.emitted == Emitted{{15, range(0, 8)}, {23, range(8, 16)}, {31, range(16, 24)}});
    CHECK(indices(aligner.flush(false)) == range(24, 32));
}

TEST_CASE("stream setting") {
    Aligner aligner(stream);
    const Driven driven = drive(aligner, stream, 18);
    CHECK(driven.emitted == Emitted{{15, {15}}, {16, {16}}, {17, {17}}});
    CHECK(aligner.flush(false).empty());
}

TEST_CASE("middle position") {
    // covers [11]: each frame comes out 4 frames after it arrived
    Aligner aligner(middle);
    const Driven driven = drive(aligner, middle, 18);
    CHECK(driven.emitted == Emitted{{15, {11}}, {16, {12}}, {17, {13}}});
    CHECK(aligner.flush(false).empty());
}

TEST_CASE("shorter than window") {
    Aligner aligner(eval);
    const Driven driven = drive(aligner, eval, 15);
    CHECK(driven.emitted.empty());
    CHECK(aligner.flush(false).empty());
}

TEST_CASE("sources name the contributing windows") {
    const std::vector<Aligned> results = run(eval, 32);
    CHECK(results[8].first_source == 0);
    CHECK(results[8].last_source == 23);
    CHECK(results[0].first_source == 0);
    CHECK(results[0].last_source == 15);
}

TEST_CASE("end of recording is not partial") {
    Aligner aligner(eval);
    drive(aligner, eval, 32);
    const std::vector<Aligned> flushed = aligner.flush(false);
    CHECK(indices(flushed) == range(24, 32));
    for (const Aligned& r : flushed) {
        CHECK_FALSE(r.partial);
    }
}

TEST_CASE("gap marks pending partial") {
    Aligner aligner(eval);
    drive(aligner, eval, 32);
    const std::vector<Aligned> flushed = aligner.flush(true);
    CHECK(indices(flushed) == range(24, 32));
    for (const Aligned& r : flushed) {
        CHECK(r.partial);
    }
}

TEST_CASE("first frames after gap are partial") {
    Aligner aligner(eval);
    aligner.reset(true);
    const std::vector<Aligned> results = drive(aligner, eval, 32).results;
    REQUIRE(results.size() >= 16);
    for (std::size_t i = 0; i < 16; ++i) {
        CHECK(results[i].partial == (i < 8));
    }
}

TEST_CASE("reset drops pending") {
    Aligner aligner(eval);
    drive(aligner, eval, 32);
    aligner.reset();
    CHECK(aligner.flush(false).empty());
}

TEST_CASE("flush clears") {
    Aligner aligner(eval);
    drive(aligner, eval, 32);
    aligner.flush(false);
    CHECK(aligner.flush(false).empty());
}

TEST_CASE("max and latest") {
    for (const char* combine : {"max", "latest"}) {
        CAPTURE(combine);
        CHECK(m_of(run(contract(16, 8, all(16), combine), 32)[8]) == doctest::Approx(23.0));
    }
    // max keeps the larger value also when it came first
    Aligner aligner(contract(16, 8, all(16), "max"));
    const float high = 50.0F, low = 3.0F;
    aligner.add_call(15, call_values(eval, high));
    const std::vector<Aligned> out = aligner.add_call(23, call_values(eval, low));
    CHECK(m_of(out.at(0)) == doctest::Approx(50.0));
}

TEST_CASE("backend buffers may be overwritten") {
    // the backend reuses its output memory: values must be copied, not referenced
    Aligner aligner(eval);
    float shared = 1.0F;
    aligner.add_call(15, call_values(eval, shared));
    shared = 100.0F;
    const float three = 3.0F;
    const std::vector<Aligned> out = aligner.add_call(23, call_values(eval, three));
    CHECK(m_of(out.at(0)) == doctest::Approx(2.0));
}

TEST_CASE("the mean keeps the shape of the map") {
    Aligner aligner(eval);
    const std::vector<float> first = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const std::vector<float> second = {3.0F, 2.0F, 1.0F, 0.0F, -1.0F, -2.0F};
    const auto values_of = [](const std::vector<float>& values) {
        PositionValues out;
        for (const int position : eval.covers) {
            FrameOutputs outputs;
            outputs["m"] = OutputView{values, {2, 3}};
            out.push_back(PositionValue{position, std::move(outputs)});
        }
        return out;
    };
    aligner.add_call(15, values_of(first));
    const std::vector<Aligned> out = aligner.add_call(23, values_of(second));
    const OwnedOutput& m = std::get<OwnedOutputs>(out.at(0).value).at("m");
    CHECK(m.shape == std::vector<std::size_t>{2, 3});
    CHECK(m.values == std::vector<float>{2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F});
}

TEST_CASE("post-processed detections pass through unchanged") {
    // a network whose module post-processes each window position: the stream setting
    Aligner aligner(stream);
    Postprocessed done;
    done.processed.detections.push_back(Detection{.score = 0.7});
    done.seconds = 0.25;
    PositionValues values;
    values.push_back(PositionValue{15, std::move(done)});
    const std::vector<Aligned> out = aligner.add_call(15, std::move(values));
    REQUIRE(out.size() == 1);
    CHECK(out[0].index == 15);
    const Postprocessed& kept = std::get<Postprocessed>(out[0].value);
    REQUIRE(kept.processed.detections.size() == 1);
    CHECK(kept.processed.detections[0].score == 0.7);
    CHECK(kept.seconds == 0.25);
    CHECK(out[0].n_predictions == 1);
}

TEST_SUITE_END();
