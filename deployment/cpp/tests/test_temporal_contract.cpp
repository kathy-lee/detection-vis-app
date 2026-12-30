#include <doctest/doctest.h>

#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/errors.hpp>

#include "helpers.hpp"
#include "temporal/contract.hpp"

using namespace radar_detector;
using rd_test::contains;
using rd_test::json;
using rd_test::make_bundle;
using rd_test::message_of;
using rd_test::TempDir;

namespace {

json eval_block() {
    return {{"window", 16}, {"stride", 8}, {"covers", "all"},
            {"combine", "mean"}, {"fill", "none"}, {"frame_period_s", 1.0 / 30}};
}

json stream_block() {
    return {{"window", 16}, {"stride", 1}, {"covers", {15}}, {"fill", "none"}};
}

// The eval block with `change` applied; a null value removes the key.
json changed(const json& change) {
    json block = eval_block();
    for (const auto& [key, value] : change.items()) {
        if (value.is_null()) {
            block.erase(key);
        } else {
            block[key] = value;
        }
    }
    return block;
}

std::string load_error(const json& block) {
    TempDir dir;
    make_bundle(dir.path(), {{"temporal", block}});
    return message_of<BundleError>([&] { Bundle::load(dir.path()); });
}

std::vector<std::int64_t> call_ends(const TemporalContract& contract, std::int64_t frames) {
    std::vector<std::int64_t> ends;
    for (std::int64_t i = 0; i < frames; ++i) {
        if (contract.call_ends_on(i)) {
            ends.push_back(i);
        }
    }
    return ends;
}

TemporalContract eval_contract_with(std::optional<std::string> combine) {
    TemporalContract contract;
    contract.window = 16;
    contract.stride = 8;
    contract.covers.resize(16);
    std::iota(contract.covers.begin(), contract.covers.end(), 0);
    contract.combine = std::move(combine);
    return contract;
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("absent is single frame") {
    CHECK(detail::contract_from(nullptr) == TemporalContract());
    const TemporalContract single;
    CHECK(single.window == 1);
    CHECK(single.stride == 1);
    CHECK(single.covers == std::vector<int>{0});
    CHECK_FALSE(single.combine.has_value());
    CHECK(single.fill == "none");
    CHECK_FALSE(single.frame_period_s.has_value());
}

TEST_CASE("bundle without block is single frame") {
    TempDir dir;
    CHECK(Bundle::load(make_bundle(dir.path())).temporal() == TemporalContract());
}

TEST_CASE("both settings load") {
    for (const json& block : {eval_block(), stream_block()}) {
        TempDir dir;
        const Bundle bundle = Bundle::load(make_bundle(dir.path(), {{"temporal", block}}));
        CHECK(bundle.temporal().window == 16);
    }
}

TEST_CASE("the eval setting is read field by field") {
    const json block = eval_block();
    const TemporalContract contract = detail::contract_from(&block);
    CHECK(contract.window == 16);
    CHECK(contract.stride == 8);
    CHECK(contract.combine == std::optional<std::string>("mean"));
    CHECK(contract.fill == "none");
    REQUIRE(contract.frame_period_s.has_value());
    CHECK(*contract.frame_period_s == doctest::Approx(1.0 / 30));
    CHECK(contract.overlapping());
}

TEST_CASE("the stream setting does not overlap") {
    const json block = stream_block();
    const TemporalContract contract = detail::contract_from(&block);
    CHECK(contract.covers == std::vector<int>{15});
    CHECK_FALSE(contract.combine.has_value());
    CHECK_FALSE(contract.frame_period_s.has_value());
    CHECK_FALSE(contract.overlapping());
}

TEST_CASE("all expands to every index") {
    const json block = eval_block();
    std::vector<int> every(16);
    std::iota(every.begin(), every.end(), 0);
    CHECK(detail::contract_from(&block).covers == every);
}

TEST_CASE("covers list is sorted") {
    const json block = changed({{"stride", 16}, {"covers", {15, 3}}, {"combine", nullptr}});
    CHECK(detail::contract_from(&block).covers == std::vector<int>{3, 15});
}

TEST_CASE("calls end on these frames") {
    SUBCASE("a window model waits for a full window") {
        const json block = eval_block();
        const TemporalContract contract = detail::contract_from(&block);
        CHECK(call_ends(contract, 40) == std::vector<std::int64_t>{15, 23, 31, 39});
        CHECK(contract.first_end() == 15);
    }
    SUBCASE("a single-frame model calls on every frame") {
        const json block = {{"window", 1}, {"stride", 1}, {"covers", {0}}, {"fill", "none"}};
        const TemporalContract contract = detail::contract_from(&block);
        CHECK(call_ends(contract, 3) == std::vector<std::int64_t>{0, 1, 2});
        CHECK(contract.first_end() == 0);
    }
}

TEST_CASE("bad blocks refused") {
    struct Case {
        json change;
        std::string message;
    };
    const std::vector<Case> cases = {
        {{{"stride", 17}}, "stride"},
        {{{"covers", {16}}}, "covers"},
        {{{"combine", nullptr}}, "combine"},              // overlap without combine
        {{{"stride", 16}}, "combine"},                    // combine without overlap
        {{{"stride", 1}, {"covers", {15}}}, "combine"},
        {{{"state", json::object()}}, "state"},
        {{{"window", 0}}, "window"},
        {{{"frame_period_s", 0}}, "frame_period_s"},
        {{{"covers", json::array()}}, "covers"},
        {{{"covers", {3, 3}}}, "covers"},
        {{{"combine", "median"}}, "combine"},
        {{{"fill", "zeros"}}, "fill"},
        // Numbers past the range of an int must not wrap into valid ones:
        // 2^32 would become 0, 2^32 + 16 would become 16.
        {{{"stride", 4294967296}}, "stride"},
        {{{"window", 4294967312}}, "window"},
        {{{"covers", {4294967296}}}, "covers"},
    };
    for (const Case& bad : cases) {
        CAPTURE(bad.change.dump());
        const std::string message = load_error(changed(bad.change));
        CAPTURE(message);
        CHECK(contains(message, bad.message));
    }
}

TEST_CASE("combine nms is refused naming nms") {
    const std::string message = load_error(changed({{"combine", "nms"}}));
    CHECK(contains(message, "nms"));
    CHECK(contains(message, "not supported"));
}

TEST_CASE("fill repeat_first is refused naming repeat_first") {
    const std::string message = load_error(changed({{"fill", "repeat_first"}}));
    CHECK(contains(message, "repeat_first"));
    CHECK(contains(message, "not supported"));
}

TEST_CASE("combine fits output kind") {
    CHECK_NOTHROW(detail::check_output_kind(eval_contract_with("mean"), "maps"));
    CHECK_NOTHROW(detail::check_output_kind(eval_contract_with("latest"), "maps"));
    CHECK_NOTHROW(detail::check_output_kind(eval_contract_with("latest"), "detections"));
    CHECK_NOTHROW(detail::check_output_kind(eval_contract_with(std::nullopt), "maps"));

    const std::string message = message_of<BundleError>(
        [] { detail::check_output_kind(eval_contract_with("max"), "detections"); });
    CHECK(contains(message, "max"));
    CHECK(contains(message, "detections"));
}

TEST_SUITE_END();
