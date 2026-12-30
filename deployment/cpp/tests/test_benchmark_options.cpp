#include <doctest/doctest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "benchmark_options.hpp"
#include "helpers.hpp"

using rd_test::contains;
using rd_test::message_of;
using rd_tools::parse_benchmark_options;

TEST_SUITE_BEGIN("unit");

TEST_CASE("benchmark reads its options") {
    const auto plain = parse_benchmark_options({"some/bundle", "--frames", "f.json", "--out", "o"});
    CHECK(plain.bundle == "some/bundle");
    CHECK(plain.frames == "f.json");
    CHECK(plain.out == "o");
    CHECK(plain.precision == "fp32");
    CHECK(plain.read_ahead == 2);
    CHECK(plain.warmup_frames == 10);
    CHECK(plain.device == 0);
    CHECK_FALSE(plain.limit.has_value());

    const auto full = parse_benchmark_options({"--out", "o", "--precision", "int8", "--read-ahead", "0",
                                               "--warmup-frames", "3", "--limit", "50", "--device", "1",
                                               "--frames", "f.json", "b"});
    CHECK(full.bundle == "b");
    CHECK(full.precision == "int8");
    CHECK(full.read_ahead == 0);
    CHECK(full.warmup_frames == 3);
    CHECK(full.device == 1);
    CHECK(full.limit == 50);
}

TEST_CASE("benchmark refuses a wrong command line") {
    const auto refusal = [](const std::vector<std::string>& arguments) {
        return message_of<std::invalid_argument>([&] { parse_benchmark_options(arguments); });
    };
    CHECK(contains(refusal({"--frames", "f", "--out", "o"}), "bundle folder is missing"));
    CHECK(contains(refusal({"b", "--out", "o"}), "--frames"));
    CHECK(contains(refusal({"b", "--frames", "f"}), "--out"));
    CHECK(contains(refusal({"b", "--frames", "f", "--out", "o", "--fast"}), "--fast"));
    CHECK(contains(refusal({"b", "--frames", "f", "--out", "o", "--limit", "many"}), "'many'"));
    CHECK(contains(refusal({"b", "--frames", "f", "--out", "o", "--limit", "0"}), "--limit"));
    CHECK(contains(refusal({"b", "--frames", "f", "--out", "o", "--read-ahead", "-1"}), "--read-ahead"));
    CHECK(contains(refusal({"b", "--frames"}), "--frames needs a value"));
    CHECK(contains(refusal({"a", "b", "--frames", "f", "--out", "o"}), "more than one bundle"));
}

TEST_SUITE_END();
