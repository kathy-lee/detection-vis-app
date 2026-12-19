#include <doctest/doctest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>

#include "build_engine_options.hpp"
#include "helpers.hpp"

using rd_test::contains;
using rd_test::message_of;
using rd_test::TempDir;
using rd_tools::parse_build_engine_options;

TEST_SUITE_BEGIN("unit");

TEST_CASE("build_engine default precisions follow files") {
    TempDir with_fp16;
    rd_test::bundle_with_fp16(with_fp16.path());
    CHECK(rd_tools::default_precisions(radar_detector::Bundle::load(with_fp16.path())) ==
          std::vector<std::string>{"fp32", "fp16"});

    TempDir fp32_only;
    rd_test::make_bundle(fp32_only.path());
    CHECK(rd_tools::default_precisions(radar_detector::Bundle::load(fp32_only.path())) ==
          std::vector<std::string>{"fp32"});
}

TEST_CASE("build_engine reads its options") {
    const auto plain = parse_build_engine_options({"some/bundle"});
    CHECK(plain.bundle == "some/bundle");
    CHECK_FALSE(plain.precisions.has_value());
    CHECK(plain.device == 0);
    CHECK_FALSE(plain.check);

    const auto full =
        parse_build_engine_options({"--precisions", "fp16,int8", "b", "--device", "1", "--check"});
    CHECK(full.bundle == "b");
    REQUIRE(full.precisions.has_value());
    CHECK(*full.precisions == std::vector<std::string>{"fp16", "int8"});
    CHECK(full.device == 1);
    CHECK(full.check);
}

TEST_CASE("build_engine refuses a wrong command line") {
    const auto refusal = [](const std::vector<std::string>& arguments) {
        return message_of<std::invalid_argument>([&] { parse_build_engine_options(arguments); });
    };
    CHECK(contains(refusal({}), "bundle folder is missing"));
    CHECK(contains(refusal({"b", "--fast"}), "--fast"));
    CHECK(contains(refusal({"b", "--precisions"}), "--precisions needs a value"));
    CHECK(contains(refusal({"b", "--device", "one"}), "'one'"));
    CHECK(contains(refusal({"b", "--device", "1x"}), "'1x'"));
    CHECK(contains(refusal({"a", "b"}), "more than one bundle"));
}

TEST_SUITE_END();
