#include <doctest/doctest.h>

#include <clocale>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

#include <radar_detector/types.hpp>
#include <radar_detector/version.hpp>

#include "helpers.hpp"
#include "npy.hpp"
#include "run_files.hpp"

using namespace radar_detector;
using rd_test::json;
using rd_test::TempDir;
using rd_tools::EmittedResult;
using rd_tools::FrameTimes;
namespace npy = rd_tools::npy;

namespace {

json read_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    return json::parse(in);
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// A result with `detections` detections, a 2 x 3 boolean map "freespace" and,
// if asked, candidates of 3 columns.
Result result_with(std::int64_t frame_id, int detections, bool candidates) {
    Result r;
    r.frame_id = frame_id;
    for (int k = 0; k < detections; ++k) {
        const double base = static_cast<double>(frame_id) + 0.5 * k;
        r.detections.push_back(Detection{.score = base, .class_id = k, .range_m = base + 1,
                                         .azimuth_deg = base + 2, .x_m = base + 3, .y_m = base + 4});
    }
    Map map;
    map.shape = {2, 3};
    map.type = Map::Type::boolean;
    map.data = {1, 0, 0, 1, 1, static_cast<std::uint8_t>(frame_id % 2)};
    r.maps.emplace("freespace", std::move(map));
    if (candidates) {
        r.candidates = Candidates{3, {1.0, 2.0, 0.5, 4.0, 5.0, 0.25}};
    }
    r.source_frame_ids = {frame_id};
    return r;
}

std::vector<double> doubles(const std::filesystem::path& path) {
    const npy::Array array = npy::load(path);
    const auto values = array.as<double>();
    return {values.begin(), values.end()};
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("a recording's results are written as one list and stacked arrays") {
    TempDir dir;
    std::vector<EmittedResult> results;
    results.push_back({result_with(10, 2, true), 0});
    results.push_back({result_with(11, 0, true), 1});
    Result last = result_with(12, 1, true);
    last.timestamp_s = 1.25;
    last.delay_frames = 3;
    last.n_predictions = 2;
    last.partial = true;
    last.source_frame_ids = {9, 10, 11, 12};
    results.push_back({last, std::nullopt});
    rd_tools::write_recording(dir.path() / "rec", results);

    const json listed = read_json(dir.path() / "rec" / "results.json");
    REQUIRE(listed["results"].size() == 3);
    const json& first = listed["results"][0];
    CHECK(first["frame_id"] == 10);
    CHECK(first["timestamp_s"].is_null());
    CHECK(first["delay_frames"] == 0);
    CHECK(first["n_predictions"] == 1);
    CHECK(first["partial"] == false);
    CHECK(first["flushed"] == false);
    CHECK(first["emitted_at"] == 0);
    CHECK(first["source_frame_ids"] == json::array({10}));
    CHECK(first["detections"] == json::array({0, 2}));
    CHECK(first["candidates"] == json::array({0, 2}));
    CHECK(listed["results"][1]["detections"] == json::array({2, 2}));
    CHECK(listed["results"][1]["candidates"] == json::array({2, 4}));
    const json& third = listed["results"][2];
    CHECK(third["timestamp_s"] == 1.25);
    CHECK(third["delay_frames"] == 3);
    CHECK(third["n_predictions"] == 2);
    CHECK(third["partial"] == true);
    CHECK(third["flushed"] == true);
    CHECK(third["emitted_at"].is_null());
    CHECK(third["source_frame_ids"] == json::array({9, 10, 11, 12}));
    CHECK(third["detections"] == json::array({2, 3}));
    CHECK(listed["detection_fields"] ==
          json::array({"score", "class_id", "range_m", "azimuth_deg", "x_m", "y_m"}));
    CHECK(listed["maps"] == json::array({"freespace"}));

    const npy::Array detections = npy::load(dir.path() / "rec" / "detections.npy");
    CHECK(detections.shape == std::vector<std::size_t>{3, 6});
    CHECK(doubles(dir.path() / "rec" / "detections.npy") ==
          std::vector<double>{10.0, 0.0, 11.0, 12.0, 13.0, 14.0,
                              10.5, 1.0, 11.5, 12.5, 13.5, 14.5,
                              12.0, 0.0, 13.0, 14.0, 15.0, 16.0});
    const npy::Array candidates = npy::load(dir.path() / "rec" / "candidates.npy");
    CHECK(candidates.shape == std::vector<std::size_t>{6, 3});
    CHECK(candidates.as<double>()[5] == 0.25);
    // the maps of all results, one after the other
    const npy::Array freespace = npy::load(dir.path() / "rec" / "map.freespace.npy");
    CHECK(freespace.descr == "|b1");
    CHECK(freespace.shape == std::vector<std::size_t>{3, 2, 3});
    const auto bits = freespace.as<std::uint8_t>();
    CHECK(std::vector<std::uint8_t>(bits.begin(), bits.end()) ==
          std::vector<std::uint8_t>{1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0});
}

TEST_CASE("results without candidates say so") {
    TempDir dir;
    rd_tools::write_recording(dir.path() / "rec", {{result_with(1, 1, false), 0}});
    const json listed = read_json(dir.path() / "rec" / "results.json");
    CHECK(listed["results"][0]["candidates"].is_null());
    CHECK_FALSE(std::filesystem::exists(dir.path() / "rec" / "candidates.npy"));
}

TEST_CASE("a recording without results still has its files") {
    TempDir dir;
    rd_tools::write_recording(dir.path() / "rec", {});
    CHECK(read_json(dir.path() / "rec" / "results.json")["results"].empty());
    CHECK(npy::load(dir.path() / "rec" / "detections.npy").shape == std::vector<std::size_t>{0, 6});
}

TEST_CASE("a float32 map keeps its type") {
    TempDir dir;
    Result r;
    Map map;
    map.shape = {2};
    map.type = Map::Type::float32;
    const float values[2] = {1.5F, -2.0F};
    map.data.resize(sizeof(values));
    std::memcpy(map.data.data(), values, sizeof(values));
    r.maps.emplace("heat", std::move(map));
    rd_tools::write_recording(dir.path() / "rec", {{r, 0}});
    const npy::Array heat = npy::load(dir.path() / "rec" / "map.heat.npy");
    CHECK(heat.descr == "<f4");
    CHECK(heat.shape == std::vector<std::size_t>{1, 2});
    CHECK(heat.as<float>()[1] == -2.0F);
}

TEST_CASE("the run file holds the times of every input frame") {
    TempDir dir;
    rd_tools::RunSummary summary;
    summary.precision = "fp16";
    summary.options = {{"read_ahead", 2}, {"warmup_frames", 10}};
    summary.load_s = 1.5;
    summary.peak_rss_mb = 812.25;
    summary.recordings = {{"first", 2}, {"second", 1}};
    const std::vector<FrameTimes> times = {{1.0, 0.5, 0.25, 7.5, 0.125},
                                           {2.0, 0.0, 0.25, 0.0, 0.0},
                                           {3.0, 3.0, 0.5, 8.5, 0.25}};
    rd_tools::write_run(dir.path(), summary, times);
    const json run = read_json(dir.path() / "run.json");
    CHECK(run["library"] == "cpp");
    CHECK(run["library_version"] == std::string(radar_detector::version));
    CHECK(run["precision"] == "fp16");
    CHECK(run["options"]["read_ahead"] == 2);
    CHECK(run["load_s"] == 1.5);
    CHECK(run["peak_rss_mb"] == 812.25);
    CHECK(run["recordings"] == json::array({{{"name", "first"}, {"frames", 2}},
                                            {{"name", "second"}, {"frames", 1}}}));
    CHECK(run["frames"]["read_ms"] == json::array({1.0, 2.0, 3.0}));
    CHECK(run["frames"]["wait_ms"] == json::array({0.5, 0.0, 3.0}));
    CHECK(run["frames"]["preprocess_ms"] == json::array({0.25, 0.25, 0.5}));
    CHECK(run["frames"]["inference_ms"] == json::array({7.5, 0.0, 8.5}));
    CHECK(run["frames"]["postprocess_ms"] == json::array({0.125, 0.0, 0.25}));
}

TEST_CASE("run files are locale independent") {
    struct RestoreLocale {
        std::locale cpp = std::locale();
        std::string c = std::setlocale(LC_ALL, nullptr);
        ~RestoreLocale() {
            std::locale::global(cpp);
            std::setlocale(LC_ALL, c.c_str());
        }
    } restore;
    try {
        std::locale::global(std::locale("de_DE.UTF-8"));
    } catch (const std::runtime_error&) {
        MESSAGE("skipped: the locale de_DE.UTF-8 is not installed");
        return;
    }
    // Proof that the decimal comma is in force for the C number functions.
    REQUIRE(std::to_string(0.5) == "0,500000");

    TempDir dir;
    rd_tools::RunSummary summary;
    summary.precision = "fp32";
    summary.load_s = 1.5;
    rd_tools::write_run(dir.path(), summary, {{1.5, 0.5, 0.25, 7.5, 0.125}});
    Result r = result_with(1, 1, false);
    r.timestamp_s = 0.0333;
    rd_tools::write_recording(dir.path() / "rec", {{r, 0}});

    const std::string run_text = read_text(dir.path() / "run.json");
    CHECK(rd_test::contains(run_text, "7.5"));
    CHECK_FALSE(rd_test::contains(run_text, "7,5"));
    CHECK(rd_test::contains(read_text(dir.path() / "rec" / "results.json"), "0.0333"));
    CHECK(read_json(dir.path() / "run.json")["frames"]["inference_ms"][0] == 7.5);
    // large counts are not split into groups of three digits either
    CHECK(rd_test::contains(read_text(dir.path() / "rec" / "detections.npy"), "'shape': (1, 6)"));
}

TEST_SUITE_END();
