// The detector on the GPU, with the two-convolution test model and the tiny
// module: loading, warm-up, and what happens to memory and results when
// detectors come and go.
#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include <radar_detector/bundle.hpp>
#include <radar_detector/detector.hpp>
#include <radar_detector/errors.hpp>
#include <radar_detector/types.hpp>

#include "detector_internal.hpp"
#include "helpers.hpp"
#include "tiny_module.hpp"

using namespace radar_detector;
using rd_test::Calls;
using rd_test::TempDir;
using rd_test::TinyModule;

namespace {

const std::filesystem::path models = RD_PYTHON_TEST_DATA;

bool models_present() {
    if (std::filesystem::exists(models / "tiny_fp32.onnx")) {
        return true;
    }
    MESSAGE("skipped: the tiny test models are not in " << models.string());
    return false;
}

// One bundle for the whole run, so that its engine is built once.
const std::filesystem::path& shared_bundle() {
    static const TempDir dir;
    static const std::filesystem::path folder = rd_test::tiny_bundle(dir.path(), models / "tiny_fp32.onnx");
    return folder;
}

Detector tiny_detector(const std::shared_ptr<Calls>& calls, Options options = {.warmup_frames = 0},
                       bool frame_is_network_input = false) {
    return detail::make_detector(Bundle::load(shared_bundle()),
                                 std::make_unique<TinyModule>(calls, frame_is_network_input), options);
}

// The input of the backend tests, for which the Python library's output is known.
std::vector<float> fixed_input() {
    std::vector<float> values(TinyModule::values);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>((i * 7919) % 1000) / 1000.0F;
    }
    return values;
}

std::span<const std::byte> bytes(const std::vector<float>& values) {
    return std::as_bytes(std::span<const float>(values));
}

std::vector<float> output_of(Detector& detector, const std::vector<float>& input) {
    const std::vector<Result> results = detector.detect(bytes(input), FrameInfo{});
    REQUIRE(results.size() == 1);
    return rd_test::floats_of(results[0].maps.at("output"));
}

std::size_t free_gpu_bytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    REQUIRE(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
    return free_bytes;
}

}  // namespace

TEST_SUITE_BEGIN("gpu");

TEST_CASE("detect returns the network's output with its times") {
    if (!models_present()) return;
    const auto calls = std::make_shared<Calls>();
    Detector detector = tiny_detector(calls);
    const std::vector<Result> results = detector.detect(
        bytes(fixed_input()), FrameInfo{.frame_id = 7, .timestamp_s = 1.5}, DetectOptions{.keep_candidates = true});
    REQUIRE(results.size() == 1);
    const Result& r = results[0];
    CHECK(r.frame_id == 7);
    CHECK(r.timestamp_s == 1.5);
    const std::vector<float> output = rd_test::floats_of(r.maps.at("output"));
    REQUIRE(output.size() == TinyModule::values);
    // values of the Python library for this input
    CHECK(output[0] == doctest::Approx(1.6537598371505737).epsilon(1e-5));
    CHECK(output[1023] == doctest::Approx(1.6566402912139893).epsilon(1e-5));
    CHECK(r.candidates.has_value());
    CHECK(r.stage_times.preprocess_s > 0);
    CHECK(r.stage_times.inference_s > 0);
    CHECK(r.stage_times.postprocess_s > 0);
    CHECK(detector.last_call().inference_s == r.stage_times.inference_s);
    CHECK(detector.load_seconds() > 0);
    CHECK(detector.bundle().network() == "Tiny");
}

TEST_CASE("warm-up runs before the first real frame") {
    if (!models_present()) return;
    const auto calls = std::make_shared<Calls>();
    Detector detector = tiny_detector(calls, Options{.warmup_frames = 3});
    CHECK(calls->postprocess == 3);
    // the warm-up leaves nothing behind: the first real frame gives its own result
    const std::vector<float> output = output_of(detector, fixed_input());
    CHECK(output[0] == doctest::Approx(1.6537598371505737).epsilon(1e-5));
    CHECK(calls->postprocess == 4);
}

TEST_CASE("no warm-up when none is asked for") {
    if (!models_present()) return;
    const auto calls = std::make_shared<Calls>();
    Detector detector = tiny_detector(calls, Options{.warmup_frames = 0});
    CHECK(calls->postprocess == 0);
}

TEST_CASE("the frame buffer feeds the network without a copy") {
    if (!models_present()) return;
    const auto calls = std::make_shared<Calls>();
    Detector direct = tiny_detector(calls, Options{.warmup_frames = 0}, true);
    Detector copying = tiny_detector(std::make_shared<Calls>());
    const std::vector<float> input = fixed_input();
    const std::span<std::byte> buffer = direct.frame_buffer();
    REQUIRE(buffer.size() == input.size() * sizeof(float));
    std::memcpy(buffer.data(), input.data(), buffer.size());
    const std::vector<Result> results = direct.detect(buffer, FrameInfo{});
    CHECK(calls->preprocess == 0);
    CHECK(rd_test::floats_of(results.at(0).maps.at("output")) == output_of(copying, input));
}

TEST_CASE("two detectors in one process give equal results") {
    if (!models_present()) return;
    Detector one = tiny_detector(std::make_shared<Calls>());
    Detector two = tiny_detector(std::make_shared<Calls>());
    const std::vector<float> input = fixed_input();
    std::vector<float> other = input;
    std::reverse(other.begin(), other.end());
    const std::vector<float> from_one = output_of(one, input);
    output_of(two, other);
    CHECK(output_of(two, input) == from_one);
    CHECK(output_of(one, input) == from_one);
}

TEST_CASE("results stay valid after their detector is destroyed") {
    if (!models_present()) return;
    std::vector<Result> results;
    std::vector<float> expected;
    {
        Detector detector = tiny_detector(std::make_shared<Calls>());
        results = detector.detect(bytes(fixed_input()), FrameInfo{.frame_id = 4},
                                  DetectOptions{.keep_candidates = true});
        expected = rd_test::floats_of(results.at(0).maps.at("output"));
    }
    // another detector takes the place of the first
    Detector next = tiny_detector(std::make_shared<Calls>());
    std::vector<float> other = fixed_input();
    std::reverse(other.begin(), other.end());
    output_of(next, other);
    CHECK(results.at(0).frame_id == 4);
    CHECK(rd_test::floats_of(results[0].maps.at("output")) == expected);
    CHECK(results[0].candidates->values.at(0) == doctest::Approx(1.6537598371505737).epsilon(1e-5));
}

TEST_CASE("a moved detector works") {
    if (!models_present()) return;
    Detector first = tiny_detector(std::make_shared<Calls>());
    const std::vector<float> expected = output_of(first, fixed_input());
    Detector moved = std::move(first);
    CHECK(output_of(moved, fixed_input()) == expected);
    Detector target = tiny_detector(std::make_shared<Calls>());
    target = std::move(moved);
    CHECK(output_of(target, fixed_input()) == expected);
}

TEST_CASE("GPU memory returns after a detector is destroyed") {
    if (!models_present()) return;
    // The first detector of a process also sets up CUDA itself, which stays;
    // so one detector comes and goes before anything is measured. Another
    // program changing its GPU memory during this test can disturb it.
    { Detector first = tiny_detector(std::make_shared<Calls>()); }
    const std::size_t before = free_gpu_bytes();
    std::size_t during = 0;
    {
        Detector detector = tiny_detector(std::make_shared<Calls>());
        output_of(detector, fixed_input());
        during = free_gpu_bytes();
    }
    const std::size_t after = free_gpu_bytes();
    REQUIRE(during < before);
    const std::size_t used = before - during;
    const std::size_t kept = before > after ? before - after : 0;
    CAPTURE(used);
    CAPTURE(kept);
    CHECK(kept * 4 < used);
}

TEST_CASE("without permission to build, a missing engine is refused") {
    if (!models_present()) return;
    TempDir dir;
    const Bundle bundle = Bundle::load(rd_test::tiny_bundle(dir.path(), models / "tiny_fp32.onnx"));
    CHECK_THROWS_AS(detail::make_detector(bundle, std::make_unique<TinyModule>(std::make_shared<Calls>()),
                                          Options{.warmup_frames = 0, .build_engine = false}),
                    EngineError);
}

TEST_CASE("a precision the bundle has no file for is refused naming the tool") {
    if (!models_present()) return;
    const std::string message = rd_test::message_of<BackendError>([&] {
        detail::make_detector(Bundle::load(shared_bundle()),
                              std::make_unique<TinyModule>(std::make_shared<Calls>()),
                              Options{.precision = "fp16", .warmup_frames = 0});
    });
    CHECK(rd_test::contains(message, "tools.make_precision_models"));
}

TEST_SUITE_END();
