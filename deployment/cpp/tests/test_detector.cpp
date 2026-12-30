// The detector's path for a single-frame model, without a GPU: the network is
// a fake that doubles its input.
#include <doctest/doctest.h>

#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/detector.hpp>
#include <radar_detector/errors.hpp>
#include <radar_detector/types.hpp>

#include "fake_backend.hpp"
#include "helpers.hpp"
#include "pipeline.hpp"
#include "tiny_module.hpp"

using namespace radar_detector;
using namespace radar_detector::detail;
using rd_test::Calls;
using rd_test::contains;
using rd_test::FakeBackend;
using rd_test::json;
using rd_test::message_of;
using rd_test::TempDir;
using rd_test::TinyModule;

namespace {

// A pipeline around the fake backend and the tiny module.
struct Rig {
    TempDir dir;
    std::shared_ptr<Calls> calls = std::make_shared<Calls>();
    FakeBackend* backend = nullptr;
    std::unique_ptr<Pipeline> pipeline;

    explicit Rig(bool frame_is_network_input = false) {
        auto fake = std::make_unique<FakeBackend>();
        backend = fake.get();
        pipeline = std::make_unique<Pipeline>(
            std::make_unique<TinyModule>(calls, frame_is_network_input),
            Bundle::load(rd_test::make_bundle(dir.path())), std::move(fake));
    }
};

std::vector<float> frame(float first = 1.0F) {
    std::vector<float> values(TinyModule::values);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = first + 0.001F * static_cast<float>(i);
    }
    return values;
}

std::span<const std::byte> bytes(const std::vector<float>& values) {
    return std::as_bytes(std::span<const float>(values));
}

std::vector<float> doubled(std::vector<float> values) {
    for (float& v : values) {
        v *= 2.0F;
    }
    return values;
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("detect returns one result with the caller's frame_id and timestamp") {
    Rig rig;
    const std::vector<float> input = frame(3.0F);
    const std::vector<Result> results =
        rig.pipeline->detect(bytes(input), FrameInfo{.frame_id = 7, .timestamp_s = 1.5}, {});
    REQUIRE(results.size() == 1);
    const Result& r = results[0];
    CHECK(r.frame_id == 7);
    CHECK(r.timestamp_s == 1.5);
    REQUIRE(r.detections.size() == 1);
    CHECK(r.detections[0].score == 6.0);
    CHECK(rd_test::floats_of(r.maps.at("output")) == doubled(input));
    CHECK(r.source_frame_ids == std::vector<std::int64_t>{7});
    CHECK(r.delay_frames == 0);
    CHECK(r.n_predictions == 1);
    CHECK_FALSE(r.partial);
    CHECK(rig.backend->runs == 1);
}

TEST_CASE("a frame without a timestamp gives a result without one") {
    Rig rig;
    const auto results = rig.pipeline->detect(bytes(frame()), FrameInfo{.frame_id = 1}, {});
    CHECK_FALSE(results.at(0).timestamp_s.has_value());
}

TEST_CASE("candidates absent by default") {
    Rig rig;
    const std::vector<float> input = frame();
    CHECK_FALSE(rig.pipeline->detect(bytes(input), FrameInfo{}, {}).at(0).candidates.has_value());
    const auto kept = rig.pipeline->detect(bytes(input), FrameInfo{}, DetectOptions{.keep_candidates = true});
    REQUIRE(kept.at(0).candidates.has_value());
    CHECK(kept[0].candidates->rows() == 4);
}

TEST_CASE("wrong size refused") {
    Rig rig;
    const std::vector<float> small(TinyModule::values - 1, 1.0F);
    const std::string message =
        message_of<InputError>([&] { rig.pipeline->detect(bytes(small), FrameInfo{}, {}); });
    CHECK(contains(message, "4092 bytes"));
    CHECK(contains(message, "4096 bytes"));
    CHECK(rig.backend->runs == 0);
}

TEST_CASE("NaN refused") {
    Rig rig;
    std::vector<float> bad = frame();
    bad[345] = std::numeric_limits<float>::quiet_NaN();
    const std::string message =
        message_of<InputError>([&] { rig.pipeline->detect(bytes(bad), FrameInfo{}, {}); });
    CHECK(contains(message, "NaN"));
    CHECK(rig.backend->runs == 0);
}

TEST_CASE("infinity refused") {
    Rig rig;
    std::vector<float> bad = frame();
    bad.back() = -std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS(rig.pipeline->detect(bytes(bad), FrameInfo{}, {}), InputError);
}

TEST_CASE("non-finite network output refused") {
    Rig rig;
    rig.backend->poison = true;
    const std::string message = message_of<BackendError>(
        [&] { rig.pipeline->detect(bytes(frame()), FrameInfo{.frame_id = 12}, {}); });
    CHECK(contains(message, "non-finite values in network output 'output'"));
    CHECK(contains(message, "frame 12"));
    CHECK(rig.calls->postprocess == 0);
}

TEST_CASE("a refused or failed frame leaves the detector usable") {
    Rig rig;
    const std::vector<float> good = frame(2.0F);
    std::vector<float> bad = good;
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(rig.pipeline->detect(bytes(bad), FrameInfo{}, {}), InputError);
    rig.backend->fail = true;
    CHECK_THROWS_AS(rig.pipeline->detect(bytes(good), FrameInfo{}, {}), BackendError);
    rig.backend->fail = false;
    const auto results = rig.pipeline->detect(bytes(good), FrameInfo{.frame_id = 3}, {});
    REQUIRE(results.size() == 1);
    CHECK(results[0].frame_id == 3);
    CHECK(results[0].detections.at(0).score == 4.0);
    CHECK_FALSE(results[0].partial);
}

TEST_CASE("stage times sum to the call") {
    Rig rig;
    const auto results = rig.pipeline->detect(bytes(frame()), FrameInfo{}, {});
    const StageTimes& t = results.at(0).stage_times;
    CHECK(t.preprocess_s > 0);
    CHECK(t.inference_s > 0);
    CHECK(t.postprocess_s > 0);
    CHECK(t.library_total_s() == doctest::Approx(t.preprocess_s + t.inference_s + t.postprocess_s));
    const StageTimes call = rig.pipeline->last_call();
    CHECK(call.preprocess_s == t.preprocess_s);
    CHECK(call.inference_s == t.inference_s);
    // the call's post-processing also covers building the result
    CHECK(call.postprocess_s >= t.postprocess_s);
}

TEST_CASE("last call of a refused frame holds only the time until the refusal") {
    Rig rig;
    const std::vector<float> small(3, 1.0F);
    CHECK_THROWS_AS(rig.pipeline->detect(bytes(small), FrameInfo{}, {}), InputError);
    const StageTimes call = rig.pipeline->last_call();
    CHECK(call.preprocess_s > 0);
    CHECK(call.inference_s == 0);
    CHECK(call.postprocess_s == 0);
}

TEST_CASE("results do not alias") {
    Rig rig;
    const std::vector<float> one = frame(1.0F);
    const std::vector<float> two = frame(5.0F);
    const auto first = rig.pipeline->detect(bytes(one), FrameInfo{.frame_id = 1}, {});
    rig.pipeline->detect(bytes(two), FrameInfo{.frame_id = 2}, {});
    CHECK(rd_test::floats_of(first.at(0).maps.at("output")) == doubled(one));
}

TEST_CASE("preprocess runs once per frame") {
    Rig rig;
    const std::vector<float> input = frame();
    rig.pipeline->detect(bytes(input), FrameInfo{}, {});
    rig.pipeline->detect(bytes(input), FrameInfo{}, {});
    CHECK(rig.calls->preprocess == 2);
    CHECK(rig.calls->postprocess == 2);
}

TEST_CASE("the frame buffer holds one frame") {
    Rig rig;
    const std::span<std::byte> buffer = rig.pipeline->frame_buffer();
    CHECK(buffer.size() == TinyModule::values * sizeof(float));
    // the module changes the frame on its way to the network, so the buffer is the library's own
    CHECK(buffer.data() != rig.backend->input_memory().data());
    const std::vector<float> input = frame(2.0F);
    std::memcpy(buffer.data(), input.data(), buffer.size());
    const auto results = rig.pipeline->detect(buffer, FrameInfo{}, {});
    CHECK(rd_test::floats_of(results.at(0).maps.at("output")) == doubled(input));
    CHECK(rig.calls->preprocess == 1);
}

TEST_CASE("a frame written into the frame buffer is not copied when it is the network input") {
    Rig rig(true);
    const std::span<std::byte> buffer = rig.pipeline->frame_buffer();
    CHECK(buffer.data() == rig.backend->input_memory().data());
    CHECK(buffer.size() == TinyModule::values * sizeof(float));
    const std::vector<float> input = frame(2.0F);
    std::memcpy(buffer.data(), input.data(), buffer.size());
    const auto results = rig.pipeline->detect(buffer, FrameInfo{}, {});
    CHECK(rd_test::floats_of(results.at(0).maps.at("output")) == doubled(input));
    CHECK(rig.calls->preprocess == 0);
    // a frame from elsewhere is still copied in
    const std::vector<float> other = frame(4.0F);
    const auto more = rig.pipeline->detect(bytes(other), FrameInfo{}, {});
    CHECK(rd_test::floats_of(more.at(0).maps.at("output")) == doubled(other));
    CHECK(rig.calls->preprocess == 1);
}

TEST_CASE("a bad value in the frame buffer is refused too") {
    Rig rig(true);
    const std::span<std::byte> buffer = rig.pipeline->frame_buffer();
    std::vector<float> bad = frame();
    bad[100] = std::numeric_limits<float>::infinity();
    std::memcpy(buffer.data(), bad.data(), buffer.size());
    CHECK_THROWS_AS(rig.pipeline->detect(buffer, FrameInfo{}, {}), InputError);
    CHECK(rig.backend->runs == 0);
}

TEST_CASE("flush and reset of a single-frame model hold nothing back") {
    Rig rig;
    rig.pipeline->detect(bytes(frame()), FrameInfo{}, {});
    CHECK(rig.pipeline->flush({}).empty());
    rig.pipeline->reset();
    CHECK(rig.pipeline->detect(bytes(frame()), FrameInfo{}, {}).size() == 1);
}

TEST_CASE("a network input that does not fit the module is refused") {
    TempDir dir;
    const std::string message = message_of<BackendError>([&] {
        Pipeline(std::make_unique<TinyModule>(std::make_shared<Calls>()),
                 Bundle::load(rd_test::make_bundle(dir.path())),
                 std::make_unique<FakeBackend>(std::vector<std::size_t>{1, 16, 8, 4}));
    });
    CHECK(contains(message, "[1, 16, 8, 4]"));
    CHECK(contains(message, "[1, 16, 8, 8]"));
}

// ---- the public class, as far as it gets without a GPU

TEST_CASE("foreign bundle refused before the backend") {
    TempDir dir;
    // T-FFTRadNet with its thresholds missing
    rd_test::make_bundle(dir.path(), json{{"preprocessing", {{"in_graph", {"layout", "normalize"}}}}});
    const std::string message = message_of<BundleError>([&] { Detector detector(dir.path()); });
    CHECK(contains(message, "score_threshold"));
}

TEST_CASE("a bundle of an unknown network is refused") {
    TempDir dir;
    rd_test::make_bundle(dir.path(), json{{"network", "SomeNet"}});
    CHECK(contains(message_of<BundleError>([&] { Detector detector(dir.path()); }),
                   "no processing module for network 'SomeNet'"));
}

TEST_CASE("a missing bundle folder is refused") {
    TempDir dir;
    CHECK_THROWS_AS(Detector(dir.path() / "none"), BundleError);
}

TEST_SUITE_END();
