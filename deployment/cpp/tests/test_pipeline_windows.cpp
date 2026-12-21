// The path of frames through a model that takes a window of frames, without
// a GPU: the network is a fake that returns its input, so the map "m" of a
// result holds the number of the frame it came from.
#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/errors.hpp>
#include <radar_detector/logging.hpp>
#include <radar_detector/types.hpp>

#include "fake_backend.hpp"
#include "helpers.hpp"
#include "pipeline.hpp"
#include "tiny_module.hpp"
#include "window_module.hpp"

using namespace radar_detector;
using namespace radar_detector::detail;
using rd_test::contains;
using rd_test::FakeBackend;
using rd_test::json;
using rd_test::message_of;
using rd_test::TempDir;
using rd_test::WindowCalls;
using rd_test::WindowModule;

namespace {

// Windows of 4 frames, a call every 2 frames, every position predicted and
// the two predictions of a frame averaged.
json w4() {
    return {{"window", 4}, {"stride", 2}, {"covers", "all"}, {"combine", "mean"}, {"fill", "none"}};
}

// Collects the library's messages while it lives, so that the warnings of the
// gaps made on purpose do not fill the test output.
struct CapturedLog {
    std::vector<std::pair<LogLevel, std::string>> messages;

    CapturedLog() {
        set_log_function([this](LogLevel level, std::string_view message) {
            messages.emplace_back(level, std::string(message));
        });
    }
    ~CapturedLog() { set_log_function(nullptr); }
    CapturedLog(const CapturedLog&) = delete;
    CapturedLog& operator=(const CapturedLog&) = delete;

    std::vector<std::string> warnings() const {
        std::vector<std::string> out;
        for (const auto& [level, message] : messages) {
            if (level == LogLevel::warning) {
                out.push_back(message);
            }
        }
        return out;
    }
};

Bundle window_bundle(const TempDir& dir, const json& temporal) {
    const json input = {{"shape", {2, 2}}, {"dtype", "float32"}, {"layout", "x,y"}};
    return Bundle::load(rd_test::make_bundle(dir.path(), {{"temporal", temporal}, {"input", input}}));
}

// A pipeline around the window module and a fake backend that returns its
// input.
struct Rig {
    CapturedLog log;
    TempDir dir;
    std::shared_ptr<WindowCalls> calls = std::make_shared<WindowCalls>();
    FakeBackend* backend = nullptr;
    std::unique_ptr<Pipeline> pipeline;

    explicit Rig(const json& temporal = w4(), WindowModule::Settings settings = {}) {
        auto fake = std::make_unique<FakeBackend>(std::vector<std::size_t>{1, 1, 4, 2, 2});
        fake->factor = 1.0F;
        backend = fake.get();
        pipeline = std::make_unique<Pipeline>(std::make_unique<WindowModule>(calls, settings),
                                              window_bundle(dir, temporal), std::move(fake));
    }
};

// Frame k: every value is k.
std::vector<float> frame(std::int64_t k) {
    return std::vector<float>(WindowModule::frame_values, static_cast<float>(k));
}

std::span<const std::byte> bytes(const std::vector<float>& values) {
    return std::as_bytes(std::span<const float>(values));
}

std::vector<std::int64_t> ids(std::int64_t from, std::int64_t to) {
    std::vector<std::int64_t> out(static_cast<std::size_t>(to - from));
    std::iota(out.begin(), out.end(), from);
    return out;
}

void append(std::vector<Result>& to, std::vector<Result> more) {
    for (Result& r : more) {
        to.push_back(std::move(r));
    }
}

// Feeds frames named by `frame_ids`; with_seq numbers them by their id, so
// that a jump in the ids is seen as a gap.
std::vector<Result> feed(Pipeline& pipeline, const std::vector<std::int64_t>& frame_ids,
                         bool with_seq = false) {
    std::vector<Result> out;
    for (const std::int64_t k : frame_ids) {
        FrameInfo info{.frame_id = k};
        if (with_seq) {
            info.seq = k;
        }
        append(out, pipeline.detect(bytes(frame(k)), info, {}));
    }
    return out;
}

std::vector<std::int64_t> frame_ids(const std::vector<Result>& results) {
    std::vector<std::int64_t> out;
    for (const Result& r : results) {
        out.push_back(r.frame_id);
    }
    return out;
}

using IdPartial = std::vector<std::pair<std::int64_t, bool>>;

IdPartial id_and_partial(const std::vector<Result>& results, std::size_t first_n) {
    IdPartial out;
    for (std::size_t i = 0; i < results.size() && i < first_n; ++i) {
        out.emplace_back(results[i].frame_id, results[i].partial);
    }
    return out;
}

// Whether the result's map holds its own frame's number in every cell.
bool holds_own_frame(const Result& r) {
    return rd_test::floats_of(r.maps.at("m")) ==
           std::vector<float>(WindowModule::frame_values, static_cast<float>(r.frame_id));
}

std::int64_t lowest_source(const Result& r) {
    std::int64_t lowest = std::numeric_limits<std::int64_t>::max();
    for (const std::int64_t id : r.source_frame_ids) {
        lowest = std::min(lowest, id);
    }
    return lowest;
}

std::int64_t highest_source(const Result& r) {
    std::int64_t highest = std::numeric_limits<std::int64_t>::min();
    for (const std::int64_t id : r.source_frame_ids) {
        highest = std::max(highest, id);
    }
    return highest;
}

// Frames 0-6 succeed; the call on the window ending at frame 7 fails.
void fail_inference(Rig& rig, bool unexpectedly) {
    feed(*rig.pipeline, ids(0, 7));
    (unexpectedly ? rig.backend->fail_unexpectedly : rig.backend->fail) = true;
    if (unexpectedly) {
        CHECK_THROWS_AS(feed(*rig.pipeline, {7}), std::runtime_error);
    } else {
        CHECK_THROWS_AS(feed(*rig.pipeline, {7}), BackendError);
    }
    rig.backend->fail = rig.backend->fail_unexpectedly = false;
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("each result holds its own frame") {
    Rig rig;
    std::vector<Result> results = feed(*rig.pipeline, ids(0, 10));
    append(results, rig.pipeline->flush({}));
    CHECK(frame_ids(results) == ids(0, 10));
    for (const Result& r : results) {
        CAPTURE(r.frame_id);
        CHECK(holds_own_frame(r));
    }
}

TEST_CASE("incomplete window returns nothing") {
    Rig rig;
    for (std::int64_t k = 0; k < 3; ++k) {
        CHECK(rig.pipeline->detect(bytes(frame(k)), FrameInfo{.frame_id = k}, {}).empty());
    }
    CHECK(rig.pipeline->flush({}).empty());
    CHECK(rig.backend->runs == 0);
}

TEST_CASE("short recording does not leak") {
    Rig rig;
    feed(*rig.pipeline, ids(0, 3));
    rig.pipeline->flush({});
    std::vector<Result> results = feed(*rig.pipeline, ids(100, 104));
    append(results, rig.pipeline->flush({}));
    REQUIRE_FALSE(results.empty());
    for (const Result& r : results) {
        CHECK(r.frame_id >= 100);
        CHECK(holds_own_frame(r));
    }
}

TEST_CASE("result fields") {
    Rig rig;
    const std::vector<Result> results = feed(*rig.pipeline, ids(0, 10));
    const Result* found = nullptr;
    for (const Result& r : results) {
        if (r.frame_id == 2) {
            found = &r;
        }
    }
    REQUIRE(found != nullptr);
    CHECK(found->source_frame_ids == ids(0, 6));
    CHECK(found->n_predictions == 2);
    CHECK(found->delay_frames == 3);
    CHECK_FALSE(found->partial);
}

TEST_CASE("a result carries the timestamp of the frame it describes") {
    Rig rig;
    std::vector<Result> results;
    for (std::int64_t k = 0; k < 10; ++k) {
        const FrameInfo info{.frame_id = k, .timestamp_s = 0.5 * static_cast<double>(k)};
        append(results, rig.pipeline->detect(bytes(frame(k)), info, {}));
    }
    append(results, rig.pipeline->flush({}));
    REQUIRE(results.size() == 10);
    for (const Result& r : results) {
        CHECK(r.timestamp_s == 0.5 * static_cast<double>(r.frame_id));
    }
}

TEST_CASE("gap flushes partial and restarts") {
    Rig rig;
    feed(*rig.pipeline, ids(0, 6), true);
    const std::vector<Result> after_gap = feed(*rig.pipeline, {20}, true);
    CHECK(id_and_partial(after_gap, 99) == IdPartial{{4, true}, {5, true}});
    const std::vector<Result> results = feed(*rig.pipeline, ids(21, 26), true);
    REQUIRE_FALSE(results.empty());
    for (const Result& r : results) {
        CHECK(lowest_source(r) >= 20);
        CHECK(holds_own_frame(r));
    }
}

TEST_CASE("flush at the end is not partial") {
    Rig rig;
    feed(*rig.pipeline, ids(0, 6));
    CHECK(id_and_partial(rig.pipeline->flush({}), 99) == IdPartial{{4, false}, {5, false}});
}

TEST_CASE("gap in a window is logged") {
    // timestamps in milliseconds look like a gap at every frame, so the window never fills
    json temporal = w4();
    temporal["frame_period_s"] = 0.1;
    Rig rig(temporal);
    for (std::int64_t k = 0; k < 4; ++k) {
        const FrameInfo info{.frame_id = k, .timestamp_s = 100.0 * static_cast<double>(k)};
        CHECK(rig.pipeline->detect(bytes(frame(k)), info, {}).empty());
    }
    const std::vector<std::string> warnings = rig.log.warnings();
    REQUIRE(warnings.size() == 3);
    CHECK(contains(warnings[0], "frame 1 "));
    CHECK(contains(warnings[0], "timestamp 100"));
    CHECK(contains(warnings[0], "window of 4 frames"));
}

TEST_CASE("gap between single frames is not logged") {
    Rig rig(json(nullptr));  // no temporal block: one frame per call
    std::vector<Result> results;
    append(results, rig.pipeline->detect(bytes(frame(0)), FrameInfo{.frame_id = 0, .seq = 0}, {}));
    append(results, rig.pipeline->detect(bytes(frame(1)), FrameInfo{.frame_id = 1, .seq = 5}, {}));
    CHECK(frame_ids(results) == ids(0, 2));
    CHECK_FALSE(results.at(1).partial);
    CHECK(rig.log.messages.empty());
}

TEST_CASE("reset drops pending") {
    Rig rig;
    feed(*rig.pipeline, ids(0, 6));
    rig.pipeline->reset();
    CHECK(rig.pipeline->flush({}).empty());
}

TEST_CASE("last call without inference") {
    Rig rig;
    rig.pipeline->detect(bytes(frame(0)), FrameInfo{}, {});
    CHECK(rig.pipeline->last_call().inference_s == 0);
    CHECK(rig.pipeline->last_call().postprocess_s == 0);
    CHECK(rig.pipeline->last_call().preprocess_s > 0);
}

TEST_CASE("last call with inference") {
    Rig rig;
    const std::vector<Result> results = feed(*rig.pipeline, ids(0, 4));
    CHECK(rig.pipeline->last_call().inference_s > 0);
    CHECK(rig.pipeline->last_call().postprocess_s > 0);
    REQUIRE_FALSE(results.empty());
    CHECK(results[0].stage_times.inference_s == rig.pipeline->last_call().inference_s);
    CHECK(results[0].stage_times.preprocess_s == rig.pipeline->last_call().preprocess_s);
}

TEST_CASE("preprocess runs once per frame with windows too") {
    Rig rig;
    feed(*rig.pipeline, ids(0, 10));
    CHECK(rig.calls->preprocess == 10);
    CHECK(rig.backend->runs == 4);
}

TEST_CASE("non-finite output of a window refused") {
    Rig rig;
    rig.backend->poison = true;
    const std::string message =
        message_of<BackendError>([&] { feed(*rig.pipeline, ids(0, 4)); });
    CHECK(contains(message, "non-finite"));
    CHECK(contains(message, "frame 3"));
}

TEST_CASE("map combine on detection module refused") {
    const std::string message = message_of<BundleError>(
        [] { Rig rig(w4(), WindowModule::Settings{.kind = OutputKind::detections}); });
    CHECK(contains(message, "mean"));
}

TEST_CASE("window model needs window axis") {
    const std::string message = message_of<BundleError>(
        [] { Rig rig(w4(), WindowModule::Settings{.window_axis = std::nullopt}); });
    CHECK(contains(message, "window 4"));
}

TEST_CASE("a window that is not the network input's is refused") {
    // axis 1 of the network input (1, 1, 4, 2, 2) holds 1 frame, not 4
    const std::string message =
        message_of<BundleError>([] { Rig rig(w4(), WindowModule::Settings{.window_axis = 1}); });
    CHECK(contains(message, "window 4"));
    CHECK(contains(message, "[1, 1, 4, 2, 2]"));
}

TEST_CASE("flush ends with reset") {
    Rig rig;
    feed(*rig.pipeline, ids(0, 10));
    rig.pipeline->flush({});
    CHECK(rig.pipeline->flush({}).empty());
    CHECK(feed(*rig.pipeline, ids(100, 103)).empty());
}

TEST_CASE("rejected frame breaks the window") {
    Rig rig;
    std::vector<Result> results = feed(*rig.pipeline, ids(0, 6));
    std::vector<float> bad = frame(6);
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(rig.pipeline->detect(bytes(bad), FrameInfo{.frame_id = 6}, {}), InputError);
    const std::vector<Result> after = feed(*rig.pipeline, ids(7, 11));
    CHECK(id_and_partial(after, 2) == IdPartial{{4, true}, {5, true}});
    REQUIRE(after.size() > 2);
    append(results, after);
    for (const Result& r : results) {
        CAPTURE(r.frame_id);
        // no window joins frames from both sides of the refused frame
        CHECK((highest_source(r) <= 5 || lowest_source(r) >= 7));
        // and every result still describes its own frame
        CHECK(holds_own_frame(r));
    }
}

TEST_CASE("a frame of the wrong size breaks the window too") {
    Rig rig;
    feed(*rig.pipeline, ids(0, 6));
    const std::vector<float> small(3, 1.0F);
    CHECK_THROWS_AS(rig.pipeline->detect(bytes(small), FrameInfo{.frame_id = 6}, {}), InputError);
    const std::vector<Result> after = feed(*rig.pipeline, ids(7, 11));
    CHECK(id_and_partial(after, 2) == IdPartial{{4, true}, {5, true}});
}

TEST_CASE("failed inference breaks the window and leaves the pipeline usable") {
    for (const bool unexpectedly : {false, true}) {
        CAPTURE(unexpectedly);
        Rig rig;
        fail_inference(rig, unexpectedly);
        const std::vector<Result> after = feed(*rig.pipeline, ids(8, 14));
        CHECK(id_and_partial(after, 2) == IdPartial{{4, true}, {5, true}});
        REQUIRE(after.size() > 2);
        for (std::size_t i = 0; i < after.size(); ++i) {
            if (i >= 2) {
                CHECK(lowest_source(after[i]) >= 8);
            }
            CHECK(holds_own_frame(after[i]));
        }
    }
}

TEST_CASE("flush after failed inference is partial") {
    for (const bool unexpectedly : {false, true}) {
        CAPTURE(unexpectedly);
        Rig rig;
        fail_inference(rig, unexpectedly);
        CHECK(id_and_partial(rig.pipeline->flush({}), 99) == IdPartial{{4, true}, {5, true}});
        // the flush ended the broken stream: a new recording starts clean
        std::vector<Result> next = feed(*rig.pipeline, ids(50, 56));
        append(next, rig.pipeline->flush({}));
        CHECK(frame_ids(next) == ids(50, 56));
        for (const Result& r : next) {
            CHECK_FALSE(r.partial);
        }
    }
}

TEST_CASE("unexpected preprocessing error keeps frames and results together") {
    Rig rig;
    feed(*rig.pipeline, ids(0, 5));
    rig.calls->fail_preprocess = true;
    CHECK_THROWS_AS(feed(*rig.pipeline, {5}), std::runtime_error);
    rig.calls->fail_preprocess = false;
    std::vector<Result> results = feed(*rig.pipeline, ids(6, 14));
    append(results, rig.pipeline->flush({}));
    std::vector<std::int64_t> later;
    for (const Result& r : results) {
        CHECK(holds_own_frame(r));
        if (r.frame_id >= 6) {
            later.push_back(r.frame_id);
        }
    }
    CHECK(later == ids(6, 14));
}

TEST_CASE("last call of a failed window holds only the time until the failure") {
    Rig rig;
    fail_inference(rig, false);
    const StageTimes call = rig.pipeline->last_call();
    CHECK(call.preprocess_s > 0);
    CHECK(call.inference_s == 0);
    CHECK(call.postprocess_s == 0);
}

TEST_CASE("the frame buffer of a window model is the library's own") {
    Rig rig;
    const std::span<std::byte> buffer = rig.pipeline->frame_buffer();
    CHECK(buffer.size() == WindowModule::frame_values * sizeof(float));
    CHECK(buffer.data() != rig.backend->input_memory().data());
    std::vector<Result> results;
    for (std::int64_t k = 0; k < 6; ++k) {
        const std::vector<float> values = frame(k);
        std::memcpy(buffer.data(), values.data(), buffer.size());
        append(results, rig.pipeline->detect(buffer, FrameInfo{.frame_id = k}, {}));
    }
    append(results, rig.pipeline->flush({}));
    CHECK(frame_ids(results) == ids(0, 6));
    for (const Result& r : results) {
        CHECK(holds_own_frame(r));
    }
}

TEST_CASE("a module that post-processes each window position gives each frame when its window is full") {
    const json stream = {{"window", 4}, {"stride", 1}, {"covers", {3}}, {"fill", "none"}};
    Rig rig(stream, WindowModule::Settings{.kind = OutputKind::detections});
    std::vector<Result> results = feed(*rig.pipeline, ids(0, 8));
    CHECK(frame_ids(results) == ids(3, 8));
    for (const Result& r : results) {
        CAPTURE(r.frame_id);
        CHECK(holds_own_frame(r));
        CHECK(r.delay_frames == 0);
        CHECK(r.n_predictions == 1);
        CHECK_FALSE(r.partial);
        CHECK(r.source_frame_ids == ids(r.frame_id - 3, r.frame_id + 1));
    }
    CHECK(rig.pipeline->flush({}).empty());
}

TEST_CASE("warm-up runs as many frames as the asked number of inference calls needs") {
    TemporalContract windows;
    windows.window = 4;
    windows.stride = 2;
    windows.covers = {0, 1, 2, 3};
    windows.combine = "mean";
    CHECK(warmup_frame_count(windows, 2) == 6);  // the first call ends on frame 3, the second on 5
    CHECK(warmup_frame_count(windows, 1) == 4);
    CHECK(warmup_frame_count(windows, 0) == 0);
    CHECK(warmup_frame_count(TemporalContract{}, 10) == 10);
    CHECK(warmup_frame_count(TemporalContract{}, 0) == 0);
}

TEST_SUITE_END();
