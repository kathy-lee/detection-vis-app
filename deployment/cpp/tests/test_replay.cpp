#include <doctest/doctest.h>

#include <sys/wait.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <radar_detector/types.hpp>

#include "frame_reader.hpp"
#include "helpers.hpp"
#include "replay_loop.hpp"
#include "replay_options.hpp"

using radar_detector::Detection;
using radar_detector::FrameInfo;
using radar_detector::Result;
using radar_detector::StageTimes;
using rd_test::contains;
using rd_test::json;
using rd_test::message_of;
using rd_tools::parse_replay_options;
using rd_tools::Recording;
using rd_tools::replay_rate;
using rd_tools::ReplayDetector;
using rd_tools::ReplayFrame;
using rd_tools::ReplayHooks;
using rd_tools::run_replay;
using rd_tools::select_recording;

namespace {

// A clock that only moves when something sleeps or works; `tick` makes every
// reading a little later than the one before, as on a real clock.
struct FakeClock {
    double now = 100.0;
    double tick = 0.0;
    std::vector<double> sleeps;
    std::vector<std::string> lines;

    ReplayHooks hooks() {
        return {.clock =
                    [this] {
                        now += tick;
                        return now;
                    },
                .sleep =
                    [this](double seconds) {
                        sleeps.push_back(seconds);
                        now += seconds;
                    },
                .out = [this](const std::string& line) { lines.push_back(line); }};
    }
};

const StageTimes stage_times{.preprocess_s = 0.005, .inference_s = 0.02, .postprocess_s = 0.005};

// One result per frame, for the frame passed in; each call takes `seconds` of
// the fake clock's time.
ReplayDetector fake_detector(FakeClock& clock, double seconds = 0.03) {
    return {.detect =
                [&clock, seconds](std::span<const std::byte>, const FrameInfo& info) {
                    clock.now += seconds;
                    Result result;
                    result.frame_id = info.frame_id;
                    result.timestamp_s = info.timestamp_s;
                    result.detections = {Detection{.score = 0.9,
                                                   .class_id = 0,
                                                   .range_m = 20.0,
                                                   .azimuth_deg = 1.5,
                                                   .x_m = 0.5,
                                                   .y_m = 20.0}};
                    result.stage_times = stage_times;
                    return std::vector<Result>{result};
                },
            .last_call = [] { return stage_times; },
            .flush = [] { return std::vector<Result>{}; }};
}

// Returns nothing until frame 15, which completes frame 12 (3 frames late);
// flush returns frame 13, marked partial.
ReplayDetector window_detector(FakeClock& clock) {
    return {.detect =
                [&clock](std::span<const std::byte>, const FrameInfo& info) {
                    clock.now += 0.03;
                    if (info.frame_id != 15) {
                        return std::vector<Result>{};
                    }
                    Result result;
                    result.frame_id = 12;
                    result.detections = {Detection{.score = 0.8,
                                                   .class_id = 2,
                                                   .range_m = 7.0,
                                                   .azimuth_deg = -3.0,
                                                   .x_m = -0.4,
                                                   .y_m = 7.0}};
                    result.delay_frames = 3;
                    result.n_predictions = 2;
                    return std::vector<Result>{result};
                },
            .last_call = [] { return stage_times; },
            .flush =
                [] {
                    Result result;
                    result.frame_id = 13;
                    result.delay_frames = 2;
                    result.partial = true;
                    return std::vector<Result>{result};
                }};
}

// Hands out frames first, first + 1, ... ; each took 2 ms to read and, unless
// `wait_s` says otherwise, as long to wait for.
rd_tools::FrameSource frames(int count, std::int64_t first = 0, double wait_s = 0.002) {
    return [=, next = 0]() mutable -> std::optional<ReplayFrame> {
        if (next >= count) {
            return std::nullopt;
        }
        ReplayFrame frame;
        frame.frame_id = first + next++;
        frame.data = std::vector<std::byte>(4);
        frame.read_s = 0.002;
        frame.wait_s = wait_s;
        return frame;
    };
}

std::vector<json> lines_of(const std::ostringstream& log) {
    std::vector<json> records;
    std::istringstream in(log.str());
    for (std::string line; std::getline(in, line);) {
        records.push_back(json::parse(line));
    }
    return records;
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("replay paces the frames") {
    FakeClock clock;
    run_replay(fake_detector(clock), frames(3), 10.0, nullptr, clock.hooks());
    // frame k may start at start + k / 10; each frame took 30 ms, so the waits are 70 ms
    REQUIRE(clock.sleeps.size() == 2);
    CHECK(clock.sleeps[0] == doctest::Approx(0.07));
    CHECK(clock.sleeps[1] == doctest::Approx(0.07));
}

TEST_CASE("replay marks late frames and skips none") {
    FakeClock clock;
    std::ostringstream log;
    run_replay(fake_detector(clock, 0.15), frames(3), 10.0, &log, clock.hooks());
    const std::vector<json> records = lines_of(log);
    REQUIRE(records.size() == 3);
    for (int k = 0; k < 3; ++k) {
        CHECK(records[k]["frame_id"] == k);
        CHECK(records[k]["late"] == (k > 0));
    }
    CHECK(clock.sleeps.empty());
    CHECK(contains(clock.lines[1], "LATE"));
    CHECK(clock.lines.back() == "3 frames in, 3 results out, 2 frames late");
}

TEST_CASE("replay does not count the first frame's read as late") {
    FakeClock clock;
    clock.tick = 1e-6;
    // each file read takes 10 ms before the frame reaches the loop
    const rd_tools::FrameSource plain = frames(3);
    const rd_tools::FrameSource reading = [&] {
        clock.now += 0.01;
        return plain();
    };
    const std::vector<json> records = run_replay(fake_detector(clock), reading, 5.0, nullptr, clock.hooks());
    REQUIRE(records.size() == 3);
    for (const json& record : records) {
        CHECK(record["late"] == false);
    }
    CHECK(records[0]["timestamp"].get<double>() < 1e-5);
}

TEST_CASE("replay at full speed never sleeps") {
    FakeClock clock;
    run_replay(fake_detector(clock), frames(3), std::nullopt, nullptr, clock.hooks());
    CHECK(clock.sleeps.empty());
}

TEST_CASE("replay logs one record per result") {
    FakeClock clock;
    std::ostringstream log;
    const std::vector<json> returned =
        run_replay(fake_detector(clock), frames(1), std::nullopt, &log, clock.hooks());
    const std::vector<json> records = lines_of(log);
    REQUIRE(records.size() == 1);
    const json& record = records[0];
    CHECK(record == returned[0]);
    CHECK(record["read_ms"].get<double>() == doctest::Approx(2.0));
    CHECK(record["inference_ms"].get<double>() == doctest::Approx(20.0));
    CHECK(record["total_ms"].get<double>() == doctest::Approx(2.0 + 5.0 + 20.0 + 5.0));
    CHECK(record["input_frame_id"] == 0);
    CHECK(record["flushed"] == false);
    CHECK(record["partial"] == false);
    CHECK(record["n_predictions"] == 1);
    REQUIRE(record["detections"].size() == 1);
    CHECK(record["detections"][0] == json{{"score", 0.9},
                                          {"class_id", 0},
                                          {"range_m", 20.0},
                                          {"azimuth_deg", 1.5},
                                          {"x_m", 0.5},
                                          {"y_m", 20.0}});
    CHECK_FALSE(record.contains("maps"));
    CHECK(contains(clock.lines[0], "r=20.0m az=1.5° s=0.90"));
    CHECK(contains(clock.lines[0], "1 det"));
    CHECK(contains(clock.lines[0], "pre 5.0 inf 20.0 post 5.0 total 32.0 ms"));
}

TEST_CASE("replay names the described frame and its delay") {
    FakeClock clock;
    std::ostringstream log;
    run_replay(window_detector(clock), frames(4, 12), std::nullopt, &log, clock.hooks());
    REQUIRE(clock.lines.size() == 3);
    CHECK(clock.lines[0].starts_with("frame 12 (delay 3)"));
    CHECK(contains(clock.lines[0], "r=7.0m"));
    CHECK(clock.lines[1].starts_with("frame 13 (delay 2, flushed, partial)"));
    CHECK(clock.lines[2] == "4 frames in, 2 results out, 0 frames late");

    const std::vector<json> records = lines_of(log);
    REQUIRE(records.size() == 2);
    CHECK(records[0]["frame_id"] == 12);
    CHECK(records[0]["delay_frames"] == 3);
    CHECK(records[0]["flushed"] == false);
    CHECK(records[0]["n_predictions"] == 2);
    CHECK(records[0]["input_frame_id"] == 15);
    CHECK(records[0]["timestamp"].is_null());
    CHECK(records[1]["frame_id"] == 13);
    CHECK(records[1]["delay_frames"] == 2);
    CHECK(records[1]["flushed"] == true);
    CHECK(records[1]["partial"] == true);
    // a flushed result came from no call, so it has no call's times
    CHECK_FALSE(records[1].contains("total_ms"));
    CHECK_FALSE(records[1].contains("input_frame_id"));
}

TEST_CASE("replay counts the wait, not the read, when frames are read ahead") {
    FakeClock clock;
    const std::vector<json> records =
        run_replay(fake_detector(clock), frames(1, 0, 0.0005), std::nullopt, nullptr, clock.hooks());
    REQUIRE(records.size() == 1);
    CHECK(records[0]["wait_ms"].get<double>() == doctest::Approx(0.5));
    CHECK(records[0]["read_ms"].get<double>() == doctest::Approx(2.0));
    CHECK(records[0]["total_ms"].get<double>() == doctest::Approx(0.5 + 5.0 + 20.0 + 5.0));
}

TEST_CASE("replay hands each frame's identifier, counter and time to the detector") {
    FakeClock clock;
    std::vector<FrameInfo> seen;
    ReplayDetector detector = fake_detector(clock);
    detector.detect = [&](std::span<const std::byte> frame, const FrameInfo& info) {
        CHECK(frame.size() == 4);
        seen.push_back(info);
        clock.now += 0.03;
        return std::vector<Result>{};
    };
    const rd_tools::FrameSource plain = frames(2, 40);
    const rd_tools::FrameSource counted = [&]() {
        std::optional<ReplayFrame> frame = plain();
        if (frame) {
            frame->seq = frame->frame_id - 40;
        }
        return frame;
    };
    run_replay(detector, counted, 10.0, nullptr, clock.hooks());
    REQUIRE(seen.size() == 2);
    CHECK(seen[0].frame_id == 40);
    CHECK(seen[0].seq == 0);
    CHECK(seen[0].timestamp_s.value() == doctest::Approx(0.0));
    CHECK(seen[1].frame_id == 41);
    CHECK(seen[1].seq == 1);
    CHECK(seen[1].timestamp_s.value() == doctest::Approx(0.1));
}

TEST_CASE("replay reads its options") {
    const auto plain = parse_replay_options({"some/bundle", "--frames", "f.json"});
    CHECK(plain.bundle == "some/bundle");
    CHECK(plain.frames == "f.json");
    CHECK_FALSE(plain.recording.has_value());
    CHECK_FALSE(plain.fps.has_value());
    CHECK_FALSE(plain.max_speed);
    CHECK(plain.precision == "fp32");
    CHECK(plain.read_ahead == 2);
    CHECK_FALSE(plain.log.has_value());
    CHECK_FALSE(plain.limit.has_value());

    const auto full = parse_replay_options({"--frames", "f.json", "--recording", "night", "--fps", "12.5",
                                            "--precision", "fp16", "--read-ahead", "0", "--log", "r.jsonl",
                                            "--limit", "50", "b"});
    CHECK(full.bundle == "b");
    CHECK(full.recording == "night");
    CHECK(full.fps == 12.5);
    CHECK(full.precision == "fp16");
    CHECK(full.read_ahead == 0);
    CHECK(full.log == "r.jsonl");
    CHECK(full.limit == 50);

    CHECK(parse_replay_options({"b", "--frames", "f", "--max-speed"}).max_speed);
}

TEST_CASE("replay refuses a wrong command line") {
    const auto refusal = [](const std::vector<std::string>& arguments) {
        return message_of<std::invalid_argument>([&] { parse_replay_options(arguments); });
    };
    CHECK(contains(refusal({"--frames", "f"}), "bundle folder is missing"));
    CHECK(contains(refusal({"b"}), "--frames"));
    CHECK(contains(refusal({"b", "--frames", "f", "--fast"}), "--fast"));
    CHECK(contains(refusal({"b", "--frames", "f", "--fps", "quick"}), "'quick'"));
    CHECK(contains(refusal({"b", "--frames", "f", "--fps", "0"}), "--fps"));
    CHECK(contains(refusal({"b", "--frames", "f", "--fps", "-5"}), "--fps"));
    CHECK(contains(refusal({"b", "--frames", "f", "--fps", "5", "--max-speed"}), "not both"));
    CHECK(contains(refusal({"b", "--frames", "f", "--limit", "0"}), "--limit"));
    CHECK(contains(refusal({"b", "--frames", "f", "--log"}), "--log needs a value"));
    CHECK(contains(refusal({"a", "b", "--frames", "f"}), "more than one bundle"));
}

TEST_CASE("the replay rate comes from the command line, else from the bundle") {
    const auto with = [](const std::vector<std::string>& more) {
        std::vector<std::string> arguments = {"b", "--frames", "f"};
        arguments.insert(arguments.end(), more.begin(), more.end());
        return parse_replay_options(arguments);
    };
    CHECK(replay_rate(with({"--fps", "12"}), 0.05).value() == doctest::Approx(12.0));
    CHECK(replay_rate(with({"--fps", "12"}), std::nullopt).value() == doctest::Approx(12.0));
    // a frame every 50 ms is 20 frames per second
    CHECK(replay_rate(with({}), 0.05).value() == doctest::Approx(20.0));
    CHECK_FALSE(replay_rate(with({"--max-speed"}), 0.05).has_value());
    CHECK_FALSE(replay_rate(with({"--max-speed"}), std::nullopt).has_value());

    const std::string refused =
        message_of<std::invalid_argument>([&] { replay_rate(with({}), std::nullopt); });
    CHECK(contains(refused, "--fps"));
    CHECK(contains(refused, "--max-speed"));
}

// Loading a model can mean building its engine, which takes about a minute,
// so a command line that cannot work must be refused before that.
TEST_CASE("the replay program asks for the rate before it loads the model") {
    rd_test::TempDir dir;
    const std::filesystem::path bundle = dir.path() / "bundle";
    std::filesystem::create_directories(bundle);
    rd_test::make_bundle(bundle);  // a single-frame bundle: no frame period
    const std::filesystem::path frames = dir.path() / "frames.json";
    rd_test::write_bytes(frames, R"({"recordings": [{"name": "day", "frames": [)"
                                 R"({"path": "d0.npy", "frame_id": 0, "seq": 0}]}]})");
    const std::filesystem::path said = dir.path() / "said.txt";

    const std::string command = std::string("\"") + RD_REPLAY_PROGRAM + "\" \"" + bundle.string() +
                                "\" --frames \"" + frames.string() + "\" > \"" + said.string() +
                                "\" 2>&1";
    const int status = std::system(command.c_str());
    std::ifstream in(said);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    CAPTURE(text);

    REQUIRE(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 2);
    CHECK(contains(text, "--fps"));
    CHECK_FALSE(std::filesystem::exists(bundle / "engine_cache"));
}

TEST_CASE("replay plays the first recording unless one is named") {
    const std::vector<Recording> recordings = {{"day", {{"d0.npy", 0, 0}}},
                                               {"night", {{"n0.npy", 0, 0}, {"n1.npy", 1, 1}}}};
    CHECK(select_recording(recordings, std::nullopt).name == "day");
    CHECK(select_recording(recordings, "night").frames.size() == 2);

    const std::string unknown =
        message_of<std::invalid_argument>([&] { select_recording(recordings, "dusk"); });
    CHECK(contains(unknown, "'dusk'"));
    CHECK(contains(unknown, "day, night"));
    CHECK(contains(message_of<std::invalid_argument>([&] { select_recording({}, std::nullopt); }),
                   "no recording"));
}

TEST_SUITE_END();
