#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "frame_reader.hpp"
#include "helpers.hpp"
#include "npy.hpp"

using rd_test::contains;
using rd_test::json;
using rd_test::message_of;
using rd_test::TempDir;
using rd_tools::FrameReader;
using rd_tools::ReadFrame;
using rd_tools::Recording;

namespace {

// Frame k is the float32 pair (k, k + 0.5) in <folder>/<name>_<k>.npy.
Recording recording_of(const std::filesystem::path& folder, const std::string& name, int frames) {
    Recording recording{name, {}};
    for (int k = 0; k < frames; ++k) {
        const auto path = folder / (name + "_" + std::to_string(k) + ".npy");
        const auto value = static_cast<float>(k);
        rd_tools::npy::save<float>(path, {2}, std::vector<float>{value, value + 0.5F});
        recording.frames.push_back({path, 100 + k, k});
    }
    return recording;
}

std::filesystem::path write_list(const std::filesystem::path& folder,
                                 const std::vector<Recording>& recordings) {
    json listed = {{"limit", nullptr}, {"recordings", json::array()}};
    for (const Recording& recording : recordings) {
        json frames = json::array();
        for (const auto& frame : recording.frames) {
            frames.push_back({{"path", frame.path.string()},
                              {"frame_id", frame.frame_id},
                              {"seq", frame.seq ? json(*frame.seq) : json(nullptr)}});
        }
        listed["recordings"].push_back({{"name", recording.name}, {"frames", frames}});
    }
    const auto path = folder / "frames.json";
    rd_test::write_bytes(path, listed.dump());
    return path;
}

std::vector<float> values_of(const ReadFrame& frame) {
    const auto values = frame.array.as<float>();
    return {values.begin(), values.end()};
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("the frame list gives the recordings and frames in order") {
    TempDir dir;
    std::vector<Recording> written = {recording_of(dir.path(), "first", 3),
                                      recording_of(dir.path(), "second", 4)};
    written[1].frames[2].seq.reset();
    const auto listed = rd_tools::load_frame_list(write_list(dir.path(), written));
    REQUIRE(listed.size() == 2);
    CHECK(listed[0].name == "first");
    CHECK(listed[1].name == "second");
    REQUIRE(listed[0].frames.size() == 3);
    REQUIRE(listed[1].frames.size() == 4);
    CHECK(listed[0].frames[1].path == written[0].frames[1].path);
    CHECK(listed[0].frames[1].frame_id == 101);
    CHECK(listed[0].frames[1].seq == 1);
    CHECK_FALSE(listed[1].frames[2].seq.has_value());
}

TEST_CASE("a limit keeps the first frames over all recordings together") {
    TempDir dir;
    const auto file = write_list(dir.path(), {recording_of(dir.path(), "first", 3),
                                              recording_of(dir.path(), "second", 4)});
    const auto five = rd_tools::load_frame_list(file, 5);
    REQUIRE(five.size() == 2);
    CHECK(five[0].frames.size() == 3);
    CHECK(five[1].frames.size() == 2);
    // a recording the limit does not reach is left out
    const auto two = rd_tools::load_frame_list(file, 2);
    REQUIRE(two.size() == 1);
    CHECK(two[0].frames.size() == 2);
}

TEST_CASE("a missing or damaged frame list is named") {
    TempDir dir;
    CHECK(contains(message_of<std::runtime_error>(
                       [&] { rd_tools::load_frame_list(dir.path() / "frames.json"); }),
                   "frames.json"));
    rd_test::write_bytes(dir.path() / "frames.json", "{\"recordings\": 3}");
    CHECK(contains(message_of<std::runtime_error>(
                       [&] { rd_tools::load_frame_list(dir.path() / "frames.json"); }),
                   "frames.json"));
}

TEST_CASE("the reader returns the frames in order") {
    TempDir dir;
    const Recording recording = recording_of(dir.path(), "r", 7);
    for (const std::size_t read_ahead : {std::size_t{0}, std::size_t{2}}) {
        CAPTURE(read_ahead);
        FrameReader reader(recording, read_ahead);
        for (std::size_t k = 0; k < 7; ++k) {
            const std::optional<ReadFrame> frame = reader.next();
            REQUIRE(frame.has_value());
            CHECK(frame->index == k);
            const auto value = static_cast<float>(k);
            CHECK(values_of(*frame) == std::vector<float>{value, value + 0.5F});
            CHECK(frame->read_s > 0);
            CHECK(frame->wait_s >= 0);
            if (read_ahead == 0) {
                // read in line: the caller waited for the whole read
                CHECK(frame->wait_s == frame->read_s);
            }
        }
        CHECK_FALSE(reader.next().has_value());
        CHECK_FALSE(reader.next().has_value());
    }
}

TEST_CASE("an unreadable file ends the run with an error naming the file") {
    TempDir dir;
    const Recording recording = recording_of(dir.path(), "r", 5);
    std::filesystem::remove(recording.frames[3].path);
    for (const std::size_t read_ahead : {std::size_t{0}, std::size_t{2}}) {
        CAPTURE(read_ahead);
        FrameReader reader(recording, read_ahead);
        // the frames before it still arrive
        for (std::size_t k = 0; k < 3; ++k) {
            REQUIRE(reader.next().has_value());
        }
        const std::string message = message_of<std::runtime_error>([&] { reader.next(); });
        CHECK(contains(message, "r_3.npy"));
    }
}

TEST_CASE("a reader given up early stops") {
    TempDir dir;
    const Recording recording = recording_of(dir.path(), "r", 50);
    {
        FrameReader reader(recording, 2);
        REQUIRE(reader.next().has_value());
    }
    // reaching this line means the reading thread ended while frames were left
    CHECK(true);
}

TEST_CASE("an empty recording gives no frame") {
    const Recording recording{"empty", {}};
    for (const std::size_t read_ahead : {std::size_t{0}, std::size_t{2}}) {
        FrameReader reader(recording, read_ahead);
        CHECK_FALSE(reader.next().has_value());
    }
}

TEST_SUITE_END();
