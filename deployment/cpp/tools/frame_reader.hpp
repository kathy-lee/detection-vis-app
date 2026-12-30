#pragma once

// The frames a tool plays: the frame list the Python side writes
// (uv run python -m tools.cpp.frame_list <bundle>), and a reader that reads
// the next frames from disk while the current one is processed, as a sensor
// delivers frames independently of the processing.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "npy.hpp"

namespace rd_tools {

struct FrameEntry {
    std::filesystem::path path;
    std::int64_t frame_id = 0;
    std::optional<std::int64_t> seq = std::nullopt;  // the frame's number in its recording
};

struct Recording {
    std::string name;
    std::vector<FrameEntry> frames;
};

// The recordings of a frame list, in order. With a limit: the first `limit`
// frames over all recordings together; a recording it does not reach is left
// out. Throws std::runtime_error naming the file if it cannot be read or is
// not a frame list.
std::vector<Recording> load_frame_list(const std::filesystem::path& file,
                                       std::optional<std::size_t> limit = std::nullopt);

struct ReadFrame {
    std::size_t index = 0;  // position in the recording
    npy::Array array;       // the frame as stored
    double read_s = 0.0;    // the time the disk read took
    double wait_s = 0.0;    // the time the caller waited for the frame
};

// Hands out the frames of one recording in order. With read_ahead > 0 one
// thread keeps up to that many frames read ahead, so a frame's wait is short
// when its read overlapped the processing of the frame before; with 0 the
// frame is read in the caller's thread and the wait is the read.
class FrameReader {
public:
    // `recording` must outlive the reader.
    FrameReader(const Recording& recording, std::size_t read_ahead);
    ~FrameReader();
    FrameReader(const FrameReader&) = delete;
    FrameReader& operator=(const FrameReader&) = delete;

    // The next frame, or nothing at the end. A file that cannot be read
    // throws std::runtime_error naming it, at that frame's position.
    std::optional<ReadFrame> next();

private:
    struct Item {
        std::optional<ReadFrame> frame;
        std::exception_ptr error;
    };

    ReadFrame read(std::size_t index) const;
    void read_all();

    const Recording& recording_;
    std::size_t read_ahead_;
    std::size_t next_index_ = 0;
    bool finished_ = false;

    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Item> ready_;  // an item with neither frame nor error marks the end
    bool stop_ = false;
    std::thread thread_;
};

}  // namespace rd_tools
