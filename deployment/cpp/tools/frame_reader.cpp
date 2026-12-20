#include "frame_reader.hpp"

#include <chrono>
#include <fstream>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

namespace rd_tools {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace

std::vector<Recording> load_frame_list(const std::filesystem::path& file,
                                       std::optional<std::size_t> limit) {
    std::ifstream in(file);
    if (!in) {
        throw std::runtime_error(file.string() + ": the frame list cannot be opened");
    }
    std::vector<Recording> recordings;
    try {
        const nlohmann::json listed = nlohmann::json::parse(in);
        std::size_t left = limit.value_or(0);
        for (const auto& entry : listed.at("recordings")) {
            Recording recording{entry.at("name").get<std::string>(), {}};
            for (const auto& frame : entry.at("frames")) {
                if (limit && left == 0) {
                    break;
                }
                FrameEntry item;
                item.path = frame.at("path").get<std::string>();
                item.frame_id = frame.at("frame_id").get<std::int64_t>();
                if (frame.contains("seq") && !frame["seq"].is_null()) {
                    item.seq = frame["seq"].get<std::int64_t>();
                }
                recording.frames.push_back(std::move(item));
                if (limit) {
                    --left;
                }
            }
            if (!recording.frames.empty()) {
                recordings.push_back(std::move(recording));
            }
        }
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(file.string() + ": not a frame list (" + error.what() + ")");
    }
    return recordings;
}

FrameReader::FrameReader(const Recording& recording, std::size_t read_ahead)
    : recording_(recording), read_ahead_(read_ahead) {
    if (read_ahead_ > 0) {
        thread_ = std::thread([this] { read_all(); });
    }
}

FrameReader::~FrameReader() {
    if (thread_.joinable()) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        changed_.notify_all();
        thread_.join();
    }
}

ReadFrame FrameReader::read(std::size_t index) const {
    const Clock::time_point start = Clock::now();
    ReadFrame frame;
    frame.index = index;
    frame.array = npy::load(recording_.frames[index].path);
    frame.read_s = seconds_since(start);
    return frame;
}

void FrameReader::read_all() {
    for (std::size_t index = 0; index <= recording_.frames.size(); ++index) {
        Item item;  // stays empty after the last frame: the end
        if (index < recording_.frames.size()) {
            try {
                item.frame = read(index);
            } catch (...) {
                item.error = std::current_exception();
            }
        }
        const bool last = !item.frame.has_value();
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return stop_ || ready_.size() < read_ahead_; });
        if (stop_) {
            return;
        }
        ready_.push_back(std::move(item));
        lock.unlock();
        changed_.notify_all();
        if (last) {
            return;
        }
    }
}

std::optional<ReadFrame> FrameReader::next() {
    if (finished_) {
        return std::nullopt;
    }
    if (read_ahead_ == 0) {
        if (next_index_ >= recording_.frames.size()) {
            finished_ = true;
            return std::nullopt;
        }
        ReadFrame frame;
        try {
            frame = read(next_index_++);
        } catch (...) {
            finished_ = true;
            throw;
        }
        frame.wait_s = frame.read_s;
        return frame;
    }

    const Clock::time_point start = Clock::now();
    Item item;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return !ready_.empty(); });
        item = std::move(ready_.front());
        ready_.pop_front();
    }
    changed_.notify_all();
    const double waited = seconds_since(start);
    if (item.error) {
        finished_ = true;
        std::rethrow_exception(item.error);
    }
    if (!item.frame) {
        finished_ = true;
        return std::nullopt;
    }
    item.frame->wait_s = waited;
    return std::move(item.frame);
}

}  // namespace rd_tools
