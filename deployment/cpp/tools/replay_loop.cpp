#include "replay_loop.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <iostream>
#include <thread>

namespace rd_tools {

namespace {

using nlohmann::json;
using radar_detector::Result;

json described(const Result& result, bool flushed) {
    json detections = json::array();
    for (const radar_detector::Detection& d : result.detections) {
        detections.push_back({{"score", d.score},
                              {"class_id", d.class_id},
                              {"range_m", d.range_m},
                              {"azimuth_deg", d.azimuth_deg},
                              {"x_m", d.x_m},
                              {"y_m", d.y_m}});
    }
    return {{"frame_id", result.frame_id},
            {"timestamp", result.timestamp_s ? json(*result.timestamp_s) : json(nullptr)},
            {"delay_frames", result.delay_frames},
            {"flushed", flushed},
            {"partial", result.partial},
            {"n_predictions", result.n_predictions},
            {"detections", std::move(detections)}};
}

// The line a person reads: the frame, then the times of the call, then the
// first three detections.
std::string line_of(const Result& result, const json& record) {
    std::string detections;
    const std::size_t shown = std::min<std::size_t>(result.detections.size(), 3);
    for (std::size_t i = 0; i < shown; ++i) {
        const radar_detector::Detection& d = result.detections[i];
        detections += std::format("{}r={:.1f}m az={:.1f}° s={:.2f}", i == 0 ? "" : "  ", d.range_m,
                                  d.azimuth_deg, d.score);
    }
    if (result.detections.size() > shown) {
        detections += " …";
    }
    const bool flushed = record["flushed"].get<bool>();
    std::string line = std::format("frame {} (delay {}{}{})  {} det  ", result.frame_id,
                                   result.delay_frames, flushed ? ", flushed" : "",
                                   result.partial ? ", partial" : "", result.detections.size());
    if (!flushed) {
        const auto ms = [&](const char* key) { return record[key].get<double>(); };
        line += std::format("read {:.1f} wait {:.1f} pre {:.1f} inf {:.1f} post {:.1f} total {:.1f} ms{}  ",
                            ms("read_ms"), ms("wait_ms"), ms("preprocess_ms"), ms("inference_ms"),
                            ms("postprocess_ms"), ms("total_ms"),
                            record["late"].get<bool>() ? "  LATE" : "");
    }
    return line + detections;
}

}  // namespace

ReplayHooks real_replay_hooks() {
    return {.clock =
                [] {
                    const auto now = std::chrono::steady_clock::now().time_since_epoch();
                    return std::chrono::duration<double>(now).count();
                },
            .sleep =
                [](double seconds) {
                    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
                },
            .out = [](const std::string& line) { std::cout << line << std::endl; }};
}

std::vector<nlohmann::json> run_replay(const ReplayDetector& detector, const FrameSource& next_frame,
                                       std::optional<double> fps, std::ostream* log,
                                       const ReplayHooks& hooks) {
    std::vector<json> records;
    const auto emit = [&](const Result& result, json record) {
        hooks.out(line_of(result, record));
        if (log != nullptr) {
            *log << record.dump() << '\n';
        }
        records.push_back(std::move(record));
    };

    std::optional<double> start;
    std::size_t frames = 0;
    std::size_t late_frames = 0;
    while (std::optional<ReplayFrame> frame = next_frame()) {
        const double now = hooks.clock();
        if (!start) {
            // the replay starts when the first frame is ready, so its own read
            // does not count against its slot; one clock reading for both
            // keeps its wait exactly 0
            start = now;
        }
        bool late = false;
        if (fps) {
            const double slot = *start + static_cast<double>(frames) / *fps;
            const double wait = slot - now;
            if (wait > 0) {
                hooks.sleep(wait);
            }
            late = wait < -1e-9;
        }
        const double timestamp = hooks.clock() - *start;
        const std::vector<Result> results = detector.detect(
            frame->data,
            radar_detector::FrameInfo{.frame_id = frame->frame_id, .timestamp_s = timestamp, .seq = frame->seq});
        const radar_detector::StageTimes times = detector.last_call();
        ++frames;
        late_frames += late ? 1 : 0;
        for (const Result& result : results) {
            json record = described(result, false);
            record.update({{"input_frame_id", frame->frame_id},
                           {"input_timestamp", timestamp},
                           {"late", late},
                           {"read_ms", frame->read_s * 1e3},
                           {"wait_ms", frame->wait_s * 1e3},
                           {"preprocess_ms", times.preprocess_s * 1e3},
                           {"inference_ms", times.inference_s * 1e3},
                           {"postprocess_ms", times.postprocess_s * 1e3},
                           {"total_ms", (frame->wait_s + times.library_total_s()) * 1e3}});
            emit(result, std::move(record));
        }
    }
    for (const Result& result : detector.flush()) {
        emit(result, described(result, true));
    }
    hooks.out(std::format("{} frames in, {} results out, {} frames late", frames, records.size(),
                          late_frames));
    return records;
}

}  // namespace rd_tools
