#pragma once

// Plays frames to a detector at a sensor's rate, as a live caller would, and
// reports every result. The detector, the frames, the clock and the output
// are handed in, so that the loop can be tested without a GPU or real time.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <radar_detector/types.hpp>

namespace rd_tools {

struct ReplayFrame {
    std::int64_t frame_id = 0;
    std::optional<std::int64_t> seq = std::nullopt;  // the frame's number in its recording
    std::vector<std::byte> data;
    double read_s = 0.0;  // the time the disk read took
    double wait_s = 0.0;  // the time the loop waited for the frame
};

// The next frame, or nothing at the end.
using FrameSource = std::function<std::optional<ReplayFrame>()>;

// What the loop uses of a radar_detector::Detector.
struct ReplayDetector {
    std::function<std::vector<radar_detector::Result>(std::span<const std::byte>,
                                                      const radar_detector::FrameInfo&)>
        detect;
    std::function<radar_detector::StageTimes()> last_call;
    std::function<std::vector<radar_detector::Result>()> flush;
};

struct ReplayHooks {
    std::function<double()> clock;                // seconds, from any fixed start
    std::function<void(double)> sleep;            // waits that many seconds
    std::function<void(const std::string&)> out;  // takes one line of the report
};

// The real clock, a real sleep and the standard output.
ReplayHooks real_replay_hooks();

// The replay starts when the first frame has been read; frame k is started no
// earlier than start + k / fps and is marked late if it starts after that. No
// frame is skipped. Without `fps` each frame starts as soon as the one before
// is done. What the detector still holds at the end is fetched with flush()
// and marked flushed.
//
// Returns one record per result, in the order returned; each is also written
// to `log` as one line of JSON, if a log is given, and reported through
// hooks.out, followed by a summary line. A record carries the described
// frame, its detections, and the frame and times of the call that returned
// it; a flushed result came from no call and has none.
std::vector<nlohmann::json> run_replay(const ReplayDetector& detector, const FrameSource& next_frame,
                                       std::optional<double> fps, std::ostream* log,
                                       const ReplayHooks& hooks);

}  // namespace rd_tools
