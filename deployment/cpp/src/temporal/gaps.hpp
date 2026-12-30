#pragma once

#include <cstdint>
#include <optional>

namespace radar_detector::detail {

// Notices when frames are missing between two calls, so that a window never
// joins frames that were not consecutive.
//
// A sequence number, when this frame and the last both have one, decides
// alone. Otherwise the timestamps decide if the bundle gives the sensor's
// frame period: more than 1.5 periods apart, or going backwards, is a gap.
// With neither, nothing is noticed.
class GapDetector {
public:
    explicit GapDetector(std::optional<double> frame_period_s);

    // Whether frames are missing before this one; also records this frame as
    // the last.
    bool is_gap(std::optional<std::int64_t> seq, std::optional<double> timestamp_s);

    // The next frame is a gap whatever its sequence number or timestamp, for
    // example after a frame was refused or its inference failed.
    void break_stream();

    // The next frame is the first of a stream and never a gap.
    void reset();

    bool broken() const { return broken_; }

private:
    std::optional<double> frame_period_s_;
    bool first_ = true;
    bool broken_ = false;
    std::optional<std::int64_t> seq_;
    std::optional<double> timestamp_s_;
};

}  // namespace radar_detector::detail
