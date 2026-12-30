#include "temporal/gaps.hpp"

namespace radar_detector::detail {

namespace {

constexpr double gap_periods = 1.5;

}  // namespace

GapDetector::GapDetector(std::optional<double> frame_period_s) : frame_period_s_(frame_period_s) {}

void GapDetector::reset() {
    first_ = true;
    broken_ = false;
    seq_.reset();
    timestamp_s_.reset();
}

void GapDetector::break_stream() { broken_ = true; }

bool GapDetector::is_gap(std::optional<std::int64_t> seq, std::optional<double> timestamp_s) {
    bool gap = false;
    if (first_) {
        gap = false;
    } else if (broken_) {
        gap = true;
    } else if (seq && seq_) {
        gap = *seq != *seq_ + 1;
    } else if (timestamp_s && timestamp_s_ && frame_period_s_) {
        const double elapsed = *timestamp_s - *timestamp_s_;
        gap = elapsed < 0 || elapsed > gap_periods * *frame_period_s_;
    }
    first_ = false;
    broken_ = false;
    seq_ = seq;
    timestamp_s_ = timestamp_s;
    return gap;
}

}  // namespace radar_detector::detail
