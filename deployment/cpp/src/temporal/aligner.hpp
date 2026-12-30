#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <radar_detector/bundle.hpp>

#include "networks/module.hpp"

namespace radar_detector::detail {

// One network output of one frame, kept beyond the call that produced it.
struct OwnedOutput {
    std::vector<float> values;
    std::vector<std::size_t> shape;
};

using OwnedOutputs = std::map<std::string, OwnedOutput, std::less<>>;

// One window position that was post-processed at once, with the time that took.
struct Postprocessed {
    Processed processed;
    double seconds = 0.0;
};

// What one call gives for one of the window positions it covers: the
// position's output maps as views of the backend's memory, or its
// post-processed result for a network whose module works per position.
struct PositionValue {
    int position = 0;
    std::variant<FrameOutputs, Postprocessed> value;
};

using PositionValues = std::vector<PositionValue>;

struct Aligned {
    std::int64_t index = 0;        // the frame this result describes
    std::variant<OwnedOutputs, Postprocessed> value;  // combined maps, or the post-processed result
    int n_predictions = 0;         // how many calls predicted this frame
    std::int64_t first_source = 0;  // first frame of the contributing windows
    std::int64_t last_source = 0;   // last frame of the contributing windows
    bool partial = false;          // fewer windows than in an uninterrupted stream
};

// Maps each window call's outputs to the frames they describe, combines the
// predictions of a frame made by several calls, and emits each frame once, in
// order, as soon as no later call can cover it.
//
// Indices count frames from 0 since the last reset. A call ending at `end`
// holds the frames end - window + 1 ... end.
class Aligner {
public:
    explicit Aligner(TemporalContract contract);

    // The outputs of the call on the window ending at frame `end`; returns the
    // frames that are final now. Output maps are copied, so the backend may
    // overwrite its memory afterwards. Throws std::logic_error if maps are to
    // be averaged or maximised with post-processed results.
    std::vector<Aligned> add_call(std::int64_t end, PositionValues values);

    // Every pending frame with what has been combined so far, then a reset.
    // at_gap: missing frames end the stream, so the later calls that would
    // have covered these frames never come.
    std::vector<Aligned> flush(bool at_gap);

    // Drops pending frames. after_gap: the stream restarts after missing
    // frames, so the first frames lack the calls that would have covered them.
    void reset(bool after_gap = false);

private:
    struct Pending {
        std::variant<OwnedOutputs, Postprocessed> value;
        int n = 1;
        std::int64_t first_source = 0;
        std::int64_t last_source = 0;
    };

    void combine(Pending& pending, std::variant<FrameOutputs, Postprocessed>& value) const;
    bool missed_earlier_call(std::int64_t frame) const;
    bool missed_later_call(std::int64_t frame) const;
    std::vector<Aligned> emit(std::int64_t below, bool at_gap);

    TemporalContract contract_;
    std::map<std::int64_t, Pending> pending_;
    std::optional<std::int64_t> last_end_;
    bool after_gap_ = false;
};

}  // namespace radar_detector::detail
