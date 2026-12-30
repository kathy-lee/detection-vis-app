#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/types.hpp>

#include "backends/backend.hpp"
#include "networks/module.hpp"
#include "temporal/aligner.hpp"
#include "temporal/gaps.hpp"
#include "temporal/window_store.hpp"

namespace radar_detector::detail {

// Runs frames through a network module, the temporal layer and a backend.
//
// Per frame: the check of the frame, the gap check, preprocessing, and, when
// the bundle's temporal settings say so, one inference call on the window of
// the last frames. The aligner turns the call's outputs into results per
// frame. A single-frame model is the case of a window of one: every frame is
// one call and one result.
//
// The backend is anything that runs the network, so the same path is tested
// without a GPU.
class Pipeline {
public:
    // Throws BundleError if the bundle's temporal settings do not fit the
    // module, BackendError if the network's input is not what the module
    // prepares.
    Pipeline(std::unique_ptr<NetworkModule> module, const Bundle& bundle,
             std::unique_ptr<Backend> backend);

    // One frame in, the results ready now out, oldest first. Throws
    // InputError for a frame of the wrong size or with values that are not
    // finite, BackendError if the network fails or returns such values. The
    // pipeline stays usable after either, and after any other error: the
    // window is broken as by a gap, so the next frame starts a new one and no
    // result joins frames from both sides.
    std::vector<Result> detect(std::span<const std::byte> frame, const FrameInfo& info,
                               const DetectOptions& options);

    // The results still pending at the end of a stream, then a reset. The end
    // of a recording alone does not make them partial; a frame that was
    // refused or failed just before it does.
    std::vector<Result> flush(const DetectOptions& options);

    // Drops the window and what is pending; the next frame starts a new
    // stream.
    void reset();

    // Memory of exactly one frame that the caller may fill and pass to
    // detect(). Where the frame is the network input as it is, this is the
    // backend's input memory and detect() copies nothing.
    std::span<std::byte> frame_buffer();

    // The times of the last detect() call: the check and preprocessing of its
    // frame, inference (0 when no call ran), and all post-processing it did.
    // After a refused or failed frame, the time until then as preprocessing.
    StageTimes last_call() const { return last_call_; }

private:
    using Clock = std::chrono::steady_clock;

    struct FrameRecord {
        std::int64_t frame_id = 0;
        std::optional<double> timestamp_s;
    };

    std::vector<Result> detect_single(std::span<const std::byte> frame, const FrameInfo& info,
                                      const DetectOptions& options, Clock::time_point t0);
    std::vector<Result> detect_window(std::span<const std::byte> frame, const FrameInfo& info,
                                      const DetectOptions& options, Clock::time_point t0);
    PositionValues call_values(const Outputs& outputs, const DetectOptions& options) const;
    std::vector<Result> results(std::vector<Aligned> emitted, double preprocess_s,
                                const DetectOptions& options) const;
    const FrameRecord& record(std::int64_t index) const;
    void restart(bool after_gap);

    std::unique_ptr<NetworkModule> module_;
    std::unique_ptr<Backend> backend_;
    TemporalContract contract_;
    GapDetector gaps_;
    Aligner aligner_;
    std::optional<WindowStore> store_;    // for a window of more than one frame
    // The frames since the last restart that a pending result may still name:
    // frame number i lies at position i modulo the size.
    std::vector<FrameRecord> frames_;
    std::int64_t count_ = 0;              // frames since the last restart
    double last_inference_s_ = 0.0;
    std::size_t frame_bytes_ = 0;
    std::string input_declaration_;       // the bundle's input shape and type, for messages
    std::vector<std::byte> own_frame_;    // the frame buffer where the backend's memory cannot serve
    StageTimes last_call_;
};

// How many frames the warm-up runs so that `warmup_frames` inference calls
// happen: for a single-frame model that many, for a window model as many as
// fill the first window plus the strides to the further calls.
int warmup_frame_count(const TemporalContract& contract, int warmup_frames);

}  // namespace radar_detector::detail
