#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/types.hpp>

namespace radar_detector {

struct Options {
    std::string precision = "fp32";  // "fp32", "fp16" or "int8"; each runs the bundle's own file for it
    int device_id = 0;               // which GPU
    // inference calls run at loading, so that the first real frame is not
    // slow; for a model that takes a window of frames, enough frames for
    // that many calls
    int warmup_frames = 10;
    // false refuses to build an engine and needs one in <bundle>/engine_cache
    // made earlier (the tool cpp_build_engine), so that a deployment never spends
    // minutes building by surprise
    bool build_engine = true;
};

namespace detail {
struct DetectorAccess;
}

// One bundle, one precision, on one GPU. detect() takes one frame and returns
// the results that are ready: one per frame for a single-frame model; none,
// one or several for a model that takes a window of frames, each naming the
// frame it describes.
//
// One Detector is used by one thread at a time; for parallel use create one
// Detector per thread. For a single-frame model every buffer is allocated at
// creation and a call allocates only the results it returns; a window model
// also keeps the outputs of frames that later calls will still predict. The
// results own their data and stay valid after the Detector is gone.
class Detector {
public:
    // Loads and checks the bundle, loads or builds the engine, and runs the
    // warm-up frames. Throws BundleError, BackendError or EngineError.
    explicit Detector(const std::filesystem::path& bundle_dir, Options options = {});
    ~Detector();
    Detector(Detector&&) noexcept;
    Detector& operator=(Detector&&) noexcept;

    // frame: one frame in the bundle's declared input representation, as a
    // view of the caller's memory; frames come in sensor order. The results
    // ready now are returned, oldest first.
    //
    // info.seq, a counter rising by exactly 1 per sensor frame, or
    // info.timestamp_s together with the bundle's frame period, lets a window
    // model notice missing frames: the results still pending are then
    // returned marked partial and the window starts again, so that no window
    // joins frames that were not consecutive.
    //
    // Throws InputError if the frame has the wrong size or holds NaN or
    // infinite values, BackendError if the network returns such values. The
    // detector stays usable after either; for a window model the refused or
    // failed frame counts as a gap. Throws EngineError if the GPU or its
    // inference library fails while the network runs; the frame counts as a
    // gap as well, but such a failure seldom goes away with the next frame.
    std::vector<Result> detect(std::span<const std::byte> frame, const FrameInfo& info,
                               DetectOptions options = {});

    // End of a stream: the results still pending, then a reset.
    std::vector<Result> flush(DetectOptions options = {});

    // Drops pending results, for example before a new recording.
    void reset();

    // Memory of exactly one frame, owned by the detector, that the caller may
    // fill and pass to detect(). Where the bundle allows it the detector then
    // skips its own copy of the frame.
    std::span<std::byte> frame_buffer();

    // The times of the last detect() call.
    StageTimes last_call() const;

    // How long creating the detector took, warm-up included.
    double load_seconds() const;

    const Bundle& bundle() const;

private:
    struct Impl;
    friend struct detail::DetectorAccess;
    explicit Detector(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;
};

}  // namespace radar_detector
