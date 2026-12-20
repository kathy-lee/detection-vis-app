#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/types.hpp>

#include "backends/backend.hpp"
#include "networks/module.hpp"

namespace radar_detector::detail {

// Runs frames through a network module and a backend. Per frame: the check
// of the frame, preprocessing into the network input, one inference call, the
// check of the outputs, post-processing. The backend is anything that runs
// the network, so the same path is tested without a GPU.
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
    // pipeline stays usable after either.
    std::vector<Result> detect(std::span<const std::byte> frame, const FrameInfo& info,
                               const DetectOptions& options);

    // The results still pending at the end of a stream, then a reset.
    std::vector<Result> flush(const DetectOptions& options);

    // Drops what is pending; the next frame starts a new stream.
    void reset();

    // Memory of exactly one frame that the caller may fill and pass to
    // detect(). Where the frame is the network input as it is, this is the
    // backend's input memory and detect() copies nothing.
    std::span<std::byte> frame_buffer();

    // The times of the last detect() call: the check and preprocessing of its
    // frame, inference, and all post-processing it did. After a refused or
    // failed frame, the time until then as preprocessing.
    StageTimes last_call() const { return last_call_; }

private:
    std::unique_ptr<NetworkModule> module_;
    std::unique_ptr<Backend> backend_;
    std::size_t frame_bytes_ = 0;
    std::string input_declaration_;       // the bundle's input shape and type, for messages
    std::vector<std::byte> own_frame_;    // the frame buffer where the backend's memory cannot serve
    StageTimes last_call_;
};

}  // namespace radar_detector::detail
