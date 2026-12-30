#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/types.hpp>

#include "backends/backend.hpp"

namespace radar_detector::detail {

// What a network's outputs are per frame: maps, combined across windows
// before post-processing, or detections, post-processed per window position.
enum class OutputKind { maps, detections };

// One frame's share of the network outputs, as views.
using FrameOutputs = Outputs;

struct Processed {
    std::vector<Detection> detections;
    std::map<std::string, Map> maps;
    std::optional<Candidates> candidates;
};

// The pre- and post-processing of one network on one dataset, with the
// constants of one bundle.
class NetworkModule {
public:
    virtual ~NetworkModule() = default;

    // The shape of the tensor the network takes.
    virtual std::vector<std::size_t> network_input_shape() const = 0;

    // The size of one frame as the caller hands it over.
    virtual std::size_t frame_bytes() const = 0;

    // Writes one frame into its slot of the network input: the whole input
    // for a single-frame model, one window position otherwise.
    virtual void preprocess(std::span<const std::byte> frame, std::span<float> slot) const = 0;

    // Whether preprocess() only copies, so that a frame already lying in the
    // network input needs nothing.
    virtual bool frame_is_network_input() const = 0;

    // One window position's share of the outputs.
    virtual FrameOutputs frame_outputs(const Outputs& outputs, int position) const = 0;

    // One frame's outputs to detections and maps; the candidates only when
    // asked for. Throws BackendError if an output is missing or misshapen.
    virtual Processed postprocess(const FrameOutputs& outputs, bool keep_candidates) const = 0;

    virtual OutputKind output_kind() const = 0;

    // The axis of the network input that holds the frames of a window; none
    // for a single-frame model.
    virtual std::optional<int> window_axis() const = 0;
};

// The module for the bundle's network and dataset, holding the bundle's
// constants. Throws BundleError if there is none or if it cannot use the
// bundle's input declaration or constants.
std::unique_ptr<NetworkModule> module_for(const Bundle& bundle);

}  // namespace radar_detector::detail
