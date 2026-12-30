#pragma once

#include <memory>

#include <radar_detector/bundle.hpp>

#include "networks/module.hpp"

namespace radar_detector::detail::t_fftradnet {

// T-FFTRadNet on RADIal, range-Doppler input: the stored complex
// range-Doppler matrix in, detections in metres and degrees plus the
// freespace map out. Only bundles whose model holds the layout change and the
// normalisation are supported, so the frame goes to the network as stored.
// Throws BundleError if the bundle's input declaration or constants cannot be
// used.
std::unique_ptr<NetworkModule> make_radial_module(const Bundle& bundle);

}  // namespace radar_detector::detail::t_fftradnet
