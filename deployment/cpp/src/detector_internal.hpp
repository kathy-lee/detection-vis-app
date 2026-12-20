#pragma once

#include <memory>

#include <radar_detector/bundle.hpp>
#include <radar_detector/detector.hpp>

#include "networks/module.hpp"

namespace radar_detector::detail {

// A detector for `bundle` that processes with `module` instead of the module
// registered for the bundle's network. The rest is as in Detector's
// constructor.
Detector make_detector(const Bundle& bundle, std::unique_ptr<NetworkModule> module,
                       const Options& options);

}  // namespace radar_detector::detail
