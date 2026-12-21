#include <radar_detector/errors.hpp>

#include "networks/module.hpp"
#include "networks/t_fftradnet/radial.hpp"
#include "networks/t_rodnet/cruw.hpp"

namespace radar_detector::detail {

std::unique_ptr<NetworkModule> module_for(const Bundle& bundle) {
    if (bundle.network() == "T_FFTRadNet" && bundle.dataset() == "RADIal") {
        return t_fftradnet::make_radial_module(bundle);
    }
    if (bundle.network() == "T_RODNet" && bundle.dataset() == "CRUW") {
        return t_rodnet::make_cruw_module(bundle);
    }
    throw BundleError("no processing module for network '" + bundle.network() + "' on dataset '" +
                      bundle.dataset() + "'");
}

}  // namespace radar_detector::detail
