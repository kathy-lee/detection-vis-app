// Uses every public header and the detector itself, so that a header or a
// library the including project does not get shows as a build error here.

#include <iostream>

#include <radar_detector/bundle.hpp>
#include <radar_detector/detector.hpp>
#include <radar_detector/errors.hpp>
#include <radar_detector/logging.hpp>
#include <radar_detector/types.hpp>
#include <radar_detector/version.hpp>

int main() {
    radar_detector::set_log_function(nullptr);
    try {
        radar_detector::Detector detector("no/such/bundle", radar_detector::Options{.precision = "fp16"});
    } catch (const radar_detector::BundleError& error) {
        std::cout << "radar_detector " << radar_detector::version << " refused a missing bundle: "
                  << error.what() << std::endl;
        return 0;
    }
    std::cerr << "a missing bundle was not refused" << std::endl;
    return 1;
}
