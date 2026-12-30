// The smallest complete program: load a bundle, hand it frames, print what it
// detects.
//
//     cpp_example <bundle> <frame.npy> [<frame.npy> ...]
//
// The frames are files as the Python tools store them, in sensor order. A
// model that takes one frame answers each frame at once; a model that takes a
// window of 16 frames answers from the 16th frame on.

#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

#include <radar_detector/detector.hpp>
#include <radar_detector/errors.hpp>
#include <radar_detector/types.hpp>

#include "npy.hpp"

namespace {

void print(const radar_detector::Result& result, const radar_detector::Bundle& bundle) {
    std::cout << "frame " << result.frame_id << ": " << result.detections.size() << " detections\n";
    for (const radar_detector::Detection& detection : result.detections) {
        std::cout << "  " << bundle.class_names()[static_cast<std::size_t>(detection.class_id)]
                  << "  range " << detection.range_m << " m  azimuth " << detection.azimuth_deg
                  << " deg  score " << detection.score << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: cpp_example <bundle> <frame.npy> [<frame.npy> ...]\n";
        return 2;
    }
    try {
        // Loading takes about a second with a cached engine. Without one the
        // engine is built first, which takes minutes.
        radar_detector::Options options;
        options.precision = "fp16";
        radar_detector::Detector detector(argv[1], options);

        for (int i = 2; i < argc; ++i) {
            // Where the bytes of a frame come from is the program's own
            // business; here they come from a file.
            const rd_tools::npy::Array frame = rd_tools::npy::load(argv[i]);

            radar_detector::FrameInfo info;
            info.frame_id = i - 2;  // returned with the frame's result
            info.seq = i - 2;       // rises by 1 per frame, so that a missing frame is noticed
            for (const radar_detector::Result& result : detector.detect(frame.data, info)) {
                print(result, detector.bundle());
            }
        }
        // At the end of a recording: the results a window model still holds.
        for (const radar_detector::Result& result : detector.flush()) {
            print(result, detector.bundle());
        }
    } catch (const radar_detector::Error& error) {
        std::cerr << "cpp_example: " << error.what() << std::endl;
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "cpp_example: " << error.what() << std::endl;
        return 1;
    }
    return 0;
}
