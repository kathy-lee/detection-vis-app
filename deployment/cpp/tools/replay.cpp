#include <cstddef>
#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/detector.hpp>
#include <radar_detector/types.hpp>

#include "frame_reader.hpp"
#include "replay_loop.hpp"
#include "replay_options.hpp"

namespace {

constexpr int exit_failed = 1;
constexpr int exit_usage = 2;

int run(const rd_tools::ReplayOptions& options) {
    // Creating the detector can mean building an engine, which takes about a
    // minute; what the command line lacks is said before that.
    const std::optional<double> fps = rd_tools::replay_rate(
        options, radar_detector::Bundle::load(options.bundle).temporal().frame_period_s);

    const std::vector<rd_tools::Recording> recordings = rd_tools::load_frame_list(options.frames);
    rd_tools::Recording recording = rd_tools::select_recording(recordings, options.recording);
    if (options.limit && recording.frames.size() > *options.limit) {
        recording.frames.resize(*options.limit);
    }

    std::ofstream log;
    if (options.log) {
        log.open(*options.log, std::ios::trunc);
        if (!log) {
            throw std::runtime_error(options.log->string() + ": the log cannot be written");
        }
    }

    radar_detector::Detector detector(options.bundle, radar_detector::Options{.precision = options.precision});
    std::cout << std::format("loaded {} (tensorrt {}) in {:.2f} s", options.bundle.string(),
                             options.precision, detector.load_seconds())
              << std::endl;
    std::cout << std::format("recording {}, {} frames, {}", recording.name, recording.frames.size(),
                             fps ? std::format("{:.1f} frames per second", *fps) : "at full speed")
              << std::endl;

    rd_tools::FrameReader reader(recording, options.read_ahead);
    const rd_tools::FrameSource next_frame = [&]() -> std::optional<rd_tools::ReplayFrame> {
        std::optional<rd_tools::ReadFrame> read = reader.next();
        if (!read) {
            return std::nullopt;
        }
        const rd_tools::FrameEntry& entry = recording.frames[read->index];
        return rd_tools::ReplayFrame{.frame_id = entry.frame_id,
                                     .seq = entry.seq,
                                     .data = std::move(read->array.data),
                                     .read_s = read->read_s,
                                     .wait_s = read->wait_s};
    };
    const rd_tools::ReplayDetector playing{
        .detect = [&](std::span<const std::byte> frame,
                      const radar_detector::FrameInfo& info) { return detector.detect(frame, info); },
        .last_call = [&] { return detector.last_call(); },
        .flush = [&] { return detector.flush(); }};

    rd_tools::run_replay(playing, next_frame, fps, options.log ? &log : nullptr,
                         rd_tools::real_replay_hooks());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    rd_tools::ReplayOptions options;
    try {
        options = rd_tools::parse_replay_options({argv + 1, argv + argc});
    } catch (const std::invalid_argument& error) {
        std::cerr << "cpp_replay: " << error.what() << "\n\n" << rd_tools::replay_usage;
        return exit_usage;
    }
    try {
        return run(options);
    } catch (const std::invalid_argument& error) {
        std::cerr << "cpp_replay: " << error.what() << std::endl;
        return exit_usage;
    } catch (const std::exception& error) {
        std::cerr << "cpp_replay: " << error.what() << std::endl;
        return exit_failed;
    }
}
