#include <sys/resource.h>

#include <cstddef>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <radar_detector/detector.hpp>
#include <radar_detector/errors.hpp>
#include <radar_detector/types.hpp>

#include "benchmark_options.hpp"
#include "frame_reader.hpp"
#include "run_files.hpp"

namespace {

// A missing engine has its own exit code, so that the caller can tell "build
// it first" from a failure.
constexpr int exit_failed = 1;
constexpr int exit_usage = 2;
constexpr int exit_no_engine = 3;

double peak_rss_mb() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<double>(usage.ru_maxrss) / 1024.0;  // Linux reports kilobytes
}

int run(const rd_tools::BenchmarkOptions& options) {
    using radar_detector::Detector;

    const std::vector<rd_tools::Recording> recordings =
        rd_tools::load_frame_list(options.frames, options.limit);

    std::optional<Detector> detector;
    try {
        detector.emplace(options.bundle, radar_detector::Options{.precision = options.precision,
                                                                 .device_id = options.device,
                                                                 .warmup_frames = options.warmup_frames,
                                                                 .build_engine = false});
    } catch (const radar_detector::EngineError& error) {
        std::cerr << "cpp_benchmark: " << error.what() << std::endl;
        return exit_no_engine;
    }

    rd_tools::RunSummary summary;
    summary.precision = options.precision;
    summary.options = {{"backend", "tensorrt"},
                       {"tf32", false},
                       {"device_id", options.device},
                       {"read_ahead", options.read_ahead},
                       {"warmup_frames", options.warmup_frames},
                       {"limit", options.limit ? nlohmann::json(*options.limit) : nlohmann::json(nullptr)}};
    summary.load_s = detector->load_seconds();

    std::vector<rd_tools::FrameTimes> times;
    std::vector<std::vector<rd_tools::EmittedResult>> results(recordings.size());
    const radar_detector::DetectOptions keep{.keep_candidates = true};

    // Each recording starts with reset() and ends with flush(), so that no
    // window joins two recordings.
    for (std::size_t r = 0; r < recordings.size(); ++r) {
        const rd_tools::Recording& recording = recordings[r];
        detector->reset();
        rd_tools::FrameReader reader(recording, options.read_ahead);
        while (std::optional<rd_tools::ReadFrame> frame = reader.next()) {
            const rd_tools::FrameEntry& entry = recording.frames[frame->index];
            std::vector<radar_detector::Result> emitted = detector->detect(
                frame->array.data, radar_detector::FrameInfo{.frame_id = entry.frame_id, .seq = entry.seq},
                keep);
            const radar_detector::StageTimes t = detector->last_call();
            for (radar_detector::Result& result : emitted) {
                results[r].push_back({std::move(result), times.size()});
            }
            times.push_back({frame->read_s * 1e3, frame->wait_s * 1e3, t.preprocess_s * 1e3,
                             t.inference_s * 1e3, t.postprocess_s * 1e3});
        }
        for (radar_detector::Result& result : detector->flush(keep)) {
            results[r].push_back({std::move(result), std::nullopt});
        }
        summary.recordings.emplace_back(recording.name, recording.frames.size());
    }
    summary.peak_rss_mb = peak_rss_mb();

    // written after the run, so that the files cost none of its time
    std::size_t result_count = 0;
    for (std::size_t r = 0; r < recordings.size(); ++r) {
        rd_tools::write_recording(options.out / recordings[r].name, results[r]);
        result_count += results[r].size();
    }
    rd_tools::write_run(options.out, summary, times);
    std::cout << options.out.string() << ": " << times.size() << " frames, " << result_count
              << " results, " << recordings.size() << " recordings" << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    rd_tools::BenchmarkOptions options;
    try {
        options = rd_tools::parse_benchmark_options({argv + 1, argv + argc});
    } catch (const std::invalid_argument& error) {
        std::cerr << "cpp_benchmark: " << error.what() << "\n\n" << rd_tools::benchmark_usage;
        return exit_usage;
    }
    try {
        return run(options);
    } catch (const std::exception& error) {
        std::cerr << "cpp_benchmark: " << error.what() << std::endl;
        return exit_failed;
    }
}
