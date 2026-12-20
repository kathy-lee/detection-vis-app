#pragma once

// The files a run of the benchmark leaves for the Python side to read and
// score:
//
//   <out>/run.json                  what ran, and the times of every input frame
//   <out>/<recording>/results.json  one entry per result, in the order they came
//   <out>/<recording>/detections.npy   float64 (detections of all results, 6)
//   <out>/<recording>/candidates.npy   float64 (candidates of all results, columns)
//   <out>/<recording>/map.<name>.npy   the map of every result, one after the other
//
// An entry of results.json gives the rows of its detections and candidates as
// [first, one past the last].

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <radar_detector/types.hpp>

namespace rd_tools {

// The times of one input frame, in milliseconds.
struct FrameTimes {
    double read_ms = 0.0;         // the disk read
    double wait_ms = 0.0;         // what the processing waited for the frame
    double preprocess_ms = 0.0;   // the library's three stages for the call
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
};

struct EmittedResult {
    radar_detector::Result result;
    // The input frame, counted over the whole run, whose detect() call
    // returned the result; none for a result that came from flush().
    std::optional<std::size_t> emitted_at;
};

struct RunSummary {
    std::string precision;
    nlohmann::json options = nlohmann::json::object();
    double load_s = 0.0;        // creating the detector, warm-up included
    double peak_rss_mb = 0.0;   // the most CPU memory the program used
    std::vector<std::pair<std::string, std::size_t>> recordings;  // name, input frames
};

// Writes results.json and the arrays of one recording into `folder`, which is
// created. Throws std::runtime_error if the results do not fit one table: maps
// of different names or shapes, or candidates of different widths.
void write_recording(const std::filesystem::path& folder, const std::vector<EmittedResult>& results);

// Writes <out>/run.json; `times` holds every input frame of the run in order.
void write_run(const std::filesystem::path& out, const RunSummary& summary,
               const std::vector<FrameTimes>& times);

}  // namespace rd_tools
