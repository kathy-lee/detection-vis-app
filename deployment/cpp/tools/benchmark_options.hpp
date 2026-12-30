#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace rd_tools {

inline constexpr const char* benchmark_usage =
    "usage: cpp_benchmark <bundle> --frames <frames.json> --out <folder>\n"
    "           [--precision fp32] [--read-ahead 2] [--warmup-frames 10] [--limit N] [--device 0]\n"
    "\n"
    "Plays the frames of a frame list through the detector, recording by recording,\n"
    "and writes to <folder> the times of every frame (run.json) and, per recording,\n"
    "the results with candidates and maps. It scores nothing; the Python benchmark\n"
    "reads the files. The frame list is written by:\n"
    "    uv run python -m tools.cpp.frame_list <bundle>\n"
    "The engine must exist already (cpp_build_engine): a build inside a timed run\n"
    "would distort its times.\n"
    "\n"
    "  --read-ahead N   frames read from disk ahead of the processing (0 = none)\n"
    "  --limit N        only the first N frames over all recordings together\n";

struct BenchmarkOptions {
    std::filesystem::path bundle;
    std::filesystem::path frames;
    std::filesystem::path out;
    std::string precision = "fp32";
    std::size_t read_ahead = 2;
    int warmup_frames = 10;
    int device = 0;
    std::optional<std::size_t> limit;
};

// The whole number `text` holds, at least `minimum`. Throws
// std::invalid_argument naming the option.
inline long count_of(const std::string& option, const std::string& text, long minimum) {
    std::size_t used = 0;
    long value = 0;
    try {
        value = std::stol(text, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used != text.size() || text.empty() || value < minimum) {
        throw std::invalid_argument(option + " needs a number from " + std::to_string(minimum) +
                                    ", not '" + text + "'");
    }
    return value;
}

// Reads the command line without the program name. Throws
// std::invalid_argument with a message for the user.
inline BenchmarkOptions parse_benchmark_options(const std::vector<std::string>& arguments) {
    BenchmarkOptions options;
    bool have_bundle = false;
    bool have_frames = false;
    bool have_out = false;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string& argument = arguments[i];
        const auto value = [&]() -> const std::string& {
            if (i + 1 >= arguments.size()) {
                throw std::invalid_argument(argument + " needs a value");
            }
            return arguments[++i];
        };
        if (argument == "--frames") {
            options.frames = value();
            have_frames = true;
        } else if (argument == "--out") {
            options.out = value();
            have_out = true;
        } else if (argument == "--precision") {
            options.precision = value();
        } else if (argument == "--read-ahead") {
            options.read_ahead = static_cast<std::size_t>(count_of(argument, value(), 0));
        } else if (argument == "--warmup-frames") {
            options.warmup_frames = static_cast<int>(count_of(argument, value(), 0));
        } else if (argument == "--device") {
            options.device = static_cast<int>(count_of(argument, value(), 0));
        } else if (argument == "--limit") {
            options.limit = static_cast<std::size_t>(count_of(argument, value(), 1));
        } else if (!argument.empty() && argument[0] == '-') {
            throw std::invalid_argument("unknown option " + argument);
        } else if (have_bundle) {
            throw std::invalid_argument("more than one bundle folder given: " + argument);
        } else {
            options.bundle = argument;
            have_bundle = true;
        }
    }
    if (!have_bundle) {
        throw std::invalid_argument("the bundle folder is missing");
    }
    if (!have_frames) {
        throw std::invalid_argument("--frames <frames.json> is missing");
    }
    if (!have_out) {
        throw std::invalid_argument("--out <folder> is missing");
    }
    return options;
}

}  // namespace rd_tools
