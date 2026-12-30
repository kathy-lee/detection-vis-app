#pragma once

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmark_options.hpp"
#include "frame_reader.hpp"

namespace rd_tools {

inline constexpr const char* replay_usage =
    "usage: cpp_replay <bundle> --frames <frames.json> [--recording <name>]\n"
    "           [--fps F | --max-speed] [--precision fp32] [--read-ahead 2]\n"
    "           [--log <file>] [--limit N]\n"
    "\n"
    "Plays one recording of a frame list through the detector at the sensor's\n"
    "rate, as a live sensor would deliver it, and prints one line per result:\n"
    "the frame it describes, its delay, the times of the call that returned it\n"
    "and its first detections. A frame that could not start in its time slot is\n"
    "marked LATE; none is skipped. The frame list is written by:\n"
    "    uv run python -m tools.cpp.frame_list <bundle>\n"
    "\n"
    "  --recording NAME  the recording to play (default: the first of the list)\n"
    "  --fps F           frames per second (default: the bundle's frame rate)\n"
    "  --max-speed       no pacing: each frame as soon as the last is done\n"
    "  --read-ahead N    frames read from disk ahead of the processing (0 = none)\n"
    "  --log FILE        also write every result as one line of JSON\n"
    "  --limit N         stop after N frames\n";

struct ReplayOptions {
    std::filesystem::path bundle;
    std::filesystem::path frames;
    std::optional<std::string> recording;
    std::optional<double> fps;
    bool max_speed = false;
    std::string precision = "fp32";
    std::size_t read_ahead = 2;
    std::optional<std::filesystem::path> log;
    std::optional<std::size_t> limit;
};

// The frame rate `text` holds, above 0. Throws std::invalid_argument naming
// the option.
inline double rate_of(const std::string& option, const std::string& text) {
    std::size_t used = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used != text.size() || text.empty() || !std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(option + " needs a number above 0, not '" + text + "'");
    }
    return value;
}

// Reads the command line without the program name. Throws
// std::invalid_argument with a message for the user.
inline ReplayOptions parse_replay_options(const std::vector<std::string>& arguments) {
    ReplayOptions options;
    bool have_bundle = false;
    bool have_frames = false;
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
        } else if (argument == "--recording") {
            options.recording = value();
        } else if (argument == "--fps") {
            options.fps = rate_of(argument, value());
        } else if (argument == "--max-speed") {
            options.max_speed = true;
        } else if (argument == "--precision") {
            options.precision = value();
        } else if (argument == "--read-ahead") {
            options.read_ahead = static_cast<std::size_t>(count_of(argument, value(), 0));
        } else if (argument == "--log") {
            options.log = value();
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
    if (options.fps && options.max_speed) {
        throw std::invalid_argument("give --fps or --max-speed, not both");
    }
    return options;
}

// The frames per second to play at, or nothing for no pacing: the command
// line's rate, else the rate of the bundle's sensor. Throws
// std::invalid_argument if neither says; the tool knows no dataset's rate.
inline std::optional<double> replay_rate(const ReplayOptions& options,
                                         std::optional<double> frame_period_s) {
    if (options.max_speed) {
        return std::nullopt;
    }
    if (options.fps) {
        return options.fps;
    }
    if (frame_period_s && *frame_period_s > 0.0) {
        return 1.0 / *frame_period_s;
    }
    throw std::invalid_argument(
        "the bundle does not give its sensor's frame period: give --fps <rate> or --max-speed");
}

// The recording called `name`, or the first one if no name is given. Throws
// std::invalid_argument listing the recordings there are.
inline const Recording& select_recording(const std::vector<Recording>& recordings,
                                         const std::optional<std::string>& name) {
    if (recordings.empty()) {
        throw std::invalid_argument("the frame list holds no recording");
    }
    if (!name) {
        return recordings.front();
    }
    std::string known;
    for (const Recording& recording : recordings) {
        if (recording.name == *name) {
            return recording;
        }
        known += (known.empty() ? "" : ", ") + recording.name;
    }
    throw std::invalid_argument("the frame list has no recording '" + *name + "'; it has: " + known);
}

}  // namespace rd_tools
