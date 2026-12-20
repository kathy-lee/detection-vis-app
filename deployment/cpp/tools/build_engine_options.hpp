#pragma once

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/errors.hpp>

namespace rd_tools {

inline constexpr const char* build_engine_usage =
    "usage: cpp_build_engine <bundle> [--precisions fp32,fp16,int8] [--device 0] [--check]\n"
    "\n"
    "Builds the TensorRT engines of a bundle into <bundle>/engine_cache, so that a\n"
    "detector with build_engine = false starts without building. An engine whose\n"
    "record still matches is reused. Without --precisions: every precision whose\n"
    "model file the bundle lists.\n"
    "\n"
    "  --check   build nothing; exit with 0 only if every asked engine is usable\n";

struct BuildEngineOptions {
    std::filesystem::path bundle;
    std::optional<std::vector<std::string>> precisions;
    int device = 0;
    bool check = false;
};

inline std::vector<std::string> split_commas(const std::string& text) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = text.find(',', start);
        parts.push_back(text.substr(start, comma - start));
        if (comma == std::string::npos) {
            return parts;
        }
        start = comma + 1;
    }
}

// Reads the command line without the program name. Throws
// std::invalid_argument with a message for the user.
inline BuildEngineOptions parse_build_engine_options(const std::vector<std::string>& arguments) {
    BuildEngineOptions options;
    bool have_bundle = false;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string& argument = arguments[i];
        const auto value = [&]() -> const std::string& {
            if (i + 1 >= arguments.size()) {
                throw std::invalid_argument(argument + " needs a value");
            }
            return arguments[++i];
        };
        if (argument == "--precisions") {
            options.precisions = split_commas(value());
        } else if (argument == "--device") {
            const std::string& text = value();
            std::size_t used = 0;
            try {
                options.device = std::stoi(text, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (used != text.size() || options.device < 0) {
                throw std::invalid_argument("--device needs a number from 0, not '" + text + "'");
            }
        } else if (argument == "--check") {
            options.check = true;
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
    return options;
}

// Every precision whose model file the bundle lists, in the order fp32, fp16,
// int8.
inline std::vector<std::string> default_precisions(const radar_detector::Bundle& bundle) {
    std::vector<std::string> precisions;
    for (const char* precision : {"fp32", "fp16", "int8"}) {
        try {
            bundle.artifact_for(precision);
            precisions.emplace_back(precision);
        } catch (const radar_detector::BackendError&) {
        }
    }
    return precisions;
}

}  // namespace rd_tools
