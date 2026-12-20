#include <exception>
#include <iostream>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/errors.hpp>

#include "backends/tensorrt_backend.hpp"
#include "build_engine_options.hpp"
#include "bundle_data.hpp"

namespace {

std::string seconds_text(double seconds) {
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text.setf(std::ios::fixed);
    text.precision(1);
    text << seconds;
    return text.str();
}

int run(const rd_tools::BuildEngineOptions& options) {
    using radar_detector::detail::TensorRTBackend;

    const radar_detector::Bundle bundle = radar_detector::Bundle::load(options.bundle);
    const std::vector<std::string> precisions =
        options.precisions ? *options.precisions : rd_tools::default_precisions(bundle);
    const std::filesystem::path cache = bundle.folder() / "engine_cache";

    bool all_usable = true;
    for (const std::string& precision : precisions) {
        const std::filesystem::path model = bundle.artifact_for(precision);
        const std::string checksum = bundle.data()
                                         .raw.at("files")
                                         .at(model.filename().string())
                                         .at("sha256")
                                         .get<std::string>();
        if (options.check) {
            const bool usable =
                TensorRTBackend::engine_is_usable(checksum, cache, precision, options.device);
            std::cout << precision << ": " << (usable ? "usable" : "missing") << std::endl;
            all_usable = all_usable && usable;
            continue;
        }
        const TensorRTBackend backend(model, checksum, cache, precision, options.device, true);
        std::cout << precision << ": " << backend.options().engine;
        if (backend.options().build_seconds) {
            std::cout << ", " << seconds_text(*backend.options().build_seconds) << " s";
        }
        std::cout << std::endl;
    }
    return all_usable ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    rd_tools::BuildEngineOptions options;
    try {
        options = rd_tools::parse_build_engine_options({argv + 1, argv + argc});
    } catch (const std::invalid_argument& error) {
        std::cerr << "cpp_build_engine: " << error.what() << "\n\n" << rd_tools::build_engine_usage;
        return 2;
    }
    try {
        return run(options);
    } catch (const std::exception& error) {
        std::cerr << "cpp_build_engine: " << error.what() << std::endl;
        return 1;
    }
}
