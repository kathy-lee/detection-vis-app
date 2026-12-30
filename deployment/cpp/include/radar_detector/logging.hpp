#pragma once

#include <functional>
#include <string_view>

namespace radar_detector {

enum class LogLevel { debug, info, warning, error };

using LogFunction = std::function<void(LogLevel, std::string_view)>;

// Sends every message of the library to `function`, for all detectors of the
// process. The function may be called from any thread that uses the library.
// Passing nullptr restores the default, which writes warnings and errors to
// the standard error output and drops the rest.
void set_log_function(LogFunction function);

}  // namespace radar_detector
