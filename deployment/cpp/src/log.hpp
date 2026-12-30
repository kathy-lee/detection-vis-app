#pragma once

#include <string_view>

#include <radar_detector/logging.hpp>

namespace radar_detector::detail {

// Hands a message to the log function of the process.
void log(LogLevel level, std::string_view message);

}  // namespace radar_detector::detail
