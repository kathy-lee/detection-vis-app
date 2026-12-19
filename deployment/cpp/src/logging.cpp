#include <radar_detector/logging.hpp>

#include <iostream>
#include <memory>
#include <mutex>
#include <utility>

#include "log.hpp"

namespace radar_detector {

namespace {

std::mutex& function_mutex() {
    static std::mutex mutex;
    return mutex;
}

// Null while the default is in use.
std::shared_ptr<const LogFunction>& function_slot() {
    static std::shared_ptr<const LogFunction> slot;
    return slot;
}

void write_default(LogLevel level, std::string_view message) {
    if (level == LogLevel::warning) {
        std::cerr << "radar_detector warning: " << message << '\n';
    } else if (level == LogLevel::error) {
        std::cerr << "radar_detector error: " << message << '\n';
    }
}

}  // namespace

void set_log_function(LogFunction function) {
    std::shared_ptr<const LogFunction> next;
    if (function) {
        next = std::make_shared<const LogFunction>(std::move(function));
    }
    std::lock_guard lock(function_mutex());
    function_slot() = std::move(next);
}

namespace detail {

void log(LogLevel level, std::string_view message) {
    // The function is copied out under the lock and called without it, so
    // that a log function may itself call set_log_function.
    std::shared_ptr<const LogFunction> current;
    {
        std::lock_guard lock(function_mutex());
        current = function_slot();
    }
    if (current) {
        (*current)(level, message);
    } else {
        write_default(level, message);
    }
}

}  // namespace detail

}  // namespace radar_detector
