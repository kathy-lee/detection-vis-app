#include <doctest/doctest.h>

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <radar_detector/errors.hpp>
#include <radar_detector/logging.hpp>
#include <radar_detector/version.hpp>

#include "log.hpp"

using namespace radar_detector;

namespace {

// Collects what the library writes to the standard error output while alive.
class CapturedStderr {
public:
    CapturedStderr() : previous_(std::cerr.rdbuf(captured_.rdbuf())) {}
    ~CapturedStderr() { std::cerr.rdbuf(previous_); }
    std::string text() const { return captured_.str(); }

private:
    std::ostringstream captured_;
    std::streambuf* previous_;
};

struct RestoreDefaultLog {
    ~RestoreDefaultLog() { set_log_function(nullptr); }
};

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE_TEMPLATE("each error is caught as Error and keeps its message", E,
                   BundleError, InputError, BackendError, EngineError) {
    try {
        throw E("what went wrong");
    } catch (const Error& error) {
        CHECK(std::string(error.what()) == "what went wrong");
    }
}

TEST_CASE_TEMPLATE("each error is caught as std::runtime_error", E,
                   BundleError, InputError, BackendError, EngineError) {
    CHECK_THROWS_AS(throw E("x"), std::runtime_error);
}

TEST_CASE("the four errors are different types") {
    CHECK_THROWS_AS(throw BundleError("x"), BundleError);
    bool caught_as_input = false;
    try {
        throw BundleError("x");
    } catch (const InputError&) {
        caught_as_input = true;
    } catch (const Error&) {
    }
    CHECK_FALSE(caught_as_input);
}

TEST_CASE("a log function set by the caller receives a warning") {
    RestoreDefaultLog restore;
    std::vector<std::pair<LogLevel, std::string>> received;
    set_log_function([&](LogLevel level, std::string_view message) {
        received.emplace_back(level, std::string(message));
    });

    CapturedStderr captured;
    detail::log(LogLevel::warning, "frames were lost");

    REQUIRE(received.size() == 1);
    CHECK(received[0].first == LogLevel::warning);
    CHECK(received[0].second == "frames were lost");
    CHECK(captured.text().empty());
}

TEST_CASE("a log function set by the caller receives every level") {
    RestoreDefaultLog restore;
    std::vector<LogLevel> received;
    set_log_function([&](LogLevel level, std::string_view) { received.push_back(level); });

    detail::log(LogLevel::debug, "a");
    detail::log(LogLevel::info, "b");
    detail::log(LogLevel::warning, "c");
    detail::log(LogLevel::error, "d");

    CHECK(received == std::vector<LogLevel>{LogLevel::debug, LogLevel::info,
                                            LogLevel::warning, LogLevel::error});
}

TEST_CASE("the default writes warnings and errors to the standard error output") {
    set_log_function(nullptr);
    CapturedStderr captured;

    detail::log(LogLevel::debug, "quiet one");
    detail::log(LogLevel::info, "quiet two");
    detail::log(LogLevel::warning, "frames were lost");
    detail::log(LogLevel::error, "engine failed");

    CHECK(captured.text() ==
          "radar_detector warning: frames were lost\n"
          "radar_detector error: engine failed\n");
}

TEST_CASE("set_log_function(nullptr) restores the default") {
    int calls = 0;
    set_log_function([&](LogLevel, std::string_view) { ++calls; });
    set_log_function(nullptr);

    CapturedStderr captured;
    detail::log(LogLevel::warning, "after restore");

    CHECK(calls == 0);
    CHECK(captured.text() == "radar_detector warning: after restore\n");
}

TEST_CASE("the version is the version of the project") {
    CHECK(version == RD_PROJECT_VERSION);
    CHECK(version == "0.1.0");
}

TEST_SUITE_END();
