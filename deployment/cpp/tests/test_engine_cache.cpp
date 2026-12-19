#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "backends/engine_cache.hpp"
#include "helpers.hpp"

using namespace radar_detector::detail;
using rd_test::TempDir;

namespace {

const engine_cache::Environment environment = {
    "NVIDIA GeForce RTX 3090", "8.6", "11.5.0.63", "13.2"};
const std::string source(64, 'a');
const std::string engine_bytes = "engine bytes";

engine_cache::Record expected(const std::string& precision = "fp16") {
    return engine_cache::expected_record(precision, source, environment);
}

// Stores an engine as a finished build would and returns the record handed in.
engine_cache::Record stored(const std::filesystem::path& dir,
                            const std::string& precision = "fp16") {
    engine_cache::Record record = expected(precision);
    record["build_date"] = "2026-12-03T12:00:00";
    record["build_seconds"] = 3.0;
    engine_cache::store(dir, precision, engine_bytes, record);
    return record;
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string as_text(const std::vector<char>& bytes) {
    return {bytes.begin(), bytes.end()};
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("expected record ignores build date") {
    TempDir dir;
    stored(dir.path());
    const auto engine = engine_cache::load_valid(dir.path(), "fp16", expected());
    REQUIRE(engine.has_value());
    CHECK(as_text(*engine) == engine_bytes);
}

TEST_CASE("load_valid none when missing") {
    TempDir dir;
    CHECK_FALSE(engine_cache::load_valid(dir.path(), "fp16", expected()).has_value());
}

TEST_CASE("record mismatch invalid") {
    for (const std::string key :
         {"tensorrt", "gpu", "compute_capability", "cuda_runtime", "source_sha256", "precision"}) {
        CAPTURE(key);
        TempDir dir;
        stored(dir.path());
        engine_cache::Record changed = expected();
        REQUIRE(changed.contains(key));
        changed[key] = "something else";
        CHECK_FALSE(engine_cache::load_valid(dir.path(), "fp16", changed).has_value());
    }
}

TEST_CASE("a record with an extra compared key is invalid") {
    TempDir dir;
    engine_cache::Record record = stored(dir.path());
    record["builder_setting"] = "something";
    engine_cache::store(dir.path(), "fp16", engine_bytes, record);
    CHECK_FALSE(engine_cache::load_valid(dir.path(), "fp16", expected()).has_value());
}

TEST_CASE("engine without record invalid") {
    TempDir dir;
    stored(dir.path());
    std::filesystem::remove(dir.path() / "fp16.engine.json");
    CHECK_FALSE(engine_cache::load_valid(dir.path(), "fp16", expected()).has_value());
}

TEST_CASE("record not an object invalid") {
    for (const std::string content : {"[]", "null", "\"text\"", "{ not json"}) {
        CAPTURE(content);
        TempDir dir;
        stored(dir.path());
        rd_test::write_bytes(dir.path() / "fp16.engine.json", content);
        CHECK_FALSE(engine_cache::load_valid(dir.path(), "fp16", expected()).has_value());
    }
}

TEST_CASE("damaged engine invalid") {
    TempDir dir;
    stored(dir.path());
    rd_test::write_bytes(dir.path() / "fp16.engine", "engine bytes cut sho");
    CHECK_FALSE(engine_cache::load_valid(dir.path(), "fp16", expected()).has_value());
}

TEST_CASE("store leaves no temporary files") {
    TempDir dir;
    stored(dir.path());
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(dir.path())) {
        names.push_back(entry.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    CHECK(names == std::vector<std::string>{"fp16.engine", "fp16.engine.json"});
}

TEST_CASE("store creates the cache folder") {
    TempDir dir;
    stored(dir.path() / "engine_cache");
    CHECK(engine_cache::load_valid(dir.path() / "engine_cache", "fp16", expected()).has_value());
}

TEST_CASE("discard removes the engine and its record") {
    TempDir dir;
    stored(dir.path());
    engine_cache::discard(dir.path(), "fp16");
    CHECK(std::filesystem::is_empty(dir.path()));
    CHECK_NOTHROW(engine_cache::discard(dir.path(), "fp16"));
}

TEST_CASE("each precision has its own engine") {
    TempDir dir;
    stored(dir.path(), "fp16");
    CHECK_FALSE(engine_cache::load_valid(dir.path(), "fp32", expected("fp32")).has_value());
}

// The Python library reads and writes the same files. If one character of the
// record differed, each library would rebuild the other's engine without a
// word.
TEST_CASE("record equals the Python record byte for byte") {
    TempDir dir;
    stored(dir.path());
    const std::string python_text =
        "{\n"
        "  \"precision\": \"fp16\",\n"
        "  \"source_sha256\": \"" + source + "\",\n"
        "  \"gpu\": \"NVIDIA GeForce RTX 3090\",\n"
        "  \"compute_capability\": \"8.6\",\n"
        "  \"tensorrt\": \"11.5.0.63\",\n"
        "  \"cuda_runtime\": \"13.2\",\n"
        "  \"build_date\": \"2026-12-03T12:00:00\",\n"
        "  \"build_seconds\": 3.0,\n"
        "  \"engine_sha256\": \"" + rd_test::sha256_hex(engine_bytes) + "\"\n"
        "}";
    CHECK(read_text(dir.path() / "fp16.engine.json") == python_text);
}

TEST_CASE("a record written by Python is accepted") {
    TempDir dir;
    rd_test::write_bytes(dir.path() / "fp16.engine", engine_bytes);
    // Python's json module may order and space the keys differently; only the
    // values count.
    rd_test::write_bytes(
        dir.path() / "fp16.engine.json",
        "{\"engine_sha256\": \"" + rd_test::sha256_hex(engine_bytes) +
            "\", \"build_seconds\": 12.5, \"build_date\": \"2026-12-18T09:00:00\","
            " \"cuda_runtime\": \"13.2\", \"tensorrt\": \"11.5.0.63\","
            " \"compute_capability\": \"8.6\", \"gpu\": \"NVIDIA GeForce RTX 3090\","
            " \"source_sha256\": \"" + source + "\", \"precision\": \"fp16\"}");
    CHECK(engine_cache::load_valid(dir.path(), "fp16", expected()).has_value());
}

TEST_SUITE_END();
