#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <span>
#include <string>
#include <vector>

#include <NvInfer.h>
#include <nlohmann/json.hpp>

#include <radar_detector/errors.hpp>
#include <radar_detector/logging.hpp>

#include "backends/engine_cache.hpp"
#include "backends/tensorrt_backend.hpp"
#include "helpers.hpp"

using namespace radar_detector;
using namespace radar_detector::detail;
using rd_test::contains;
using rd_test::message_of;
using rd_test::TempDir;

namespace {

// The two-convolution models of the Python tests: input "input" and output
// "output", both (1, 16, 8, 8).
const std::filesystem::path models = RD_PYTHON_TEST_DATA;
const std::string source(64, 'b');
constexpr std::size_t tiny_values = 1 * 16 * 8 * 8;

bool models_present() {
    if (std::filesystem::exists(models / "tiny_fp32.onnx")) {
        return true;
    }
    MESSAGE("skipped: the tiny test models are not in " << models.string());
    return false;
}

std::unique_ptr<TensorRTBackend> backend(const std::string& precision,
                                         const std::filesystem::path& cache,
                                         bool build_engine = true) {
    return std::make_unique<TensorRTBackend>(models / ("tiny_" + precision + ".onnx"), source,
                                             cache, precision, 0, build_engine);
}

// A fixed input that Python computes to the same float32 values.
std::vector<float> fixed_input() {
    std::vector<float> values(tiny_values);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>((i * 7919) % 1000) / 1000.0f;
    }
    return values;
}

std::vector<float> run_on(TensorRTBackend& backend, const std::vector<float>& input) {
    const std::span<std::byte> memory = backend.input_memory();
    REQUIRE(memory.size() == input.size() * sizeof(float));
    std::memcpy(memory.data(), input.data(), memory.size());
    const Outputs& outputs = backend.run();
    const auto output = outputs.find("output");
    REQUIRE(output != outputs.end());
    return {output->second.values.begin(), output->second.values.end()};
}

nlohmann::json record_in(const std::filesystem::path& cache, const std::string& precision) {
    std::ifstream in(cache / (precision + ".engine.json"));
    return nlohmann::json::parse(in);
}

float largest(const std::vector<float>& values) {
    float result = 0.0f;
    for (float value : values) {
        result = std::max(result, std::abs(value));
    }
    return result;
}

struct QuietLog {
    QuietLog() { set_log_function([](LogLevel, std::string_view) {}); }
    ~QuietLog() { set_log_function(nullptr); }
};

class SilentTensorRTLogger : public nvinfer1::ILogger {
    void log(Severity, const char*) noexcept override {}
};

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("unknown precision refused") {
    TempDir cache;
    const std::string message = message_of<BackendError>([&] {
        TensorRTBackend(models / "tiny_fp32.onnx", source, cache.path(), "fp8", 0, true);
    });
    CHECK(contains(message, "fp8"));
    CHECK(contains(message, "fp32, fp16, int8"));
}

TEST_SUITE_END();

TEST_SUITE_BEGIN("gpu");

TEST_CASE("the environment names this GPU and these libraries") {
    const engine_cache::Environment environment = engine_cache::current_environment(0);
    CHECK_FALSE(environment.gpu.empty());
    CHECK(environment.gpu.find('\0') == std::string::npos);
    CHECK(std::regex_match(environment.compute_capability, std::regex(R"(\d+\.\d+)")));
    CHECK(std::regex_match(environment.cuda_runtime, std::regex(R"(\d+\.\d+)")));
    // The text Python's tensorrt.__version__ gives: major.minor.patch.build.
    CHECK(environment.tensorrt == std::to_string(NV_TENSORRT_MAJOR) + "." +
                                      std::to_string(NV_TENSORRT_MINOR) + "." +
                                      std::to_string(NV_TENSORRT_PATCH) + "." +
                                      std::to_string(NV_TENSORRT_BUILD));
}

TEST_CASE("a GPU that does not exist is refused") {
    const std::string message =
        message_of<EngineError>([] { engine_cache::current_environment(63); });
    CHECK(contains(message, "GPU 63"));
}

TEST_CASE("the engine says its input shape and memory") {
    if (!models_present()) return;
    TempDir cache;
    const auto fp32 = backend("fp32", cache.path());
    CHECK(fp32->input_shape() == std::vector<std::size_t>{1, 16, 8, 8});
    CHECK(fp32->input_memory().size() == tiny_values * sizeof(float));
    CHECK(fp32->options().device_id == 0);
    CHECK_FALSE(fp32->options().tf32);
}

TEST_CASE("fp32 output equals the values of the Python library") {
    if (!models_present()) return;
    TempDir cache;
    const auto fp32 = backend("fp32", cache.path());
    const std::vector<float> output = run_on(*fp32, fixed_input());
    REQUIRE(output.size() == tiny_values);
    // From ONNX Runtime on the CPU for the same input.
    const std::vector<std::pair<std::size_t, float>> python_values = {
        {0, 1.6537598371505737f},   {1, 2.6337931156158447f},  {7, 1.558079481124878f},
        {100, 5.267073631286621f},  {333, 4.508481025695801f}, {500, 4.597117900848389f},
        {777, 4.206081390380859f},  {1023, 1.6566402912139893f},
    };
    for (const auto& [index, value] : python_values) {
        CAPTURE(index);
        CHECK(output[index] == doctest::Approx(value).epsilon(1e-5).scale(1.0));
    }
}

TEST_CASE("fp16 artifact close and finite") {
    if (!models_present()) return;
    TempDir cache;
    const std::vector<float> reference = run_on(*backend("fp32", cache.path()), fixed_input());
    const std::vector<float> output = run_on(*backend("fp16", cache.path()), fixed_input());
    REQUIRE(output.size() == reference.size());
    for (std::size_t i = 0; i < output.size(); ++i) {
        CAPTURE(i);
        REQUIRE(std::isfinite(output[i]));
        REQUIRE(std::abs(output[i] - reference[i]) <= 1e-2f + 1e-2f * std::abs(reference[i]));
    }
}

TEST_CASE("int8 artifact runs close") {
    if (!models_present()) return;
    TempDir cache;
    const std::vector<float> reference = run_on(*backend("fp32", cache.path()), fixed_input());
    const std::vector<float> output = run_on(*backend("int8", cache.path()), fixed_input());
    REQUIRE(output.size() == reference.size());
    float largest_difference = 0.0f;
    for (std::size_t i = 0; i < output.size(); ++i) {
        REQUIRE(std::isfinite(output[i]));
        largest_difference = std::max(largest_difference, std::abs(output[i] - reference[i]));
    }
    CHECK(largest_difference / largest(reference) <= 0.05f);
}

TEST_CASE("second backend uses cache") {
    if (!models_present()) return;
    TempDir cache;
    std::string built;
    {
        const auto first = backend("fp16", cache.path());
        CHECK(first->options().engine == "built");
        REQUIRE(first->options().build_seconds.has_value());
        built = record_in(cache.path(), "fp16").at("build_date").get<std::string>();
        CHECK(std::regex_match(built, std::regex(R"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)")));
    }
    const auto second = backend("fp16", cache.path(), false);
    CHECK(second->options().engine == "cached");
    CHECK_FALSE(second->options().build_seconds.has_value());
    CHECK(record_in(cache.path(), "fp16").at("build_date").get<std::string>() == built);
}

TEST_CASE("the record of a built engine holds the expected keys") {
    if (!models_present()) return;
    TempDir cache;
    backend("fp32", cache.path());
    const nlohmann::json record = record_in(cache.path(), "fp32");
    const engine_cache::Environment environment = engine_cache::current_environment(0);
    CHECK(record.at("precision") == "fp32");
    CHECK(record.at("source_sha256") == source);
    CHECK(record.at("gpu") == environment.gpu);
    CHECK(record.at("tensorrt") == environment.tensorrt);
    CHECK(record.at("cuda_runtime") == environment.cuda_runtime);
    CHECK(record.at("build_seconds").is_number());
    CHECK(record.size() == 9);
}

TEST_CASE("no build refuses missing engine") {
    if (!models_present()) return;
    TempDir cache;
    const std::string message =
        message_of<EngineError>([&] { backend("fp16", cache.path(), false); });
    CHECK(contains(message, "fp16"));
    CHECK(contains(message, "cpp_build_engine"));
    CHECK(contains(message, "--precisions fp16"));
}

TEST_CASE("engine_is_usable tells whether a detector could start without building") {
    if (!models_present()) return;
    TempDir cache;
    CHECK_FALSE(TensorRTBackend::engine_is_usable(source, cache.path(), "fp32", 0));
    backend("fp32", cache.path());
    CHECK(TensorRTBackend::engine_is_usable(source, cache.path(), "fp32", 0));
    CHECK_FALSE(TensorRTBackend::engine_is_usable(std::string(64, 'c'), cache.path(), "fp32", 0));
}

// An engine file that passes its record yet cannot be loaded, as one made by
// another TensorRT build that reports the same version.
TEST_CASE("engine that fails to load is rebuilt") {
    if (!models_present()) return;
    QuietLog quiet;
    TempDir cache;
    engine_cache::store(
        cache.path(), "fp16", "not an engine",
        engine_cache::expected_record("fp16", source, engine_cache::current_environment(0)));
    const auto rebuilt = backend("fp16", cache.path());
    CHECK(rebuilt->options().engine == "built");
    CHECK(run_on(*rebuilt, fixed_input()).size() == tiny_values);
}

TEST_CASE("engine that fails to load without build names the fix") {
    if (!models_present()) return;
    QuietLog quiet;
    TempDir cache;
    engine_cache::store(
        cache.path(), "fp16", "not an engine",
        engine_cache::expected_record("fp16", source, engine_cache::current_environment(0)));
    const std::string message =
        message_of<EngineError>([&] { backend("fp16", cache.path(), false); });
    CHECK(contains(message, "cpp_build_engine"));
    // engine_is_usable only looks; it leaves the files for a person to inspect.
    engine_cache::store(
        cache.path(), "fp16", "not an engine",
        engine_cache::expected_record("fp16", source, engine_cache::current_environment(0)));
    CHECK_FALSE(TensorRTBackend::engine_is_usable(source, cache.path(), "fp16", 0));
    CHECK(std::filesystem::exists(cache.path() / "fp16.engine"));
}

TEST_CASE("a model file that is not ONNX is refused naming the file") {
    QuietLog quiet;
    TempDir dir;
    rd_test::write_bytes(dir.path() / "broken.onnx", "not really onnx");
    const std::string message = message_of<EngineError>([&] {
        TensorRTBackend(dir.path() / "broken.onnx", source, dir.path() / "cache", "fp32", 0, true);
    });
    CHECK(contains(message, "broken.onnx"));
    CHECK_FALSE(std::filesystem::exists(dir.path() / "cache" / "fp32.engine"));
}

TEST_CASE("outputs keep their values until the next run") {
    if (!models_present()) return;
    TempDir cache;
    const auto fp32 = backend("fp32", cache.path());
    const std::vector<float> first_input = fixed_input();
    std::vector<float> second_input = first_input;
    std::reverse(second_input.begin(), second_input.end());

    const std::vector<float> first = run_on(*fp32, first_input);
    const float* first_address = fp32->run().at("output").values.data();
    const std::vector<float> second = run_on(*fp32, second_input);
    const Outputs& outputs = fp32->run();

    // The same memory is used again, and it now holds the second result.
    CHECK(outputs.at("output").values.data() == first_address);
    CHECK(outputs.at("output").shape == std::vector<std::size_t>{1, 16, 8, 8});
    CHECK(first != second);
    CHECK(std::equal(second.begin(), second.end(), outputs.at("output").values.begin()));
    // The same input gives the same output again.
    CHECK(run_on(*fp32, first_input) == first);
}

TEST_CASE("two backends in one process do not disturb each other") {
    if (!models_present()) return;
    TempDir cache;
    const auto one = backend("fp32", cache.path());
    const auto two = backend("fp32", cache.path());
    CHECK(two->options().engine == "cached");
    const std::vector<float> from_one = run_on(*one, fixed_input());
    std::vector<float> other_input = fixed_input();
    std::reverse(other_input.begin(), other_input.end());
    run_on(*two, other_input);
    CHECK(one->run().at("output").values[0] == from_one[0]);
    CHECK(run_on(*two, fixed_input()) == from_one);
}

TEST_CASE("TF32 is off") {
    SilentTensorRTLogger logger;
    const std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    REQUIRE(builder);
    const std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    REQUIRE(config);
    config->setFlag(nvinfer1::BuilderFlag::kTF32);
    apply_build_settings(*config);
    CHECK_FALSE(config->getFlag(nvinfer1::BuilderFlag::kTF32));
}

TEST_SUITE_END();
