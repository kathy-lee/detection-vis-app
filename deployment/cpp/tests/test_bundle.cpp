#include <doctest/doctest.h>

#include <clocale>
#include <cstdint>
#include <filesystem>
#include <locale>
#include <stdexcept>
#include <string>

#include <radar_detector/bundle.hpp>
#include <radar_detector/errors.hpp>

#include "bundle_data.hpp"
#include "helpers.hpp"
#include "sha256.hpp"

using namespace radar_detector;
using rd_test::bundle_with_fp16;
using rd_test::contains;
using rd_test::json;
using rd_test::make_bundle;
using rd_test::message_of;
using rd_test::TempDir;
using rd_test::write_bundle_json;

namespace {

std::string bundle_error(const std::filesystem::path& folder) {
    return message_of<BundleError>([&] { Bundle::load(folder); });
}

std::string backend_error(const Bundle& bundle, const std::string& precision) {
    return message_of<BackendError>([&] { bundle.artifact_for(precision); });
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("sha256 of a file equals the known value") {
    TempDir dir;
    rd_test::write_bytes(dir.path() / "abc", "abc");
    CHECK(detail::sha256_of_file(dir.path() / "abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST_CASE("loads a valid bundle") {
    TempDir dir;
    const Bundle bundle = Bundle::load(make_bundle(dir.path()));
    CHECK(bundle.network() == "T_FFTRadNet");
    CHECK(bundle.dataset() == "RADIal");
    CHECK(bundle.class_names() == std::vector<std::string>{"vehicle"});
    CHECK(bundle.folder() == dir.path());
    CHECK(bundle.path("model.onnx") == dir.path() / "model.onnx");
    CHECK(bundle.data().raw["input"]["dtype"] == "complex64");
}

TEST_CASE("a bundle tells what a frame must look like") {
    TempDir dir;
    const Bundle bundle = Bundle::load(make_bundle(dir.path()));
    CHECK(bundle.input_shape() == std::vector<std::int64_t>{512, 256, 16});
    CHECK(bundle.input_dtype() == "complex64");
    CHECK(bundle.input_layout() == "range,doppler,receiver");
}

TEST_CASE("a missing bundle.json is named") {
    TempDir dir;
    const std::string message = bundle_error(dir.path());
    CHECK(contains(message, "bundle.json"));
    CHECK(contains(message, "not found"));
}

TEST_CASE("a bundle.json that is not JSON is refused") {
    TempDir dir;
    rd_test::write_bytes(dir.path() / "bundle.json", "{ not json");
    CHECK(contains(bundle_error(dir.path()), "is not valid JSON"));
}

TEST_CASE("unknown format version refused first") {
    TempDir dir;
    make_bundle(dir.path(), {{"bundle_format_version", 99}, {"network", nullptr}});
    CHECK(contains(bundle_error(dir.path()), "format version 99"));
}

TEST_CASE("schema violation refused") {
    TempDir dir;
    make_bundle(dir.path(), {{"outputs", nullptr}});
    CHECK(contains(bundle_error(dir.path()), "outputs"));
}

TEST_CASE("changed file refused") {
    TempDir dir;
    make_bundle(dir.path());
    rd_test::append_bytes(dir.path() / "model.onnx", "x");
    const std::string message = bundle_error(dir.path());
    CHECK(contains(message, "model.onnx"));
    CHECK(contains(message, "checksum"));
}

TEST_CASE("missing listed file refused") {
    TempDir dir;
    make_bundle(dir.path());
    std::filesystem::remove(dir.path() / "model.onnx");
    const std::string message = bundle_error(dir.path());
    CHECK(contains(message, "model.onnx"));
    CHECK(contains(message, "missing"));
}

TEST_CASE("unlisted model refused") {
    // without its entry under files, model.onnx would load without a checksum
    TempDir dir;
    make_bundle(dir.path(), {{"files", json::object()}});
    CHECK(contains(bundle_error(dir.path()), "model.onnx"));
}

TEST_CASE("precision record loads") {
    TempDir dir;
    bundle_with_fp16(dir.path());
    const Bundle bundle = Bundle::load(dir.path());
    CHECK(bundle.data().raw["precision"]["artifacts"]["fp16"]["file"] == "model_fp16.onnx");
}

TEST_CASE("stale precision record refused") {
    // model.onnx exported again after the FP16 file was made: the FP16 file is out of date
    TempDir dir;
    bundle_with_fp16(dir.path(), std::string(64, 'f'));
    const std::string message = bundle_error(dir.path());
    const auto fp16 = message.find("fp16");
    REQUIRE(fp16 != std::string::npos);
    CHECK(message.find("model.onnx", fp16) != std::string::npos);
}

TEST_CASE("precision record file must be listed") {
    TempDir dir;
    json data = bundle_with_fp16(dir.path());
    data["files"].erase("model_fp16.onnx");
    write_bundle_json(dir.path(), data);
    CHECK(contains(bundle_error(dir.path()), "model_fp16.onnx"));
}

TEST_CASE("schema refuses record without fp32_nodes") {
    TempDir dir;
    json data = bundle_with_fp16(dir.path());
    data["precision"]["artifacts"]["fp16"].erase("fp32_nodes");
    write_bundle_json(dir.path(), data);
    CHECK(contains(bundle_error(dir.path()), "fp32_nodes"));
}

TEST_CASE("schema refuses unknown precision key") {
    TempDir dir;
    json data = bundle_with_fp16(dir.path());
    data["precision"]["artifacts"]["fp8"] = data["precision"]["artifacts"]["fp16"];
    write_bundle_json(dir.path(), data);
    CHECK(contains(bundle_error(dir.path()), "fp8"));
}

TEST_CASE("published accuracy loads") {
    TempDir dir;
    json provenance = rd_test::minimal_bundle_json("0")["provenance"];
    provenance["published_accuracy"] = {{"metrics", {{"AP", 81.18}, {"AR", 85.99}}},
                                        {"source", "paper, table 3"},
                                        {"reproduced", true}};
    const Bundle bundle = Bundle::load(make_bundle(dir.path(), {{"provenance", provenance}}));
    CHECK(bundle.data().raw["provenance"]["published_accuracy"]["reproduced"] == true);
}

TEST_CASE("published accuracy needs source") {
    TempDir dir;
    json provenance = rd_test::minimal_bundle_json("0")["provenance"];
    provenance["published_accuracy"] = {{"metrics", {{"AP", 81.18}}}, {"reproduced", true}};
    make_bundle(dir.path(), {{"provenance", provenance}});
    CHECK(contains(bundle_error(dir.path()), "source"));
}

TEST_CASE("artifact_for maps each precision") {
    TempDir dir;
    bundle_with_fp16(dir.path());
    const Bundle bundle = Bundle::load(dir.path());
    CHECK(bundle.artifact_for("fp32") == dir.path() / "model.onnx");
    CHECK(bundle.artifact_for("fp16") == dir.path() / "model_fp16.onnx");
}

TEST_CASE("missing artifact names file and tool") {
    TempDir dir;
    bundle_with_fp16(dir.path());
    const std::string message = backend_error(Bundle::load(dir.path()), "int8");
    CHECK(contains(message, "model_int8.onnx"));
    CHECK(contains(message, "tools.make_precision_models"));
}

TEST_CASE("unknown precision refused") {
    TempDir dir;
    bundle_with_fp16(dir.path());
    CHECK(contains(backend_error(Bundle::load(dir.path()), "fp8"), "fp8"));
}

TEST_CASE("bundle loads under locale de_DE") {
    struct RestoreLocale {
        std::locale cpp = std::locale();
        std::string c = std::setlocale(LC_ALL, nullptr);
        ~RestoreLocale() {
            std::locale::global(cpp);
            std::setlocale(LC_ALL, c.c_str());
        }
    } restore;

    try {
        std::locale::global(std::locale("de_DE.UTF-8"));
    } catch (const std::runtime_error&) {
        MESSAGE("skipped: the locale de_DE.UTF-8 is not installed");
        return;
    }
    // Proof that the decimal comma is in force for the C number functions.
    REQUIRE(std::to_string(0.5) == "0,500000");

    TempDir dir;
    const json temporal = {{"window", 16}, {"stride", 8}, {"covers", "all"},
                           {"combine", "mean"}, {"fill", "none"}, {"frame_period_s", 0.0333}};
    const Bundle bundle = Bundle::load(make_bundle(dir.path(), {{"temporal", temporal}}));
    REQUIRE(bundle.temporal().frame_period_s.has_value());
    CHECK(*bundle.temporal().frame_period_s == doctest::Approx(0.0333));
    CHECK(bundle.temporal().window == 16);
}

TEST_SUITE_END();
