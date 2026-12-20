// T-FFTRadNet's processing on real test frames, against what the Python
// library gave for them. The reference files are written by
//   uv run python -m tools.cpp.reference <bundle>
// and sit beside the bundle, in <bundle>_evaluation/cpp/reference.
#include <doctest/doctest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <radar_detector/bundle.hpp>
#include <radar_detector/types.hpp>

#include "backends/backend.hpp"
#include "networks/module.hpp"
#include "npy.hpp"

using namespace radar_detector;
using namespace radar_detector::detail;
namespace npy = rd_tools::npy;

namespace {

const char* const default_bundle = "T_FFTRadNet_RADIal_Nov-24-2026_22:01:40_in_graph";

// The bundle named by RD_RADIAL_BUNDLE, else the in-graph bundle under
// MODEL_ROOTDIR; empty when neither variable is set.
std::filesystem::path bundle_folder() {
    if (const char* folder = std::getenv("RD_RADIAL_BUNDLE")) {
        return folder;
    }
    if (const char* root = std::getenv("MODEL_ROOTDIR")) {
        return std::filesystem::path(root) / "bundles" / default_bundle;
    }
    return {};
}

std::filesystem::path reference_folder(const std::filesystem::path& bundle) {
    return bundle.parent_path() / (bundle.filename().string() + "_evaluation") / "cpp" / "reference";
}

std::vector<double> doubles(const npy::Array& array) {
    const auto values = array.as<double>();
    return {values.begin(), values.end()};
}

}  // namespace

TEST_SUITE_BEGIN("data");

TEST_CASE("T-FFTRadNet reproduces the Python reference on real frames") {
    const std::filesystem::path bundle_dir = bundle_folder();
    REQUIRE_MESSAGE(!bundle_dir.empty(),
                    "set MODEL_ROOTDIR (as in the repository's .env) or RD_RADIAL_BUNDLE");
    const std::filesystem::path reference = reference_folder(bundle_dir);
    REQUIRE_MESSAGE(std::filesystem::exists(reference / "cases.json"),
                    "no reference files in " << reference.string()
                        << "; write them with: uv run python -m tools.cpp.reference <bundle>");

    const Bundle bundle = Bundle::load(bundle_dir);
    const std::unique_ptr<NetworkModule> module = module_for(bundle);
    std::ifstream in(reference / "cases.json");
    const nlohmann::json listed = nlohmann::json::parse(in);
    REQUIRE(listed["cases"].size() >= 1);

    for (const auto& entry : listed["cases"]) {
        CAPTURE(entry["frame_id"].get<std::int64_t>());
        const auto file = [&](const char* item) {
            return npy::load(reference / entry["files"][item].get<std::string>());
        };

        SUBCASE("the frame goes to the network as it is stored") {
            const npy::Array frame = file("frame");
            const npy::Array preprocessed = file("preprocessed");
            REQUIRE(frame.data.size() == module->frame_bytes());
            REQUIRE(preprocessed.shape == module->network_input_shape());
            std::vector<float> slot(module->frame_bytes() / sizeof(float));
            module->preprocess(frame.data, slot);
            const auto expected = preprocessed.as<float>();
            REQUIRE(expected.size() == slot.size());
            CHECK(std::memcmp(slot.data(), expected.data(), slot.size() * sizeof(float)) == 0);
        }

        SUBCASE("the post-processing gives the same detections and map") {
            const npy::Array detection = file("output.detection");
            const npy::Array segmentation = file("output.segmentation");
            Outputs outputs;
            outputs["detection"] = OutputView{detection.as<float>(), detection.shape};
            outputs["segmentation"] = OutputView{segmentation.as<float>(), segmentation.shape};
            const Processed result = module->postprocess(module->frame_outputs(outputs, 0), true);

            // decode: plain double arithmetic, the same numbers in the same order
            const std::vector<double> decoded = doubles(file("decode"));
            REQUIRE(result.candidates.has_value());
            CHECK(result.candidates->columns == 3);
            CHECK(result.candidates->values == decoded);
            CHECK(result.candidates->values == doubles(file("candidates")));

            // box_nms: rows [range, azimuth, score] of the detections, highest score first
            const std::vector<double> kept = doubles(file("box_nms"));
            REQUIRE(result.detections.size() * 3 == kept.size());
            const std::vector<double> rows = doubles(file("detections"));
            REQUIRE(result.detections.size() * 6 == rows.size());
            for (std::size_t k = 0; k < result.detections.size(); ++k) {
                CAPTURE(k);
                const Detection& d = result.detections[k];
                CHECK(d.range_m == kept[k * 3]);
                CHECK(d.azimuth_deg == kept[k * 3 + 1]);
                CHECK(d.score == kept[k * 3 + 2]);
                CHECK(d.class_id == static_cast<int>(rows[k * 6 + 1]));
                CHECK(d.x_m == doctest::Approx(rows[k * 6 + 4]).epsilon(1e-12));
                CHECK(d.y_m == doctest::Approx(rows[k * 6 + 5]).epsilon(1e-12));
            }

            const npy::Array freespace = file("map.freespace");
            const Map& map = result.maps.at("freespace");
            CHECK(map.shape == freespace.shape);
            CHECK(map.type == Map::Type::boolean);
            const auto bits = freespace.as<std::uint8_t>();
            CHECK(map.data == std::vector<std::uint8_t>(bits.begin(), bits.end()));
        }
    }
}

TEST_SUITE_END();
