// T-RODNet's processing on real CRUW test frames, against what the Python
// library gave for them. The reference files are written by
//   uv run python -m tools.cpp.reference <bundle>
// and sit beside the bundle, in <bundle>_evaluation/cpp/reference.
#include <doctest/doctest.h>

#include <algorithm>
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
#include "networks/t_rodnet/cruw.hpp"
#include "npy.hpp"

using namespace radar_detector;
using namespace radar_detector::detail;
namespace npy = rd_tools::npy;

namespace {

const char* const default_bundle = "T_RODNet_CRUW_Oct-21-2026_10:04:46_eval";
constexpr std::size_t classes = 3, window = 16, grid = 128, cells = grid * grid;

// The bundle named by RD_CRUW_BUNDLE, else the eval bundle under
// MODEL_ROOTDIR; empty when neither variable is set.
std::filesystem::path bundle_folder() {
    if (const char* folder = std::getenv("RD_CRUW_BUNDLE")) {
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

TEST_CASE("T-RODNet reproduces the Python reference on real frames") {
    const std::filesystem::path bundle_dir = bundle_folder();
    REQUIRE_MESSAGE(!bundle_dir.empty(),
                    "set MODEL_ROOTDIR (as in the repository's .env) or RD_CRUW_BUNDLE");
    const std::filesystem::path reference = reference_folder(bundle_dir);
    REQUIRE_MESSAGE(std::filesystem::exists(reference / "cases.json"),
                    "no reference files in " << reference.string()
                        << "; write them with: uv run python -m tools.cpp.reference <bundle>");

    const Bundle bundle = Bundle::load(bundle_dir);
    const std::unique_ptr<NetworkModule> module = module_for(bundle);
    std::ifstream in(reference / "cases.json");
    const nlohmann::json listed = nlohmann::json::parse(in);
    REQUIRE(listed["cases"].size() >= 1);
    const double peak_threshold = listed["postprocessing"]["peak_threshold"].get<double>();

    for (const auto& entry : listed["cases"]) {
        CAPTURE(entry["frame_id"].get<std::int64_t>());
        const auto file = [&](const std::string& item) {
            return npy::load(reference / entry["files"][item].get<std::string>());
        };

        SUBCASE("the frame is laid out in its slot as Python lays it out") {
            const npy::Array frame = file("frame");
            const npy::Array preprocessed = file("preprocessed");
            REQUIRE(frame.data.size() == module->frame_bytes());
            const auto expected = preprocessed.as<float>();
            std::vector<float> slot(expected.size(), -1.0F);
            module->preprocess(frame.data, slot);
            CHECK(std::memcmp(slot.data(), expected.data(), slot.size() * sizeof(float)) == 0);
        }

        SUBCASE("the peaks of each class are the same cells") {
            const npy::Array confmaps = file("output.confmaps");
            REQUIRE(confmaps.shape == std::vector<std::size_t>{classes, grid, grid});
            const auto values = confmaps.as<float>();
            for (std::size_t c = 0; c < classes; ++c) {
                CAPTURE(c);
                const std::vector<t_rodnet::Cell> peaks =
                    t_rodnet::find_peaks(values.subspan(c * cells, cells), grid, grid, peak_threshold);
                const npy::Array expected = file("peaks." + std::to_string(c));
                const auto rows = expected.as<std::int64_t>();
                REQUIRE(peaks.size() * 2 == rows.size());
                for (std::size_t k = 0; k < peaks.size(); ++k) {
                    CHECK(static_cast<std::int64_t>(peaks[k].row) == rows[k * 2]);
                    CHECK(static_cast<std::int64_t>(peaks[k].column) == rows[k * 2 + 1]);
                }
            }
        }

        SUBCASE("the post-processing gives the same detections") {
            // the frame's maps at its position of the network's output (1, 3, 16, 128, 128)
            const npy::Array confmaps = file("output.confmaps");
            REQUIRE(confmaps.shape == std::vector<std::size_t>{classes, grid, grid});
            const auto values = confmaps.as<float>();
            const std::size_t position = entry["position"].get<std::size_t>();
            REQUIRE(position < window);
            std::vector<float> network(classes * window * cells, 0.0F);
            for (std::size_t c = 0; c < classes; ++c) {
                std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(c * cells), cells,
                            network.begin() + static_cast<std::ptrdiff_t>((c * window + position) * cells));
            }
            Outputs outputs;
            outputs["confmaps"] = OutputView{network, {1, classes, window, grid, grid}};
            const Processed result = module->postprocess(
                module->frame_outputs(outputs, static_cast<int>(position)), true);

            // class, cell and score: the same numbers in the same order
            REQUIRE(result.candidates.has_value());
            CHECK(result.candidates->columns == 4);
            CHECK(result.candidates->values == doubles(file("candidates")));
            CHECK(result.maps.empty());

            const std::vector<double> rows = doubles(file("detections"));
            REQUIRE(result.detections.size() * 6 == rows.size());
            for (std::size_t k = 0; k < result.detections.size(); ++k) {
                CAPTURE(k);
                const Detection& d = result.detections[k];
                CHECK(d.score == rows[k * 6]);
                CHECK(d.class_id == static_cast<int>(rows[k * 6 + 1]));
                CHECK(d.range_m == rows[k * 6 + 2]);
                CHECK(d.azimuth_deg == rows[k * 6 + 3]);
                CHECK(d.x_m == doctest::Approx(rows[k * 6 + 4]).epsilon(1e-12));
                CHECK(d.y_m == doctest::Approx(rows[k * 6 + 5]).epsilon(1e-12));
            }
        }
    }
}

TEST_SUITE_END();
