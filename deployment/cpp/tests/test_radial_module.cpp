#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/errors.hpp>
#include <radar_detector/types.hpp>

#include "backends/backend.hpp"
#include "helpers.hpp"
#include "networks/module.hpp"
#include "networks/t_fftradnet/common.hpp"
#include "npy.hpp"

using namespace radar_detector;
using namespace radar_detector::detail;
namespace npy = rd_tools::npy;
using rd_test::json;
using rd_test::TempDir;

namespace {

const std::filesystem::path cases_dir = RD_TEST_CASES_DIR;
const double reg_mean[2] = {0.4048094369863972, 0.3997392847799934};

json constants() {
    return json::parse(R"({
        "candidate_threshold": 0.05, "score_threshold": 0.2, "nms_iou": 0.05,
        "freespace_threshold": 0.5,
        "grid": {"range_resolution_m": 0.201171875, "azimuth_resolution_deg": 0.2, "stride": 4,
                 "reg_mean": [0.4048094369863972, 0.3997392847799934],
                 "reg_std": [0.6968599580482511, 0.6942950877813826]}
    })");
}

json in_graph_preprocessing() { return json{{"in_graph", {"layout", "normalize"}}}; }

// The module of a small bundle with the given post-processing constants; each
// key of `overrides` replaces a top-level entry of bundle.json.
std::unique_ptr<NetworkModule> module_with(const json& postprocessing,
                                           json overrides = json::object()) {
    TempDir dir;
    if (!overrides.contains("preprocessing")) {
        overrides["preprocessing"] = in_graph_preprocessing();
    }
    overrides["postprocessing"] = postprocessing;
    return module_for(Bundle::load(rd_test::make_bundle(dir.path(), overrides)));
}

std::string refusal(const json& postprocessing, const json& overrides = json::object()) {
    return rd_test::message_of<BundleError>([&] { module_with(postprocessing, overrides); });
}

// The two outputs of the network for one frame, owned here.
struct NetworkOutputs {
    std::vector<float> detection, segmentation;
    std::vector<std::size_t> detection_shape, segmentation_shape;

    Outputs views() const {
        Outputs outputs;
        outputs["detection"] = OutputView{detection, detection_shape};
        outputs["segmentation"] = OutputView{segmentation, segmentation_shape};
        return outputs;
    }
};

struct Peak {
    std::size_t range_cell, azimuth_cell;
    float score;
};

// All zeros in the shapes of the real network, with the given scores set.
NetworkOutputs outputs_with(const std::vector<Peak>& peaks = {}) {
    NetworkOutputs out;
    out.detection_shape = {1, 3, 128, 224};
    out.segmentation_shape = {1, 1, 256, 224};
    out.detection.assign(3 * 128 * 224, 0.0F);
    out.segmentation.assign(256 * 224, 0.0F);
    for (const Peak& peak : peaks) {
        out.detection[peak.range_cell * 224 + peak.azimuth_cell] = peak.score;
    }
    return out;
}

std::vector<double> doubles(const std::filesystem::path& file) {
    const npy::Array array = npy::load(cases_dir / file);
    const auto values = array.as<double>();
    return {values.begin(), values.end()};
}

json invented_case(const std::string& name) {
    std::ifstream in(cases_dir / "cases.json");
    return json::parse(in)["cases"][name];
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("empty map gives no detections") {
    const auto module = module_with(constants());
    const NetworkOutputs out = outputs_with();
    const Processed result = module->postprocess(module->frame_outputs(out.views(), 0), true);
    CHECK(result.detections.empty());
    REQUIRE(result.candidates.has_value());
    CHECK(result.candidates->columns == 3);
    CHECK(result.candidates->rows() == 0);
    const Map& freespace = result.maps.at("freespace");
    CHECK(freespace.shape == std::vector<std::size_t>{256, 224});
    CHECK(freespace.type == Map::Type::boolean);
    CHECK(freespace.data.size() == 256 * 224);
}

TEST_CASE("single peak position") {
    const auto module = module_with(constants());
    const NetworkOutputs out = outputs_with({{10, 112, 0.9F}});
    const Processed result = module->postprocess(module->frame_outputs(out.views(), 0), false);
    REQUIRE(result.detections.size() == 1);
    const Detection& d = result.detections[0];
    const double range_m = 10 * 4 * 0.201171875 + reg_mean[0];
    const double azimuth = 0 * 4 * 0.2 + reg_mean[1];
    const double rad = azimuth * (M_PI / 180.0);
    CHECK(d.class_id == 0);
    CHECK(d.score == doctest::Approx(0.9).epsilon(1e-6));
    CHECK(d.range_m == doctest::Approx(range_m).epsilon(1e-12));
    CHECK(d.azimuth_deg == doctest::Approx(azimuth).epsilon(1e-12));
    CHECK(d.x_m == doctest::Approx(range_m * std::sin(rad)).epsilon(1e-12));
    CHECK(d.y_m == doctest::Approx(range_m * std::cos(rad)).epsilon(1e-12));
}

TEST_CASE("nms keeps highest of overlapping") {
    // neighbouring range cells are 0.8 m apart: their 4 x 1.8 m boxes overlap
    const auto module = module_with(constants());
    const NetworkOutputs out = outputs_with({{10, 112, 0.8F}, {11, 112, 0.9F}});
    const Processed result = module->postprocess(module->frame_outputs(out.views(), 0), true);
    CHECK(result.candidates->rows() == 2);
    REQUIRE(result.detections.size() == 1);
    CHECK(result.detections[0].score == doctest::Approx(0.9).epsilon(1e-6));
}

TEST_CASE("score threshold is strict") {
    // double rows: the float nearest to 0.2 is slightly above 0.2 and would rightly pass
    const std::vector<double> points = {10.0, 0.0, 0.2, 30.0, 0.0, 0.3};
    CHECK(t_fftradnet::box_nms(points, 0.2, 0.05) == std::vector<double>{30.0, 0.0, 0.3});
}

TEST_CASE("freespace is sigmoid at half") {
    const auto module = module_with(constants());
    NetworkOutputs out = outputs_with();
    out.segmentation[0] = -0.1F;
    const Processed result = module->postprocess(module->frame_outputs(out.views(), 0), false);
    const Map& freespace = result.maps.at("freespace");
    CHECK(freespace.data[0] == 0);
    CHECK(freespace.data[1] == 1);
}

TEST_CASE("candidates are returned only when asked") {
    const auto module = module_with(constants());
    const NetworkOutputs out = outputs_with({{10, 112, 0.9F}});
    CHECK_FALSE(module->postprocess(module->frame_outputs(out.views(), 0), false).candidates.has_value());
    CHECK(module->postprocess(module->frame_outputs(out.views(), 0), true).candidates->rows() == 1);
}

TEST_CASE("equal scores keep the later candidate") {
    const json listed = invented_case("radial_nms_equal_scores");
    const std::vector<double> points = doubles(listed["inputs"]["points"].get<std::string>());
    const std::vector<double> kept = t_fftradnet::box_nms(
        points, listed["constants"]["score_threshold"].get<double>(),
        listed["constants"]["nms_iou"].get<double>());
    CHECK(kept == doubles(listed["expected"]["kept"].get<std::string>()));
    // the first two rows share the top score and overlap; the second one stays
    CHECK(points[2] == points[5]);
    CHECK(std::vector<double>(kept.begin(), kept.begin() + 3) ==
          std::vector<double>(points.begin() + 3, points.begin() + 6));
}

TEST_CASE("the invented case gives what the Python processing gives") {
    const json listed = invented_case("radial_postprocess");
    const auto module = module_with(listed["constants"]);
    const npy::Array detection = npy::load(cases_dir / listed["inputs"]["detection"].get<std::string>());
    const npy::Array segmentation =
        npy::load(cases_dir / listed["inputs"]["segmentation"].get<std::string>());
    Outputs outputs;
    outputs["detection"] = OutputView{detection.as<float>(), detection.shape};
    outputs["segmentation"] = OutputView{segmentation.as<float>(), segmentation.shape};
    const Processed result = module->postprocess(module->frame_outputs(outputs, 0), true);

    // the decoded points are plain double arithmetic and must be the same numbers
    CHECK(result.candidates->values == doubles(listed["expected"]["candidates"].get<std::string>()));

    const std::vector<double> expected = doubles(listed["expected"]["detections"].get<std::string>());
    REQUIRE(result.detections.size() * 6 == expected.size());
    REQUIRE(result.detections.size() == 3);
    for (std::size_t k = 0; k < result.detections.size(); ++k) {
        const Detection& d = result.detections[k];
        const double* row = &expected[k * 6];
        CHECK(d.score == row[0]);
        CHECK(d.class_id == static_cast<int>(row[1]));
        CHECK(d.range_m == row[2]);
        CHECK(d.azimuth_deg == row[3]);
        CHECK(d.x_m == doctest::Approx(row[4]).epsilon(1e-12));
        CHECK(d.y_m == doctest::Approx(row[5]).epsilon(1e-12));
    }

    const npy::Array freespace = npy::load(cases_dir / listed["expected"]["freespace"].get<std::string>());
    const Map& map = result.maps.at("freespace");
    CHECK(map.shape == freespace.shape);
    const auto bits = freespace.as<std::uint8_t>();
    CHECK(map.data == std::vector<std::uint8_t>(bits.begin(), bits.end()));
}

TEST_CASE("the frame is the network input") {
    const auto module = module_with(constants());
    CHECK(module->network_input_shape() == std::vector<std::size_t>{1, 512, 256, 16, 2});
    CHECK(module->frame_bytes() == std::size_t{512} * 256 * 16 * 8);
    CHECK(module->frame_is_network_input());
    CHECK(module->output_kind() == OutputKind::detections);
    CHECK_FALSE(module->window_axis().has_value());

    std::vector<float> frame(module->frame_bytes() / sizeof(float));
    for (std::size_t i = 0; i < frame.size(); ++i) {
        frame[i] = static_cast<float>(i % 1000) - 500.0F;
    }
    std::vector<float> slot(frame.size(), 0.0F);
    module->preprocess(std::as_bytes(std::span<const float>(frame)), slot);
    CHECK(slot == frame);
}

TEST_CASE("a bundle without in-graph layout is refused") {
    const std::string message = refusal(constants(), json{{"preprocessing", {{"in_graph", json::array()}}}});
    CHECK(rd_test::contains(message, "layout"));
    CHECK(rd_test::contains(message, "C++ library"));
}

TEST_CASE("a bundle with only the layout in the graph is refused") {
    const std::string message = refusal(constants(), json{{"preprocessing", {{"in_graph", {"layout"}}}}});
    CHECK(rd_test::contains(message, "normalize"));
}

TEST_CASE("normalisation constants beside an in-graph normalisation are refused") {
    json preprocessing = in_graph_preprocessing();
    preprocessing["input_mean"] = std::vector<double>(32, 0.0);
    const std::string message = refusal(constants(), json{{"preprocessing", preprocessing}});
    CHECK(rd_test::contains(message, "input_mean"));
}

TEST_CASE("another input shape is refused") {
    const json input = {{"shape", {512, 256, 8}}, {"dtype", "complex64"}, {"layout", "range,doppler,receiver"}};
    CHECK(rd_test::contains(refusal(constants(), json{{"input", input}}), "[512,256,8]"));
}

TEST_CASE("a missing post-processing constant is named") {
    json post = constants();
    post.erase("nms_iou");
    post["grid"].erase("reg_std");
    const std::string message = refusal(post);
    CHECK(rd_test::contains(message, "nms_iou"));
    CHECK(rd_test::contains(message, "grid.reg_std"));
}

TEST_CASE("a freespace threshold of 1 is refused") {
    json post = constants();
    post["freespace_threshold"] = 1.0;
    CHECK(rd_test::contains(refusal(post), "freespace_threshold"));
}

TEST_CASE("an unknown network is refused") {
    const std::string message = refusal(constants(), json{{"network", "SomeNet"}});
    CHECK(rd_test::contains(message, "no processing module for network 'SomeNet' on dataset 'RADIal'"));
}

TEST_CASE("a missing network output is named") {
    const auto module = module_with(constants());
    const NetworkOutputs out = outputs_with();
    Outputs outputs = out.views();
    outputs.erase("segmentation");
    const std::string message = rd_test::message_of<BackendError>(
        [&] { module->postprocess(module->frame_outputs(outputs, 0), false); });
    CHECK(rd_test::contains(message, "segmentation"));
}

TEST_SUITE_END();
