// T-RODNet's processing for CRUW: the layout of a frame in its window slot,
// peak finding, and the suppression by location similarity.
#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <radar_detector/bundle.hpp>
#include <radar_detector/errors.hpp>
#include <radar_detector/types.hpp>

#include "backends/backend.hpp"
#include "helpers.hpp"
#include "networks/module.hpp"
#include "networks/t_rodnet/cruw.hpp"
#include "npy.hpp"

using namespace radar_detector;
using namespace radar_detector::detail;
namespace npy = rd_tools::npy;
using rd_test::contains;
using rd_test::json;
using rd_test::TempDir;

namespace {

const std::filesystem::path cases_dir = RD_TEST_CASES_DIR;
constexpr std::size_t grid = 128, window = 16, classes = 3;
constexpr std::size_t cells = grid * grid;

std::vector<double> linspace(double from, double to, std::size_t count) {
    std::vector<double> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = from + (to - from) * static_cast<double>(i) / static_cast<double>(count - 1);
    }
    return values;
}

const std::vector<double> range_grid = linspace(0.8, 25.0, grid);
const std::vector<double> azimuth_grid = linspace(-1.5, 1.5, grid);

json constants() {
    return json{{"peak_threshold", 0.3},      {"ols_threshold", 0.3},
                {"max_detections", 20},       {"object_sizes", {0.5, 1.0, 3.0}},
                {"range_grid_m", range_grid}, {"azimuth_grid_rad", azimuth_grid}};
}

json eval_temporal() {
    return json{{"window", 16}, {"stride", 8}, {"covers", "all"}, {"combine", "mean"}, {"fill", "none"}};
}

// bundle.json of a T-RODNet bundle on CRUW; each key of `changes` replaces a
// top-level entry.
json cruw_overrides(const json& changes = json::object()) {
    json overrides = {{"network", "T_RODNet"},
                      {"dataset", "CRUW"},
                      {"input", {{"shape", {128, 128, 2}}, {"dtype", "float32"}, {"layout", "range,azimuth,real_imag"}}},
                      {"preprocessing", {{"in_graph", json::array()}}},
                      {"postprocessing", constants()},
                      {"temporal", eval_temporal()}};
    for (const auto& [key, value] : changes.items()) {
        overrides[key] = value;
    }
    return overrides;
}

std::unique_ptr<NetworkModule> module_with(const json& changes = json::object()) {
    TempDir dir;
    return module_for(Bundle::load(rd_test::make_bundle(dir.path(), cruw_overrides(changes))));
}

std::string refusal(const json& changes) {
    return rd_test::message_of<BundleError>([&] { module_with(changes); });
}

json without(const char* key) {
    json post = constants();
    post.erase(key);
    return post;
}

json constants_with(const char* key, const json& value) {
    json post = constants();
    post[key] = value;
    return post;
}

struct Peak {
    std::size_t class_id, row, column;
    float score;
};

// The network's output "confmaps" (1, 3, 16, 128, 128): zeros with the given
// peaks at one window position.
struct NetworkOutput {
    std::vector<float> values = std::vector<float>(classes * window * cells, 0.0F);

    NetworkOutput() = default;
    NetworkOutput(const std::vector<Peak>& peaks, std::size_t position) {
        for (const Peak& peak : peaks) {
            values[(peak.class_id * window + position) * cells + peak.row * grid + peak.column] = peak.score;
        }
    }

    Outputs views() const {
        Outputs outputs;
        outputs["confmaps"] = OutputView{values, {1, classes, window, grid, grid}};
        return outputs;
    }
};

constexpr int position = 5;

// The post-processed result of a frame whose confidence maps hold these peaks.
Processed run(const std::vector<Peak>& peaks, const json& changes = json::object()) {
    const auto module = module_with(changes);
    const NetworkOutput output(peaks, position);
    return module->postprocess(module->frame_outputs(output.views(), position), true);
}

// Rows [class, range index, azimuth index] of the candidates.
std::vector<std::vector<double>> places(const Processed& result) {
    std::vector<std::vector<double>> rows;
    const Candidates& c = result.candidates.value();
    for (std::size_t r = 0; r < c.rows(); ++r) {
        rows.push_back({c.values[r * 4], c.values[r * 4 + 1], c.values[r * 4 + 2]});
    }
    return rows;
}

json invented_case(const std::string& name) {
    std::ifstream in(cases_dir / "cases.json");
    return json::parse(in)["cases"][name];
}

std::vector<double> doubles(const std::filesystem::path& file) {
    const npy::Array array = npy::load(cases_dir / file);
    const auto values = array.as<double>();
    return {values.begin(), values.end()};
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("single peak") {
    const Processed result = run({{2, 40, 64, 0.9F}});
    CHECK(result.maps.empty());
    REQUIRE(result.detections.size() == 1);
    const Detection& d = result.detections[0];
    CHECK(d.class_id == 2);
    CHECK(d.score == static_cast<double>(0.9F));
    CHECK(d.range_m == range_grid[40]);
    CHECK(d.azimuth_deg == doctest::Approx(azimuth_grid[64] * 180.0 / 3.14159265358979323846));
    CHECK(d.x_m == doctest::Approx(range_grid[40] * std::sin(azimuth_grid[64])));
    CHECK(d.y_m == doctest::Approx(range_grid[40] * std::cos(azimuth_grid[64])));
    REQUIRE(result.candidates.has_value());
    CHECK(result.candidates->columns == 4);
    CHECK(places(result) == std::vector<std::vector<double>>{{2, 40, 64}});
    CHECK(result.candidates->values[3] == static_cast<double>(0.9F));
}

TEST_CASE("candidates are returned only when asked for") {
    const auto module = module_with();
    const NetworkOutput output({{2, 40, 64, 0.9F}}, position);
    const Processed result = module->postprocess(module->frame_outputs(output.views(), position), false);
    CHECK(result.detections.size() == 1);
    CHECK_FALSE(result.candidates.has_value());
}

TEST_CASE("plateau is not a peak") {
    const Processed result = run({{0, 40, 64, 0.9F}, {0, 40, 65, 0.9F}});
    CHECK(result.detections.empty());
    CHECK(result.candidates->rows() == 0);
    CHECK(result.candidates->columns == 4);
}

TEST_CASE("border ignored") {
    CHECK(run({{0, 0, 64, 0.9F}, {1, 40, 1, 0.9F}, {2, 40, 126, 0.9F}, {0, 127, 64, 0.9F}})
              .detections.empty());
    // the first and the last cell that count
    CHECK(run({{0, 1, 2, 0.9F}, {1, 126, 125, 0.9F}}).detections.size() == 2);
}

TEST_CASE("threshold is strict") {
    // the map is single precision and so is the comparison: the float nearest
    // to 0.3 is a little over 0.3, yet it does not count as over the threshold
    CHECK(run({{0, 40, 64, 0.3F}}).detections.empty());
    CHECK(run({{0, 40, 64, 0.30001F}}).detections.size() == 1);
}

TEST_CASE("scores above one kept") {
    const Processed result = run({{1, 40, 64, 1.7F}});
    REQUIRE(result.detections.size() == 1);
    CHECK(result.detections[0].score == static_cast<double>(1.7F));
}

TEST_CASE("at most twenty") {
    std::vector<Peak> peaks;
    for (std::size_t c = 0; c < 3; ++c) {
        std::size_t i = 0;
        for (const std::size_t r : {10, 30, 50, 70, 90}) {
            for (const std::size_t a : {20, 100}) {
                peaks.push_back({c, r, a, 0.4F + 0.01F * static_cast<float>(10 * c + i)});
                ++i;
            }
        }
    }
    const Processed result = run(peaks);
    CHECK(result.detections.size() == 20);
    CHECK(result.candidates->rows() == 20);
    for (std::size_t k = 1; k < result.detections.size(); ++k) {
        CHECK(result.detections[k - 1].score >= result.detections[k].score);
    }
}

TEST_CASE("nms skips the entry after a deletion") {
    // four car peaks on one row, 5 columns apart: neighbours overlap (OLS about 0.79), two apart
    // still overlap (about 0.39), three apart do not (about 0.12). The first peak deletes the
    // second; the loop then skips the third and keeps the fourth; the third, next in line,
    // deletes the fourth. A plain suppression would keep the first and the fourth instead.
    const Processed result =
        run({{2, 40, 50, 0.9F}, {2, 40, 55, 0.8F}, {2, 40, 60, 0.7F}, {2, 40, 65, 0.6F}});
    CHECK(places(result) == std::vector<std::vector<double>>{{2, 40, 50}, {2, 40, 60}});
}

TEST_CASE("equal scores across classes come last class first") {
    const Processed result = run({{0, 20, 30, 0.8F}, {1, 60, 90, 0.8F}, {2, 100, 60, 0.8F}});
    CHECK(places(result) == std::vector<std::vector<double>>{{2, 100, 60}, {1, 60, 90}, {0, 20, 30}});
}

TEST_CASE("preprocess layout") {
    const auto module = module_with();
    CHECK(module->frame_bytes() == cells * 2 * sizeof(float));
    CHECK_FALSE(module->frame_is_network_input());
    // the frame as stored: (range, azimuth, real/imaginary)
    std::vector<float> frame(cells * 2);
    for (std::size_t i = 0; i < frame.size(); ++i) {
        frame[i] = static_cast<float>(i % 977) - 400.0F;
    }
    std::vector<float> slot(cells * 2, -1.0F);
    module->preprocess(std::as_bytes(std::span<const float>(frame)), slot);
    // the slot: (real/imaginary, range, azimuth)
    bool equal = true;
    for (std::size_t cell = 0; cell < cells; ++cell) {
        equal = equal && slot[cell] == frame[cell * 2] && slot[cells + cell] == frame[cell * 2 + 1];
    }
    CHECK(equal);
}

TEST_CASE("preprocess reads a frame that is not aligned") {
    const auto module = module_with();
    std::vector<float> frame(cells * 2);
    for (std::size_t i = 0; i < frame.size(); ++i) {
        frame[i] = static_cast<float>(i % 13);
    }
    std::vector<std::byte> shifted(frame.size() * sizeof(float) + 1);
    std::memcpy(shifted.data() + 1, frame.data(), frame.size() * sizeof(float));
    std::vector<float> slot(cells * 2, -1.0F);
    module->preprocess(std::span<const std::byte>(shifted).subspan(1), slot);
    CHECK(slot[7] == frame[14]);
    CHECK(slot[cells + 7] == frame[15]);
}

TEST_CASE("frame outputs picks one position") {
    const auto module = module_with();
    NetworkOutput output;
    for (std::size_t i = 0; i < output.values.size(); ++i) {
        output.values[i] = static_cast<float>(i % 1009);
    }
    const FrameOutputs share = module->frame_outputs(output.views(), position);
    REQUIRE(share.size() == classes);
    std::size_t c = 0;
    for (const auto& [name, view] : share) {   // one map per class, in class order
        CAPTURE(name);
        CHECK(view.shape == std::vector<std::size_t>{grid, grid});
        REQUIRE(view.values.size() == cells);
        CHECK(view.values.data() == output.values.data() + (c * window + position) * cells);
        ++c;
    }
}

TEST_CASE("module registered") {
    const auto module = module_with();
    CHECK(module->output_kind() == OutputKind::maps);
    CHECK(module->window_axis() == 2);
    CHECK(module->network_input_shape() == std::vector<std::size_t>{1, 2, 16, 128, 128});
}

TEST_CASE("the stream setting is accepted too") {
    const json stream = {{"window", 16}, {"stride", 1}, {"covers", {15}}, {"fill", "none"}};
    CHECK(refusal({{"temporal", stream}}).empty());
    CHECK(module_with({{"temporal", stream}}) != nullptr);
}

TEST_CASE("validate refuses") {
    const json input4 = {{"shape", {128, 128, 4}}, {"dtype", "float32"}, {"layout", "x"}};
    CHECK(contains(refusal({{"input", input4}}), "CRUW range-azimuth frame"));
    const json half = {{"shape", {128, 128, 2}}, {"dtype", "float16"}, {"layout", "x"}};
    CHECK(contains(refusal({{"input", half}}), "float32"));
    const json eight = {{"window", 8}, {"stride", 4}, {"covers", "all"}, {"combine", "mean"}, {"fill", "none"}};
    CHECK(contains(refusal({{"temporal", eight}}), "16 frames"));
    CHECK(contains(refusal({{"temporal", nullptr}}), "16 frames"));
    for (const char* key : {"peak_threshold", "ols_threshold", "max_detections", "object_sizes",
                            "range_grid_m", "azimuth_grid_rad"}) {
        CAPTURE(key);
        const std::string message = refusal({{"postprocessing", without(key)}});
        CHECK(contains(message, "postprocessing lacks"));
        CHECK(contains(message, key));
    }
    std::vector<double> short_grid(range_grid.begin(), range_grid.begin() + 127);
    CHECK(contains(refusal({{"postprocessing", constants_with("range_grid_m", short_grid)}}),
                   "range_grid_m must list 128 numbers"));
    std::vector<double> long_grid = azimuth_grid;
    long_grid.push_back(1.6);
    CHECK(contains(refusal({{"postprocessing", constants_with("azimuth_grid_rad", long_grid)}}),
                   "azimuth_grid_rad must list 128 numbers"));
    CHECK(contains(refusal({{"postprocessing", constants_with("object_sizes", {0.5, 1.0})}}),
                   "object_sizes must list 3 numbers"));
    CHECK(contains(refusal({{"postprocessing", constants_with("max_detections", 0)}}), "max_detections"));
    CHECK(contains(refusal({{"postprocessing", constants_with("peak_threshold", "high")}}),
                   "peak_threshold"));
    CHECK(contains(refusal({{"preprocessing", {{"in_graph", {"layout"}}}}}), "in_graph must be empty"));
}

TEST_CASE("a missing or misshapen network output is named") {
    const auto module = module_with();
    const Outputs none;
    CHECK(contains(rd_test::message_of<BackendError>([&] { module->frame_outputs(none, 0); }),
                   "confmaps"));
    const std::vector<float> small(3 * 16 * 4 * 4, 0.0F);
    Outputs outputs;
    outputs["confmaps"] = OutputView{small, {1, 3, 16, 4, 4}};
    CHECK(contains(rd_test::message_of<BackendError>([&] { module->frame_outputs(outputs, 0); }),
                   "confmaps"));
    const NetworkOutput good;
    CHECK(contains(rd_test::message_of<BackendError>([&] { module->frame_outputs(good.views(), 16); }),
                   "position 16"));
}

TEST_CASE("the invented peaks case gives what the Python peak finding gives") {
    const json listed = invented_case("cruw_peaks");
    const npy::Array confmap = npy::load(cases_dir / listed["inputs"]["confmap"].get<std::string>());
    REQUIRE(confmap.shape.size() == 2);
    const std::vector<t_rodnet::Cell> peaks = t_rodnet::find_peaks(
        confmap.as<float>(), confmap.shape[0], confmap.shape[1],
        listed["constants"]["peak_threshold"].get<double>());
    const npy::Array expected = npy::load(cases_dir / listed["expected"]["peaks"].get<std::string>());
    const auto cellsof = expected.as<std::int64_t>();
    REQUIRE(peaks.size() * 2 == cellsof.size());
    REQUIRE(peaks.size() == 3);
    for (std::size_t k = 0; k < peaks.size(); ++k) {
        CHECK(static_cast<std::int64_t>(peaks[k].row) == cellsof[k * 2]);
        CHECK(static_cast<std::int64_t>(peaks[k].column) == cellsof[k * 2 + 1]);
    }
}

TEST_CASE("the invented post-processing case gives what the Python processing gives") {
    // maps of 16 x 20 cells: the sizes come from the arrays and the constants
    const json listed = invented_case("cruw_postprocess");
    const json& c = listed["constants"];
    t_rodnet::Constants constants;
    constants.peak_threshold = c["peak_threshold"].get<double>();
    constants.ols_threshold = c["ols_threshold"].get<double>();
    constants.max_detections = c["max_detections"].get<int>();
    constants.object_sizes = c["object_sizes"].get<std::vector<double>>();
    constants.range_grid_m = c["range_grid_m"].get<std::vector<double>>();
    constants.azimuth_grid_rad = c["azimuth_grid_rad"].get<std::vector<double>>();
    const t_rodnet::Processing processing(constants);

    const npy::Array confmaps = npy::load(cases_dir / listed["inputs"]["confmaps"].get<std::string>());
    REQUIRE(confmaps.shape == std::vector<std::size_t>{3, 16, 20});
    const std::span<const float> values = confmaps.as<float>();
    const std::vector<std::span<const float>> class_maps = {
        values.subspan(0, 320), values.subspan(320, 320), values.subspan(640, 320)};
    const Processed result = processing.run(class_maps, true);

    // class, cell and score are the same numbers
    CHECK(result.candidates->columns == 4);
    CHECK(result.candidates->values == doubles(listed["expected"]["candidates"].get<std::string>()));

    const std::vector<double> expected = doubles(listed["expected"]["detections"].get<std::string>());
    REQUIRE(result.detections.size() * 6 == expected.size());
    REQUIRE(result.detections.size() == 4);
    for (std::size_t k = 0; k < result.detections.size(); ++k) {
        CAPTURE(k);
        const Detection& d = result.detections[k];
        const double* row = &expected[k * 6];
        CHECK(d.score == row[0]);
        CHECK(d.class_id == static_cast<int>(row[1]));
        CHECK(d.range_m == row[2]);
        CHECK(d.azimuth_deg == row[3]);
        CHECK(d.x_m == doctest::Approx(row[4]).epsilon(1e-12));
        CHECK(d.y_m == doctest::Approx(row[5]).epsilon(1e-12));
    }
}

TEST_SUITE_END();
