#include "networks/t_rodnet/cruw.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include <radar_detector/errors.hpp>

#include "bundle_data.hpp"

namespace radar_detector::detail::t_rodnet {

namespace {

using json = nlohmann::json;

// The stored frame: float32 (128 range, 128 azimuth, 2 real/imaginary). The
// network takes a window of 16 frames with real and imaginary in front.
constexpr std::size_t grid_size = 128;
constexpr std::size_t frame_cells = grid_size * grid_size;
constexpr int window = 16;
constexpr std::size_t n_classes = 3;
const std::vector<std::size_t> frame_shape = {grid_size, grid_size, 2};
const std::vector<std::size_t> input_shape = {1, 2, window, grid_size, grid_size};
constexpr std::string_view frame_dtype = "float32";
constexpr std::string_view output_name = "confmaps";

constexpr std::array<std::string_view, 6> postprocessing_keys = {
    "peak_threshold", "ols_threshold", "max_detections", "object_sizes", "range_grid_m",
    "azimuth_grid_rad"};

std::string text_of(const std::vector<std::size_t>& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
    }
    return text + "]";
}

// The name of one class's map among a frame's outputs.
std::string class_map_name(std::size_t class_id) {
    return std::string(output_name) + "." + std::to_string(class_id);
}

double number_of(const json& post, const char* key) {
    const json& value = post.at(key);
    if (!value.is_number()) {
        throw BundleError(std::string("postprocessing ") + key + " must be a number");
    }
    return value.get<double>();
}

std::vector<double> numbers_of(const json& post, const char* key, std::size_t count,
                               const char* what) {
    const json& values = post.at(key);
    const bool numbers = values.is_array() &&
                         std::all_of(values.begin(), values.end(),
                                     [](const json& v) { return v.is_number(); });
    if (!numbers || values.size() != count) {
        throw BundleError(std::string("postprocessing ") + key + " must list " +
                          std::to_string(count) + " numbers" + what + ", not " +
                          (values.is_array() ? std::to_string(values.size()) : values.dump()));
    }
    return values.get<std::vector<double>>();
}

Constants constants_of(const Bundle& bundle) {
    const json& raw = bundle.data().raw;
    const json& input = raw.at("input");
    if (input.at("shape") != json(frame_shape)) {
        throw BundleError("input shape " + input.at("shape").dump() +
                          " is not a CRUW range-azimuth frame " + json(frame_shape).dump());
    }
    if (input.at("dtype") != json(frame_dtype)) {
        throw BundleError("input dtype " + input.at("dtype").dump() + " is not " +
                          std::string(frame_dtype));
    }
    if (bundle.temporal().window != window) {
        throw BundleError("temporal window " + std::to_string(bundle.temporal().window) +
                          " is not T-RODNet's " + std::to_string(window) + " frames");
    }
    if (!raw.at("preprocessing").at("in_graph").empty()) {
        throw BundleError(
            "preprocessing in_graph must be empty: T-RODNet's graph holds no preprocessing");
    }
    const json& post = raw.at("postprocessing");
    std::string missing;
    for (const std::string_view key : postprocessing_keys) {
        if (!post.contains(key)) {
            missing += (missing.empty() ? "" : ", ") + std::string(key);
        }
    }
    if (!missing.empty()) {
        throw BundleError("postprocessing lacks " + missing);
    }

    Constants constants;
    constants.peak_threshold = number_of(post, "peak_threshold");
    constants.ols_threshold = number_of(post, "ols_threshold");
    const json& most = post.at("max_detections");
    if (!most.is_number_integer() || most.get<std::int64_t>() < 1 ||
        most.get<std::int64_t>() > 1'000'000) {
        throw BundleError("postprocessing max_detections must be a whole number of at least 1, not " +
                          most.dump());
    }
    constants.max_detections = most.get<int>();
    constants.object_sizes = numbers_of(post, "object_sizes", n_classes, ", one per class");
    constants.range_grid_m = numbers_of(post, "range_grid_m", grid_size, "");
    constants.azimuth_grid_rad = numbers_of(post, "azimuth_grid_rad", grid_size, "");
    return constants;
}

struct Point {
    std::size_t row = 0;
    std::size_t column = 0;
    float score = 0.0F;
};

// One row of the table of kept points over all classes; an unused row holds -1.
struct Row {
    double class_id = -1.0;
    double row = -1.0;
    double column = -1.0;
    double score = -1.0;
};

class CruwModule final : public NetworkModule {
public:
    explicit CruwModule(const Bundle& bundle) : processing_(constants_of(bundle)) {}

    std::vector<std::size_t> network_input_shape() const override { return input_shape; }

    std::size_t frame_bytes() const override { return frame_cells * 2 * sizeof(float); }

    // The frame as stored, (range, azimuth, real/imaginary), into its slot
    // (1, 2, range, azimuth): real and imaginary in front, no normalisation.
    void preprocess(std::span<const std::byte> frame, std::span<float> slot) const override {
        const std::byte* stored = frame.data();
        float* real = slot.data();
        float* imaginary = slot.data() + frame_cells;
        for (std::size_t cell = 0; cell < frame_cells; ++cell) {
            float pair[2];
            // the caller's memory need not be aligned to a float
            std::memcpy(pair, stored + cell * sizeof(pair), sizeof(pair));
            real[cell] = pair[0];
            imaginary[cell] = pair[1];
        }
    }

    bool frame_is_network_input() const override { return false; }

    // One window position's confidence maps. The network's output is
    // (1, classes, window, range, azimuth), so one position's maps do not lie
    // together; each class's map is given under its own name.
    FrameOutputs frame_outputs(const Outputs& outputs, int position) const override {
        const auto found = outputs.find(output_name);
        if (found == outputs.end()) {
            throw BackendError("the network returned no output '" + std::string(output_name) + "'");
        }
        const OutputView& view = found->second;
        const std::vector<std::size_t>& shape = view.shape;
        if (shape.size() != 5 || shape[0] != 1 || shape[1] != n_classes || shape[2] == 0 ||
            shape[3] != grid_size || shape[4] != grid_size ||
            view.values.size() != n_classes * shape[2] * frame_cells) {
            throw BackendError("the network's output '" + std::string(output_name) + "' has the shape " +
                               text_of(shape) + ", not [1, 3, window, 128, 128]");
        }
        const std::size_t positions = shape[2];
        if (position < 0 || static_cast<std::size_t>(position) >= positions) {
            throw BackendError("the network's output '" + std::string(output_name) + "' holds " +
                               std::to_string(positions) + " window positions; there is no position " +
                               std::to_string(position));
        }
        FrameOutputs share;
        for (std::size_t c = 0; c < n_classes; ++c) {
            const std::size_t offset = (c * positions + static_cast<std::size_t>(position)) * frame_cells;
            share[class_map_name(c)] =
                OutputView{view.values.subspan(offset, frame_cells), {grid_size, grid_size}};
        }
        return share;
    }

    Processed postprocess(const FrameOutputs& outputs, bool keep_candidates) const override {
        std::array<std::span<const float>, n_classes> class_maps;
        for (std::size_t c = 0; c < n_classes; ++c) {
            const auto found = outputs.find(class_map_name(c));
            if (found == outputs.end()) {
                throw BackendError("the frame's outputs lack the confidence map '" +
                                   class_map_name(c) + "'");
            }
            class_maps[c] = found->second.values;
        }
        return processing_.run(class_maps, keep_candidates);
    }

    // maps: combined across windows before post-processing
    OutputKind output_kind() const override { return OutputKind::maps; }

    std::optional<int> window_axis() const override { return 2; }

private:
    Processing processing_;
};

}  // namespace

std::vector<Cell> find_peaks(std::span<const float> confmap, std::size_t rows, std::size_t columns,
                             double threshold) {
    std::vector<Cell> peaks;
    if (rows < 3 || columns < 5 || confmap.size() != rows * columns) {
        return peaks;
    }
    const float limit = static_cast<float>(threshold);
    const float* map = confmap.data();
    for (std::size_t r = 1; r + 1 < rows; ++r) {
        for (std::size_t c = 2; c + 2 < columns; ++c) {
            const float center = map[r * columns + c];
            if (!(center > limit)) {
                continue;
            }
            bool peak = true;
            for (std::size_t nr = r - 1; nr <= r + 1 && peak; ++nr) {
                for (std::size_t nc = c - 2; nc <= c + 2; ++nc) {
                    if ((nr != r || nc != c) && !(center > map[nr * columns + nc])) {
                        peak = false;
                        break;
                    }
                }
            }
            if (peak) {
                peaks.push_back(Cell{r, c});
            }
        }
    }
    return peaks;
}

Processing::Processing(Constants constants) : constants_(std::move(constants)) {
    if (constants_.range_grid_m.empty() || constants_.azimuth_grid_rad.empty() ||
        constants_.object_sizes.empty() || constants_.max_detections < 1) {
        throw std::invalid_argument(
            "T-RODNet's post-processing needs both grids, the object sizes and a positive max_detections");
    }
    const std::size_t n_rows = rows();
    const std::size_t n_columns = columns();
    std::vector<double> sine(n_columns), cosine(n_columns);
    for (std::size_t a = 0; a < n_columns; ++a) {
        sine[a] = std::sin(constants_.azimuth_grid_rad[a]);
        cosine[a] = std::cos(constants_.azimuth_grid_rad[a]);
    }
    x_.resize(n_rows * n_columns);
    y_.resize(n_rows * n_columns);
    s2_.resize(n_rows * n_columns);
    for (std::size_t r = 0; r < n_rows; ++r) {
        for (std::size_t a = 0; a < n_columns; ++a) {
            const std::size_t cell = r * n_columns + a;
            x_[cell] = constants_.range_grid_m[r] * sine[a];
            y_[cell] = constants_.range_grid_m[r] * cosine[a];
            s2_[cell] = x_[cell] * x_[cell] + y_[cell] * y_[cell];
        }
    }
}

Processed Processing::run(std::span<const std::span<const float>> class_maps,
                          bool keep_candidates) const {
    const std::size_t n_rows = rows();
    const std::size_t n_columns = columns();
    if (class_maps.size() != classes()) {
        throw BackendError("the frame has " + std::to_string(class_maps.size()) +
                           " confidence maps, the bundle " + std::to_string(classes()) + " classes");
    }
    const std::size_t most = static_cast<std::size_t>(constants_.max_detections);
    std::vector<Row> table(classes() * most);

    for (std::size_t c = 0; c < classes(); ++c) {
        const std::span<const float> map = class_maps[c];
        if (map.size() != n_rows * n_columns) {
            throw BackendError("a confidence map holds " + std::to_string(map.size()) +
                               " values, the bundle's grids " + std::to_string(n_rows) + " x " +
                               std::to_string(n_columns) + " cells");
        }
        // highest score first; equal scores stay in the order of their cells
        std::vector<Point> remaining;
        for (const Cell& cell : find_peaks(map, n_rows, n_columns, constants_.peak_threshold)) {
            remaining.push_back(Point{cell.row, cell.column, map[cell.row * n_columns + cell.column]});
        }
        std::stable_sort(remaining.begin(), remaining.end(),
                         [](const Point& a, const Point& b) { return a.score > b.score; });

        // Each kept point deletes the remaining points whose object location
        // similarity with it exceeds the threshold. After a deletion the
        // point that moves into the deleted place is not examined in this
        // round, as in the evaluation the accuracy was measured with.
        const double kappa = constants_.object_sizes[c] / 100;
        std::size_t kept = 0;
        while (!remaining.empty() && kept < most) {
            const Point star = remaining.front();
            remaining.erase(remaining.begin());
            table[c * most + kept] = Row{static_cast<double>(c), static_cast<double>(star.row),
                                         static_cast<double>(star.column),
                                         static_cast<double>(star.score)};
            ++kept;
            const std::size_t star_cell = star.row * n_columns + star.column;
            const double x1 = x_[star_cell];
            const double y1 = y_[star_cell];
            const double area = s2_[star_cell] * kappa;
            for (std::size_t i = 0; i < remaining.size(); ++i) {
                const std::size_t cell = remaining[i].row * n_columns + remaining[i].column;
                const double dx = x1 - x_[cell];
                const double dy = y1 - y_[cell];
                if (std::exp(-((dx * dx + dy * dy) / 2 / area)) > constants_.ols_threshold) {
                    remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(i));
                }
            }
        }
    }

    // Rising score with equal scores in their order, then reversed: of equal
    // scores the later row of the table comes first.
    std::stable_sort(table.begin(), table.end(),
                     [](const Row& a, const Row& b) { return a.score < b.score; });
    std::reverse(table.begin(), table.end());
    table.resize(std::min(table.size(), most));

    Processed result;
    Candidates candidates;
    candidates.columns = candidate_columns;
    for (const Row& row : table) {
        if (row.class_id == -1.0) {
            continue;
        }
        const std::size_t r = static_cast<std::size_t>(row.row);
        const std::size_t a = static_cast<std::size_t>(row.column);
        result.detections.push_back(
            Detection{.score = row.score,
                      .class_id = static_cast<int>(row.class_id),
                      .range_m = constants_.range_grid_m[r],
                      .azimuth_deg = constants_.azimuth_grid_rad[a] * (180.0 / std::numbers::pi),
                      .x_m = x_[r * n_columns + a],
                      .y_m = y_[r * n_columns + a]});
        if (keep_candidates) {
            candidates.values.insert(candidates.values.end(),
                                     {row.class_id, row.row, row.column, row.score});
        }
    }
    if (keep_candidates) {
        result.candidates = std::move(candidates);
    }
    return result;
}

std::unique_ptr<NetworkModule> make_cruw_module(const Bundle& bundle) {
    return std::make_unique<CruwModule>(bundle);
}

}  // namespace radar_detector::detail::t_rodnet
