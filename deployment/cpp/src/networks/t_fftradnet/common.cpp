#include "networks/t_fftradnet/common.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace radar_detector::detail::t_fftradnet {

namespace {

constexpr double box_length_m = 4.0;
constexpr double box_width_m = 1.8;

struct Box {
    double x1, y1, x2, y2;
};

Box box_of(double range_m, double azimuth_deg) {
    const double rad = azimuth_deg * (std::numbers::pi / 180.0);
    const double x = std::sin(rad) * range_m;
    const double y = std::cos(rad) * range_m;
    return {x - box_width_m / 2, y, x + box_width_m / 2, y + box_length_m};
}

double iou(const Box& a, const Box& b) {
    const double inter = std::max(std::min(a.x2, b.x2) - std::max(a.x1, b.x1), 0.0) *
                         std::max(std::min(a.y2, b.y2) - std::max(a.y1, b.y1), 0.0);
    const double area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const double area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter);
}

}  // namespace

std::vector<double> decode(std::span<const float> det_map, std::size_t range_cells,
                           std::size_t azimuth_cells, double threshold, const Grid& grid) {
    const std::size_t cells = range_cells * azimuth_cells;
    const float* score = det_map.data();
    const float* reg_range = score + cells;
    const float* reg_azimuth = reg_range + cells;
    const auto limit = static_cast<float>(threshold);
    const double half_width = static_cast<double>(azimuth_cells) / 2;

    std::vector<double> points;
    for (std::size_t r = 0; r < range_cells; ++r) {
        for (std::size_t a = 0; a < azimuth_cells; ++a) {
            const std::size_t cell = r * azimuth_cells + a;
            if (!(score[cell] >= limit)) {
                continue;
            }
            const double range_m = static_cast<double>(r) * grid.stride * grid.range_resolution_m +
                                   static_cast<double>(reg_range[cell]) * grid.reg_std[0] +
                                   grid.reg_mean[0];
            const double azimuth_deg =
                (static_cast<double>(a) - half_width) * grid.stride * grid.azimuth_resolution_deg +
                static_cast<double>(reg_azimuth[cell]) * grid.reg_std[1] + grid.reg_mean[1];
            points.push_back(range_m);
            points.push_back(azimuth_deg);
            points.push_back(static_cast<double>(score[cell]));
        }
    }
    return points;
}

std::vector<double> box_nms(std::span<const double> points, double score_threshold,
                            double iou_threshold) {
    const std::size_t count = points.size() / point_columns;
    const auto score_of = [&](std::size_t i) { return points[i * point_columns + 2]; };

    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < count; ++i) {
        if (score_of(i) > score_threshold) {
            order.push_back(i);
        }
    }
    // Rising score with equal scores in their order, then reversed: of two
    // points with the same score the later one comes first. This is what the
    // Python library's sort amounts to when it keeps equal scores in order.
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return score_of(a) < score_of(b); });
    std::reverse(order.begin(), order.end());

    std::vector<Box> boxes;
    boxes.reserve(order.size());
    for (const std::size_t i : order) {
        boxes.push_back(box_of(points[i * point_columns], points[i * point_columns + 1]));
    }

    std::vector<char> removed(order.size(), 0);
    std::vector<double> kept;
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        const double* row = &points[order[i] * point_columns];
        kept.insert(kept.end(), row, row + point_columns);
        for (std::size_t j = i + 1; j < order.size(); ++j) {
            // written as the negation of "stays", so that an overlap that is
            // not a number removes the point, as in the Python library
            if (!removed[j] && !(iou(boxes[i], boxes[j]) < iou_threshold)) {
                removed[j] = 1;
            }
        }
    }
    return kept;
}

}  // namespace radar_detector::detail::t_fftradnet
