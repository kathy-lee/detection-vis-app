#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

// Shared by T-FFTRadNet's dataset modules: decoding the detection map into
// points, and the suppression of overlapping boxes the evaluation uses.
namespace radar_detector::detail::t_fftradnet {

// A point is three numbers: range in metres, azimuth in degrees, score.
inline constexpr std::size_t point_columns = 3;

struct Grid {
    double range_resolution_m = 0.0;
    double azimuth_resolution_deg = 0.0;
    double stride = 0.0;
    std::array<double, 2> reg_mean = {0.0, 0.0};  // range, azimuth
    std::array<double, 2> reg_std = {0.0, 0.0};
};

// det_map holds three channels of range_cells x azimuth_cells: score, range
// regression, azimuth regression. Returns the points of the cells scoring at
// least `threshold`, in row-major cell order. The score is compared in single
// precision and the position computed in double precision, term for term as
// the Python library does, so the numbers are the same.
std::vector<double> decode(std::span<const float> det_map, std::size_t range_cells,
                           std::size_t azimuth_cells, double threshold, const Grid& grid);

// The points scoring more than score_threshold, highest score first; each
// kept point removes the later ones whose box overlaps its own with an
// intersection over union of at least iou_threshold. A point's box is 1.8 m
// wide, centred on the point, and reaches 4 m away from the sensor. Of points
// with equal scores the later one comes first, so of two that overlap the
// later one is kept.
std::vector<double> box_nms(std::span<const double> points, double score_threshold,
                            double iou_threshold);

}  // namespace radar_detector::detail::t_fftradnet
