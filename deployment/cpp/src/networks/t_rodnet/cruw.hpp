#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include <radar_detector/bundle.hpp>

#include "networks/module.hpp"

// T-RODNet on CRUW: chirp 0 of each range-azimuth frame in, 16 frames per
// window; per frame, three raw confidence maps (pedestrian, cyclist, car)
// out, turned into points.
namespace radar_detector::detail::t_rodnet {

struct Cell {
    std::size_t row = 0;     // range index
    std::size_t column = 0;  // azimuth index

    bool operator==(const Cell&) const = default;
};

// The peaks of one confidence map of rows x columns cells, in row-major
// order: the cells over `threshold` that are strictly greater than the other
// 14 cells of their 3 x 5 (range x azimuth) neighbourhood. The outermost row
// on each side and the two outermost columns on each side hold no peak. The
// map is single precision and so are the comparisons, the one with the
// threshold included, as in the Python library.
std::vector<Cell> find_peaks(std::span<const float> confmap, std::size_t rows, std::size_t columns,
                             double threshold);

struct Constants {
    double peak_threshold = 0.0;
    double ols_threshold = 0.0;            // object location similarity over which a point is suppressed
    int max_detections = 0;                // per class before, and over all classes after
    std::vector<double> object_sizes;      // one per class
    std::vector<double> range_grid_m;      // one per row
    std::vector<double> azimuth_grid_rad;  // one per column
};

// A candidate is four numbers: class, range index, azimuth index, score.
inline constexpr std::size_t candidate_columns = 4;

// The post-processing of one frame's confidence maps with one set of
// constants. The sizes of the maps are those of the two grids, and there is
// one map per object size.
class Processing {
public:
    // Throws std::invalid_argument if a grid or the object sizes are empty or
    // max_detections is not positive.
    explicit Processing(Constants constants);

    std::size_t rows() const { return constants_.range_grid_m.size(); }
    std::size_t columns() const { return constants_.azimuth_grid_rad.size(); }
    std::size_t classes() const { return constants_.object_sizes.size(); }
    double peak_threshold() const { return constants_.peak_threshold; }

    // class_maps: one raw confidence map (no sigmoid) per class, rows x
    // columns. Per class the peaks are suppressed by location similarity,
    // highest score first; the detections are the max_detections highest over
    // all classes, highest score first, of equal scores the later class and
    // the later kept point first. Throws BackendError if the maps are not
    // those sizes.
    Processed run(std::span<const std::span<const float>> class_maps, bool keep_candidates) const;

private:
    Constants constants_;
    std::vector<double> x_;   // per cell: metres to the right of the sensor
    std::vector<double> y_;   // per cell: metres ahead of the sensor
    std::vector<double> s2_;  // per cell: x^2 + y^2
};

// The module for a T-RODNet bundle on CRUW. Throws BundleError if the
// bundle's input declaration, window or constants cannot be used.
std::unique_ptr<NetworkModule> make_cruw_module(const Bundle& bundle);

}  // namespace radar_detector::detail::t_rodnet
