#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace radar_detector {

// One detected object. x_m is to the right of the sensor, y_m ahead of it.
struct Detection {
    double score = 0.0;
    int class_id = 0;  // index into the bundle's class names
    double range_m = 0.0;
    double azimuth_deg = 0.0;
    double x_m = 0.0;
    double y_m = 0.0;
};

// An array a result carries by name, for example T-FFTRadNet's freespace map.
struct Map {
    enum class Type {
        boolean,  // one byte per element, 0 or 1
        float32,  // four bytes per element
    };

    std::vector<std::size_t> shape;
    Type type = Type::boolean;
    std::vector<std::uint8_t> data;  // the elements in row-major order
};

// The points before thresholding, which accuracy scoring needs: `columns`
// numbers per point, one point after the other. What the columns mean depends
// on the network.
struct Candidates {
    std::size_t columns = 0;
    std::vector<double> values;

    std::size_t rows() const { return columns == 0 ? 0 : values.size() / columns; }
};

// How long each stage took, in seconds.
struct StageTimes {
    double preprocess_s = 0.0;
    double inference_s = 0.0;
    double postprocess_s = 0.0;

    double library_total_s() const { return preprocess_s + inference_s + postprocess_s; }
};

// What the caller knows about a frame handed to the detector.
struct FrameInfo {
    std::int64_t frame_id = 0;  // returned unchanged with the frame's result
    std::optional<double> timestamp_s = std::nullopt;
    // the frame's number in its recording; shows a dropped frame
    std::optional<std::int64_t> seq = std::nullopt;
};

struct DetectOptions {
    bool keep_candidates = false;  // also return the points before thresholding
};

// The result for one frame. frame_id and timestamp_s are those of the frame
// the result describes, which for a window model is not necessarily the frame
// just passed in.
struct Result {
    std::int64_t frame_id = 0;
    std::optional<double> timestamp_s = std::nullopt;
    std::vector<Detection> detections;  // highest score first
    std::map<std::string, Map> maps;
    // Preprocessing of the frame passed in, inference of the call that
    // completed the result, and post-processing of this result.
    StageTimes stage_times;
    std::optional<Candidates> candidates = std::nullopt;
    std::vector<std::int64_t> source_frame_ids;  // the frames the result was computed from
    int delay_frames = 0;    // how many frames after the described frame the result came
    int n_predictions = 1;   // how many inference calls were combined into it
    // Fewer windows than an unbroken recording gives, because of a gap. The
    // natural edges of a recording are not partial.
    bool partial = false;
};

}  // namespace radar_detector
