#include "run_files.hpp"

#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>

#include <radar_detector/version.hpp>

#include "npy.hpp"

namespace rd_tools {

namespace {

using json = nlohmann::json;
using radar_detector::Map;
using radar_detector::Result;

constexpr std::size_t detection_columns = 6;

void write_json(const std::filesystem::path& path, const json& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << data.dump(1) << '\n';
    out.flush();
    if (!out) {
        throw std::runtime_error(path.string() + ": cannot be written");
    }
}

struct MapStack {
    std::vector<std::size_t> shape;
    Map::Type type = Map::Type::boolean;
    std::vector<std::byte> bytes;
};

}  // namespace

void write_recording(const std::filesystem::path& folder, const std::vector<EmittedResult>& results) {
    std::filesystem::create_directories(folder);

    std::vector<double> detections;
    std::vector<double> candidates;
    std::optional<std::size_t> candidate_columns;
    std::map<std::string, MapStack> maps;
    json entries = json::array();

    for (std::size_t k = 0; k < results.size(); ++k) {
        const Result& r = results[k].result;
        json entry;
        entry["frame_id"] = r.frame_id;
        entry["timestamp_s"] = r.timestamp_s ? json(*r.timestamp_s) : json(nullptr);
        entry["delay_frames"] = r.delay_frames;
        entry["n_predictions"] = r.n_predictions;
        entry["partial"] = r.partial;
        entry["flushed"] = !results[k].emitted_at.has_value();
        entry["emitted_at"] = results[k].emitted_at ? json(*results[k].emitted_at) : json(nullptr);
        entry["source_frame_ids"] = r.source_frame_ids;

        const std::size_t first_detection = detections.size() / detection_columns;
        for (const radar_detector::Detection& d : r.detections) {
            detections.insert(detections.end(), {d.score, static_cast<double>(d.class_id), d.range_m,
                                                 d.azimuth_deg, d.x_m, d.y_m});
        }
        entry["detections"] = {first_detection, detections.size() / detection_columns};

        if (r.candidates) {
            if (!candidate_columns) {
                candidate_columns = r.candidates->columns;
            } else if (*candidate_columns != r.candidates->columns) {
                throw std::runtime_error(folder.string() + ": candidates of " +
                                         std::to_string(r.candidates->columns) + " and of " +
                                         std::to_string(*candidate_columns) + " columns in one recording");
            }
            const std::size_t columns = *candidate_columns == 0 ? 1 : *candidate_columns;
            const std::size_t first = candidates.size() / columns;
            candidates.insert(candidates.end(), r.candidates->values.begin(), r.candidates->values.end());
            entry["candidates"] = {first, candidates.size() / columns};
        } else {
            entry["candidates"] = nullptr;
        }

        if (k == 0) {
            for (const auto& [name, map] : r.maps) {
                maps[name] = MapStack{map.shape, map.type, {}};
            }
        }
        if (r.maps.size() != maps.size()) {
            throw std::runtime_error(folder.string() + ": the results do not all carry the same maps");
        }
        for (const auto& [name, map] : r.maps) {
            const auto stack = maps.find(name);
            if (stack == maps.end() || stack->second.shape != map.shape || stack->second.type != map.type) {
                throw std::runtime_error(folder.string() + ": the map '" + name +
                                         "' is not the same in every result");
            }
            const auto* bytes = reinterpret_cast<const std::byte*>(map.data.data());
            stack->second.bytes.insert(stack->second.bytes.end(), bytes, bytes + map.data.size());
        }
        entries.push_back(std::move(entry));
    }

    npy::save<double>(folder / "detections.npy", {detections.size() / detection_columns, detection_columns},
                      detections);
    if (candidate_columns) {
        const std::size_t columns = *candidate_columns == 0 ? 1 : *candidate_columns;
        npy::save<double>(folder / "candidates.npy", {candidates.size() / columns, *candidate_columns},
                          candidates);
    }
    json map_names = json::array();
    for (const auto& [name, stack] : maps) {
        std::vector<std::size_t> shape = {results.size()};
        shape.insert(shape.end(), stack.shape.begin(), stack.shape.end());
        npy::save_bytes(folder / ("map." + name + ".npy"),
                        stack.type == Map::Type::boolean ? "|b1" : "<f4", shape, stack.bytes);
        map_names.push_back(name);
    }

    json listed;
    listed["detection_fields"] = {"score", "class_id", "range_m", "azimuth_deg", "x_m", "y_m"};
    listed["candidate_columns"] = candidate_columns ? json(*candidate_columns) : json(nullptr);
    listed["maps"] = map_names;
    listed["results"] = std::move(entries);
    write_json(folder / "results.json", listed);
}

void write_run(const std::filesystem::path& out, const RunSummary& summary,
               const std::vector<FrameTimes>& times) {
    std::filesystem::create_directories(out);
    json frames;
    for (const char* stage : {"read_ms", "wait_ms", "preprocess_ms", "inference_ms", "postprocess_ms"}) {
        frames[stage] = json::array();
    }
    for (const FrameTimes& t : times) {
        frames["read_ms"].push_back(t.read_ms);
        frames["wait_ms"].push_back(t.wait_ms);
        frames["preprocess_ms"].push_back(t.preprocess_ms);
        frames["inference_ms"].push_back(t.inference_ms);
        frames["postprocess_ms"].push_back(t.postprocess_ms);
    }
    json recordings = json::array();
    for (const auto& [name, count] : summary.recordings) {
        recordings.push_back({{"name", name}, {"frames", count}});
    }
    json run;
    run["library"] = "cpp";
    run["library_version"] = std::string(radar_detector::version);
    run["precision"] = summary.precision;
    run["options"] = summary.options;
    run["load_s"] = summary.load_s;
    run["peak_rss_mb"] = summary.peak_rss_mb;
    run["recordings"] = std::move(recordings);
    run["frames"] = std::move(frames);
    write_json(out / "run.json", run);
}

}  // namespace rd_tools
