#include "temporal/contract.hpp"

#include <algorithm>
#include <numeric>
#include <set>
#include <string>

#include <radar_detector/errors.hpp>

namespace radar_detector {

bool TemporalContract::overlapping() const {
    for (std::size_t i = 0; i < covers.size(); ++i) {
        for (std::size_t j = i + 1; j < covers.size(); ++j) {
            if ((covers[j] - covers[i]) % stride == 0) {
                return true;
            }
        }
    }
    return false;
}

int TemporalContract::first_end() const {
    return window - 1;
}

bool TemporalContract::call_ends_on(std::int64_t index) const {
    const std::int64_t first = first_end();
    return index >= first && (index - first) % stride == 0;
}

namespace detail {

TemporalContract contract_from(const nlohmann::json* block) {
    if (block == nullptr) {
        return {};
    }
    const nlohmann::json& data = *block;
    const int window = data.at("window").get<int>();
    const int stride = data.at("stride").get<int>();
    const std::string given_covers = data.at("covers").dump();
    const std::string numbers = "stride " + std::to_string(stride) + " and covers " + given_covers;

    if (stride > window) {
        throw BundleError("temporal: stride " + std::to_string(stride) + " is larger than window " +
                          std::to_string(window) +
                          ", so frames between windows would never be predicted");
    }

    std::vector<int> covers;
    if (data.at("covers").is_string()) {  // "all"
        covers.resize(static_cast<std::size_t>(window));
        std::iota(covers.begin(), covers.end(), 0);
    } else {
        covers = data.at("covers").get<std::vector<int>>();
        std::sort(covers.begin(), covers.end());
    }
    if (covers.empty() || std::set<int>(covers.begin(), covers.end()).size() != covers.size()) {
        throw BundleError("temporal: covers " + given_covers +
                          " must name at least one position, each once");
    }
    if (covers.back() >= window) {
        throw BundleError("temporal: covers index " + std::to_string(covers.back()) +
                          " is outside the window of " + std::to_string(window) + " frames");
    }

    TemporalContract contract;
    contract.window = window;
    contract.stride = stride;
    contract.covers = std::move(covers);
    if (data.contains("combine")) {
        contract.combine = data.at("combine").get<std::string>();
    }
    contract.fill = data.at("fill").get<std::string>();
    if (data.contains("frame_period_s")) {
        contract.frame_period_s = data.at("frame_period_s").get<double>();
    }

    if (contract.overlapping() && !contract.combine) {
        throw BundleError("temporal: with " + numbers +
                          " a frame is predicted by more than one call; combine must say how "
                          "to merge them");
    }
    if (!contract.overlapping() && contract.combine) {
        throw BundleError("temporal: with " + numbers + " each frame is predicted once; combine '" +
                          *contract.combine + "' has nothing to merge");
    }

    // Two settings of the bundle format that no released bundle uses are left
    // out of this library.
    if (contract.combine && *contract.combine == "nms") {
        throw BundleError("temporal: combine 'nms' is not supported by the C++ library "
                          "(supported: latest, mean, max)");
    }
    if (contract.fill != "none") {
        throw BundleError("temporal: fill '" + contract.fill +
                          "' is not supported by the C++ library (supported: none)");
    }
    return contract;
}

void check_output_kind(const TemporalContract& contract, std::string_view output_kind) {
    if (!contract.combine) {
        return;
    }
    const std::string& combine = *contract.combine;
    if ((combine == "mean" || combine == "max") && output_kind != "maps") {
        throw BundleError("temporal: combine '" + combine +
                          "' works on output maps, this network outputs " +
                          std::string(output_kind));
    }
}

}  // namespace detail

}  // namespace radar_detector
