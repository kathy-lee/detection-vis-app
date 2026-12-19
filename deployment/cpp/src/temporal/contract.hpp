#pragma once

#include <string_view>

#include <nlohmann/json.hpp>

#include <radar_detector/bundle.hpp>

namespace radar_detector::detail {

// The contract of the temporal block of bundle.json, or of a single-frame
// model when the block is absent (null pointer). The schema has already
// checked types, enums and ranges; the rules between the fields are checked
// here. Throws BundleError.
TemporalContract contract_from(const nlohmann::json* block);

// Checks that the way of combining fits what the network module produces,
// "maps" or "detections". Throws BundleError.
void check_output_kind(const TemporalContract& contract, std::string_view output_kind);

}  // namespace radar_detector::detail
