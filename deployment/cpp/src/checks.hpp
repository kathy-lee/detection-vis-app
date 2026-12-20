#pragma once

#include <cstddef>
#include <span>

namespace radar_detector::detail {

// Whether none of the float32 values stored in `bytes` is NaN or infinite.
// One pass, no allocation; the bytes need not be aligned to a float. Bytes
// left over after the last whole value are not looked at.
bool all_finite(std::span<const std::byte> bytes);

inline bool all_finite(std::span<const float> values) {
    return all_finite(std::as_bytes(values));
}

}  // namespace radar_detector::detail
