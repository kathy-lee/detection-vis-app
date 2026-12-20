#include "checks.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace radar_detector::detail {

namespace {

// A float32 is NaN or infinite exactly when all eight bits of its exponent are set.
constexpr std::uint32_t exponent_bits = 0x7f800000U;

// Values looked at between two checks of the result: large enough for the
// compiler to work on many values at once, small enough to stop early.
constexpr std::size_t block_values = 4096;

}  // namespace

bool all_finite(std::span<const std::byte> bytes) {
    const std::byte* at = bytes.data();
    std::size_t left = bytes.size() / sizeof(std::uint32_t);
    while (left > 0) {
        const std::size_t n = std::min(left, block_values);
        std::uint32_t bad = 0;
        for (std::size_t i = 0; i < n; ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, at + i * sizeof(bits), sizeof(bits));
            bad |= static_cast<std::uint32_t>((bits & exponent_bits) == exponent_bits);
        }
        if (bad != 0) {
            return false;
        }
        at += n * sizeof(std::uint32_t);
        left -= n;
    }
    return true;
}

}  // namespace radar_detector::detail
