#include "sha256.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include <picosha2.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define RD_SHA_INSTRUCTIONS 1
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace radar_detector::detail {

namespace {

constexpr std::size_t block_bytes = 64;
constexpr std::size_t file_piece_bytes = std::size_t{1} << 20;

// Calls `take(data, count)` for each piece of the file in turn.
template <typename Take>
void read_in_pieces(const std::filesystem::path& path, Take take) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(path.string() + " cannot be read");
    }
    std::vector<char> piece(file_piece_bytes);
    while (in) {
        in.read(piece.data(), static_cast<std::streamsize>(piece.size()));
        take(piece.data(), static_cast<std::size_t>(in.gcount()));
    }
    if (in.bad()) {
        throw std::runtime_error(path.string() + " cannot be read");
    }
}

#ifdef RD_SHA_INSTRUCTIONS

alignas(16) constexpr std::uint32_t round_constants[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

constexpr std::uint32_t initial_state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

bool processor_has_sha() {
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid(1, &a, &b, &c, &d) == 0) {
        return false;
    }
    const bool ssse3 = (c & (1U << 9)) != 0;
    const bool sse41 = (c & (1U << 19)) != 0;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d) == 0) {
        return false;
    }
    const bool sha = (b & (1U << 29)) != 0;
    return ssse3 && sse41 && sha;
}

// Works `blocks` blocks of 64 bytes into the state. The processor runs two
// rounds of SHA-256 per instruction and prepares four words of the message
// schedule with two more, so a block of 64 rounds is 16 steps of four rounds.
__attribute__((target("sha,sse4.1,ssse3")))
void compress(std::uint32_t state[8], const std::uint8_t* data, std::size_t blocks) {
    // the instructions want the state as the words (A, B, E, F) and (C, D, G, H)
    __m128i low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4));
    low = _mm_shuffle_epi32(low, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    __m128i state0 = _mm_alignr_epi8(low, state1, 8);
    state1 = _mm_blend_epi16(state1, low, 0xF0);

    // the message words are stored with the highest byte first
    const __m128i byte_order = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);

    for (; blocks > 0; --blocks, data += block_bytes) {
        const __m128i saved0 = state0;
        const __m128i saved1 = state1;
        __m128i words[4];
        for (int step = 0; step < 16; ++step) {
            __m128i& current = words[step & 3];
            if (step < 4) {
                current = _mm_shuffle_epi8(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16 * step)), byte_order);
            } else {
                // the four words 16 steps back are in `current`; the newer ones follow it
                const __m128i& second = words[(step + 1) & 3];
                const __m128i& third = words[(step + 2) & 3];
                const __m128i& newest = words[(step + 3) & 3];
                __m128i next = _mm_sha256msg1_epu32(current, second);
                next = _mm_add_epi32(next, _mm_alignr_epi8(newest, third, 4));
                current = _mm_sha256msg2_epu32(next, newest);
            }
            __m128i with_constants = _mm_add_epi32(
                current,
                _mm_load_si128(reinterpret_cast<const __m128i*>(round_constants + 4 * step)));
            state1 = _mm_sha256rnds2_epu32(state1, state0, with_constants);
            with_constants = _mm_shuffle_epi32(with_constants, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, with_constants);
        }
        state0 = _mm_add_epi32(state0, saved0);
        state1 = _mm_add_epi32(state1, saved1);
    }

    low = _mm_shuffle_epi32(state0, 0x1B);
    state1 = _mm_shuffle_epi32(state1, 0xB1);
    state0 = _mm_blend_epi16(low, state1, 0xF0);
    state1 = _mm_alignr_epi8(state1, low, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), state1);
}

// SHA-256 over bytes handed in pieces.
class FastSha256 {
public:
    FastSha256() { std::memcpy(state_, initial_state, sizeof(state_)); }

    void update(const char* bytes, std::size_t count) {
        const std::uint8_t* data = reinterpret_cast<const std::uint8_t*>(bytes);
        total_bytes_ += count;
        if (held_ > 0) {
            const std::size_t fill = std::min(count, block_bytes - held_);
            std::memcpy(block_ + held_, data, fill);
            held_ += fill;
            data += fill;
            count -= fill;
            if (held_ < block_bytes) {
                return;
            }
            compress(state_, block_, 1);
            held_ = 0;
        }
        const std::size_t whole = count / block_bytes;
        if (whole > 0) {
            compress(state_, data, whole);
            data += whole * block_bytes;
            count -= whole * block_bytes;
        }
        if (count > 0) {
            std::memcpy(block_, data, count);
            held_ = count;
        }
    }

    // The checksum; the object is used up.
    std::string finish() {
        // a 1 bit, zeros up to the last 8 bytes of a block, then the length in bits
        constexpr std::size_t length_bytes = 8;
        block_[held_++] = 0x80;
        if (held_ > block_bytes - length_bytes) {
            std::memset(block_ + held_, 0, block_bytes - held_);
            compress(state_, block_, 1);
            held_ = 0;
        }
        std::memset(block_ + held_, 0, block_bytes - length_bytes - held_);
        const std::uint64_t bits = total_bytes_ * 8;
        for (std::size_t i = 0; i < length_bytes; ++i) {
            block_[block_bytes - 1 - i] = static_cast<std::uint8_t>(bits >> (8 * i));
        }
        compress(state_, block_, 1);

        static constexpr char digits[] = "0123456789abcdef";
        std::string text;
        text.reserve(64);
        for (const std::uint32_t word : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                text.push_back(digits[(word >> shift) & 0xF]);
            }
        }
        return text;
    }

private:
    std::uint32_t state_[8];
    std::uint8_t block_[block_bytes] = {};
    std::size_t held_ = 0;             // bytes of an unfinished block
    std::uint64_t total_bytes_ = 0;
};

#endif  // RD_SHA_INSTRUCTIONS

}  // namespace

bool sha256_fast_available() {
#ifdef RD_SHA_INSTRUCTIONS
    static const bool available = processor_has_sha();
    return available;
#else
    return false;
#endif
}

std::string sha256_fast(std::string_view bytes) {
#ifdef RD_SHA_INSTRUCTIONS
    if (sha256_fast_available()) {
        FastSha256 sha;
        sha.update(bytes.data(), bytes.size());
        return sha.finish();
    }
#endif
    (void)bytes;
    throw std::logic_error("this processor has no SHA instructions");
}

std::string sha256_portable(std::string_view bytes) {
    return picosha2::hash256_hex_string(bytes.begin(), bytes.end());
}

std::string sha256_of_bytes(std::string_view bytes) {
    return sha256_fast_available() ? sha256_fast(bytes) : sha256_portable(bytes);
}

std::string sha256_of_file(const std::filesystem::path& path) {
#ifdef RD_SHA_INSTRUCTIONS
    if (sha256_fast_available()) {
        FastSha256 sha;
        read_in_pieces(path, [&](const char* data, std::size_t count) { sha.update(data, count); });
        return sha.finish();
    }
#endif
    picosha2::hash256_one_by_one hasher;
    read_in_pieces(path, [&](const char* data, std::size_t count) {
        hasher.process(data, data + count);
    });
    hasher.finish();
    return picosha2::get_hash_hex_string(hasher);
}

}  // namespace radar_detector::detail
