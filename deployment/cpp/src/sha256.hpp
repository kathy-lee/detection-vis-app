#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace radar_detector::detail {

// The SHA-256 checksum of a file as lower-case hexadecimal text. Throws
// std::runtime_error if the file cannot be read.
std::string sha256_of_file(const std::filesystem::path& path);

// The SHA-256 checksum of bytes in memory, in the same form.
std::string sha256_of_bytes(std::string_view bytes);

// The two functions above take the fast form where the processor has the SHA
// instructions and the plain form elsewhere. Loading a bundle checks several
// hundred megabytes of model files, which takes seconds in the plain form.
// The forms are named here so that each can be tested.

// Whether this processor has the instructions the fast form needs.
bool sha256_fast_available();

// The checksum computed with the processor's SHA instructions. Throws
// std::logic_error where sha256_fast_available() is false.
std::string sha256_fast(std::string_view bytes);

// The checksum computed without them.
std::string sha256_portable(std::string_view bytes);

}  // namespace radar_detector::detail
