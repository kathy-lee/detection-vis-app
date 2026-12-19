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

}  // namespace radar_detector::detail
