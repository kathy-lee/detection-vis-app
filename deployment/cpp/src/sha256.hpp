#pragma once

#include <filesystem>
#include <string>

namespace radar_detector::detail {

// The SHA-256 checksum of a file as lower-case hexadecimal text. Throws
// std::runtime_error if the file cannot be read.
std::string sha256_of_file(const std::filesystem::path& path);

}  // namespace radar_detector::detail
