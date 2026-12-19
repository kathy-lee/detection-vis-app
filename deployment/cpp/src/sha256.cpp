#include "sha256.hpp"

#include <fstream>
#include <stdexcept>
#include <vector>

#include <picosha2.h>

namespace radar_detector::detail {

std::string sha256_of_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(path.string() + " cannot be read");
    }
    picosha2::hash256_one_by_one hasher;
    std::vector<char> block(1 << 20);
    while (in) {
        in.read(block.data(), static_cast<std::streamsize>(block.size()));
        const std::streamsize count = in.gcount();
        hasher.process(block.begin(), block.begin() + count);
    }
    if (in.bad()) {
        throw std::runtime_error(path.string() + " cannot be read");
    }
    hasher.finish();
    return picosha2::get_hash_hex_string(hasher);
}

std::string sha256_of_bytes(std::string_view bytes) {
    return picosha2::hash256_hex_string(bytes.begin(), bytes.end());
}

}  // namespace radar_detector::detail
