#pragma once

// Reads and writes NumPy's .npy files, for the element types the tools and
// tests exchange with the Python side: float32, float64, int64, boolean and
// complex64, little-endian, in row-major order.

#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace rd_tools::npy {

// The type text NumPy writes for T.
template <typename T>
struct Descr;
template <>
struct Descr<float> {
    static constexpr std::string_view value = "<f4";
};
template <>
struct Descr<double> {
    static constexpr std::string_view value = "<f8";
};
template <>
struct Descr<std::int64_t> {
    static constexpr std::string_view value = "<i8";
};
// A boolean array: one byte per element, 0 or 1.
template <>
struct Descr<std::uint8_t> {
    static constexpr std::string_view value = "|b1";
};
template <>
struct Descr<std::complex<float>> {
    static constexpr std::string_view value = "<c8";
};

inline std::size_t item_size(std::string_view descr) {
    if (descr == "<f4") return 4;
    if (descr == "<f8" || descr == "<i8" || descr == "<c8") return 8;
    if (descr == "|b1") return 1;
    return 0;
}

struct Array {
    std::string descr;
    std::vector<std::size_t> shape;
    std::vector<std::byte> data;

    std::size_t count() const {
        std::size_t n = 1;
        for (const std::size_t d : shape) {
            n *= d;
        }
        return n;
    }

    // The elements as T. Throws std::runtime_error if the file holds another type.
    template <typename T>
    std::span<const T> as() const {
        if (descr != Descr<T>::value) {
            throw std::runtime_error("the array holds " + descr + ", not " +
                                     std::string(Descr<T>::value));
        }
        return {reinterpret_cast<const T*>(data.data()), data.size() / sizeof(T)};
    }
};

namespace detail {

[[noreturn]] inline void fail(const std::filesystem::path& path, const std::string& what) {
    throw std::runtime_error(path.string() + ": " + what);
}

// The text between the quotes that follow `key` in the header.
inline std::string quoted_after(std::string_view header, std::string_view key) {
    const std::size_t at = header.find(key);
    if (at == std::string_view::npos) {
        return {};
    }
    const std::size_t open = header.find('\'', at + key.size());
    const std::size_t close = open == std::string_view::npos ? open : header.find('\'', open + 1);
    if (close == std::string_view::npos) {
        return {};
    }
    return std::string(header.substr(open + 1, close - open - 1));
}

}  // namespace detail

// Throws std::runtime_error naming the file if it is missing, is not a .npy
// file, holds a type not listed above, or is shorter than its header says.
inline Array load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        detail::fail(path, "cannot be opened");
    }
    char start[10] = {};
    in.read(start, 10);
    if (in.gcount() != 10 || std::memcmp(start, "\x93NUMPY", 6) != 0) {
        detail::fail(path, "is not a .npy file");
    }
    const auto byte = [](char c) { return static_cast<std::size_t>(static_cast<unsigned char>(c)); };
    std::size_t header_size = byte(start[8]) + 256 * byte(start[9]);
    if (start[6] >= 2) {
        // from version 2 the header length takes four bytes
        char more[2] = {};
        in.read(more, 2);
        if (in.gcount() != 2) {
            detail::fail(path, "is not a .npy file");
        }
        header_size += 65536 * byte(more[0]) + 16777216 * byte(more[1]);
    }
    std::string header(header_size, '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_size));
    if (static_cast<std::size_t>(in.gcount()) != header_size) {
        detail::fail(path, "ends inside its header");
    }

    Array array;
    array.descr = detail::quoted_after(header, "'descr'");
    const std::size_t size = item_size(array.descr);
    if (size == 0) {
        detail::fail(path, "holds the element type '" + array.descr + "', which is not supported");
    }
    if (header.find("'fortran_order': False") == std::string::npos) {
        detail::fail(path, "is not stored in row-major order");
    }
    const std::size_t key = header.find("'shape'");
    const std::size_t open = key == std::string::npos ? key : header.find('(', key);
    const std::size_t close = open == std::string::npos ? open : header.find(')', open);
    if (close == std::string::npos) {
        detail::fail(path, "has no shape in its header");
    }
    std::size_t value = 0;
    bool in_number = false;
    for (std::size_t i = open + 1; i < close; ++i) {
        const char c = header[i];
        if (c >= '0' && c <= '9') {
            value = value * 10 + static_cast<std::size_t>(c - '0');
            in_number = true;
        } else if (in_number) {
            array.shape.push_back(value);
            value = 0;
            in_number = false;
        }
    }
    if (in_number) {
        array.shape.push_back(value);
    }

    array.data.resize(array.count() * size);
    in.read(reinterpret_cast<char*>(array.data.data()), static_cast<std::streamsize>(array.data.size()));
    if (static_cast<std::size_t>(in.gcount()) != array.data.size()) {
        detail::fail(path, "is shorter than its shape says");
    }
    return array;
}

// Writes `bytes` as an array of the given type and shape, in the form NumPy
// writes itself. Throws std::runtime_error if the shape does not fit the
// bytes or the file cannot be written.
inline void save_bytes(const std::filesystem::path& path, std::string_view descr,
                       const std::vector<std::size_t>& shape, std::span<const std::byte> bytes) {
    std::size_t count = 1;
    std::string shape_text = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        count *= shape[i];
        shape_text += std::to_string(shape[i]);
        shape_text += shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : "");
    }
    shape_text += ")";
    if (count * item_size(descr) != bytes.size()) {
        detail::fail(path, "the shape " + shape_text + " does not fit " +
                               std::to_string(bytes.size()) + " bytes of " + std::string(descr));
    }
    std::string header = "{'descr': '" + std::string(descr) + "', 'fortran_order': False, 'shape': " +
                         shape_text + ", }";
    // the data starts at a multiple of 64 bytes; the header ends with a line feed
    const std::size_t unpadded = 10 + header.size() + 1;
    header.append((64 - unpadded % 64) % 64, ' ');
    header += '\n';

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const char start[10] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0,
                            static_cast<char>(header.size() % 256),
                            static_cast<char>(header.size() / 256)};
    out.write(start, 10);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    if (!out) {
        detail::fail(path, "cannot be written");
    }
}

template <typename T>
void save(const std::filesystem::path& path, const std::vector<std::size_t>& shape,
          std::span<const std::type_identity_t<T>> values) {
    save_bytes(path, Descr<T>::value, shape, std::as_bytes(values));
}

}  // namespace rd_tools::npy
