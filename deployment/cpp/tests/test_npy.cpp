#include <doctest/doctest.h>

#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "helpers.hpp"
#include "npy.hpp"

namespace npy = rd_tools::npy;
using rd_test::TempDir;

namespace {

const std::filesystem::path cases_dir = RD_TEST_CASES_DIR;

template <typename T>
void check_round_trip(const std::string& descr, const std::vector<T>& values,
                      const std::vector<std::size_t>& shape) {
    TempDir dir;
    const auto path = dir.path() / "a.npy";
    npy::save<T>(path, shape, values);
    const npy::Array read = npy::load(path);
    CHECK(read.descr == descr);
    CHECK(read.shape == shape);
    const auto got = read.as<T>();
    REQUIRE(got.size() == values.size());
    CHECK(std::vector<T>(got.begin(), got.end()) == values);
}

std::string read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("npy round trip keeps type, shape and values") {
    check_round_trip<float>("<f4", {1.5F, -2.25F, 0.0F, 3.0F, 4.0F, 5.0F}, {2, 3});
    check_round_trip<double>("<f8", {0.1, 0.2, 0.3}, {3});
    check_round_trip<std::int64_t>("<i8", {-1, 0, 4000000000LL, 7}, {2, 2});
    check_round_trip<std::uint8_t>("|b1", {1, 0, 0, 1}, {1, 4});
    check_round_trip<std::complex<float>>("<c8", {{1.0F, -1.0F}, {0.5F, 2.0F}}, {2, 1});
}

TEST_CASE("npy keeps an array without rows") {
    check_round_trip<double>("<f8", {}, {0, 3});
}

TEST_CASE("npy reads the files numpy wrote") {
    const npy::Array peaks = npy::load(cases_dir / "cruw_peaks.expected.peaks.npy");
    CHECK(peaks.descr == "<i8");
    CHECK(peaks.shape == std::vector<std::size_t>{3, 2});
    const auto values = peaks.as<std::int64_t>();
    CHECK(std::vector<std::int64_t>(values.begin(), values.end()) ==
          std::vector<std::int64_t>{2, 3, 7, 10, 13, 16});

    const npy::Array detection = npy::load(cases_dir / "radial_postprocess.inputs.detection.npy");
    CHECK(detection.descr == "<f4");
    CHECK(detection.shape == std::vector<std::size_t>{1, 3, 16, 16});
    // the score channel, range cell 2, azimuth cell 3
    CHECK(detection.as<float>()[2 * 16 + 3] == 0.9F);

    const npy::Array freespace = npy::load(cases_dir / "radial_postprocess.expected.freespace.npy");
    CHECK(freespace.descr == "|b1");
    CHECK(freespace.shape == std::vector<std::size_t>{16, 16});
    CHECK(freespace.as<std::uint8_t>().size() == 256);
}

TEST_CASE("npy writes a header numpy accepts") {
    TempDir dir;
    const auto path = dir.path() / "a.npy";
    npy::save<float>(path, {2, 1}, std::vector<float>{1.0F, 2.0F});
    const std::string bytes = read_bytes(path);
    REQUIRE(bytes.size() > 10);
    CHECK(bytes.substr(0, 8) == std::string("\x93NUMPY\x01\x00", 8));
    const std::size_t header = static_cast<unsigned char>(bytes[8]) +
                               256U * static_cast<unsigned char>(bytes[9]);
    // numpy aligns the data to 64 bytes and ends the header with a line feed
    CHECK((10 + header) % 64 == 0);
    CHECK(bytes[10 + header - 1] == '\n');
    CHECK(bytes.size() == 10 + header + 8);
    CHECK(rd_test::contains(bytes, "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 1), }"));
}

TEST_CASE("npy writes a one-dimensional shape as numpy does") {
    TempDir dir;
    const auto path = dir.path() / "a.npy";
    npy::save<double>(path, {3}, std::vector<double>{1.0, 2.0, 3.0});
    CHECK(rd_test::contains(read_bytes(path), "'shape': (3,), }"));
}

TEST_CASE("npy refuses to read the values as another type") {
    const npy::Array peaks = npy::load(cases_dir / "cruw_peaks.expected.peaks.npy");
    const std::string message =
        rd_test::message_of<std::runtime_error>([&] { (void)peaks.as<float>(); });
    CHECK(rd_test::contains(message, "<i8"));
}

TEST_CASE("npy refuses a shape that does not fit the values") {
    TempDir dir;
    CHECK_THROWS_AS(npy::save<float>(dir.path() / "a.npy", {2, 2}, std::vector<float>{1.0F}),
                    std::runtime_error);
}

TEST_CASE("npy names a file that is not npy") {
    TempDir dir;
    const auto path = dir.path() / "text.npy";
    rd_test::write_bytes(path, "this is not an array");
    const std::string message = rd_test::message_of<std::runtime_error>([&] { npy::load(path); });
    CHECK(rd_test::contains(message, "text.npy"));
}

TEST_CASE("npy names a missing file") {
    TempDir dir;
    const std::string message =
        rd_test::message_of<std::runtime_error>([&] { npy::load(dir.path() / "none.npy"); });
    CHECK(rd_test::contains(message, "none.npy"));
}

TEST_CASE("npy refuses a file shorter than its shape says") {
    TempDir dir;
    const auto path = dir.path() / "a.npy";
    npy::save<float>(path, {4}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F});
    const std::string bytes = read_bytes(path);
    rd_test::write_bytes(path, bytes.substr(0, bytes.size() - 4));
    const std::string message = rd_test::message_of<std::runtime_error>([&] { npy::load(path); });
    CHECK(rd_test::contains(message, "a.npy"));
}

TEST_SUITE_END();
