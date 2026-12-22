// The checksum of the bundle's files and of the engine: the form that uses
// the processor's SHA instructions must give what the plain form gives.
#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include <picosha2.h>

#include "helpers.hpp"
#include "sha256.hpp"

using namespace radar_detector::detail;
using rd_test::TempDir;

namespace {

// Bytes that are the same in every run and do not repeat with a short period.
std::string some_bytes(std::size_t count) {
    std::string bytes(count, '\0');
    std::uint32_t state = 2463534242U;
    for (char& byte : bytes) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        byte = static_cast<char>(state);
    }
    return bytes;
}

std::string reference(std::string_view bytes) {
    return picosha2::hash256_hex_string(bytes.begin(), bytes.end());
}

// The fast form exists only on processors with the SHA instructions.
bool fast_form_present() {
    if (sha256_fast_available()) {
        return true;
    }
    MESSAGE("skipped: this processor has no SHA instructions");
    return false;
}

}  // namespace

TEST_SUITE_BEGIN("unit");

TEST_CASE("the checksum of known inputs") {
    // the published examples of the standard
    const char* const empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    const char* const abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const char* const two_blocks = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";
    const std::string_view text = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(sha256_of_bytes("") == empty);
    CHECK(sha256_of_bytes("abc") == abc);
    CHECK(sha256_of_bytes(text) == two_blocks);
    CHECK(sha256_portable("") == empty);
    CHECK(sha256_portable("abc") == abc);
    CHECK(sha256_portable(text) == two_blocks);
    if (fast_form_present()) {
        CHECK(sha256_fast("") == empty);
        CHECK(sha256_fast("abc") == abc);
        CHECK(sha256_fast(text) == two_blocks);
    }
}

TEST_CASE("the fast form gives the plain form's checksum for every length around a block") {
    if (!fast_form_present()) return;
    // a block is 64 bytes, and the length is appended in the last 8 bytes of a block: the
    // lengths 55, 56, 63, 64 and their neighbours each end the input in another way
    const std::string bytes = some_bytes(300);
    for (std::size_t length = 0; length <= bytes.size(); ++length) {
        CAPTURE(length);
        const std::string_view part(bytes.data(), length);
        CHECK(sha256_fast(part) == reference(part));
    }
}

TEST_CASE("the fast form gives the plain form's checksum for a large input") {
    if (!fast_form_present()) return;
    const std::string bytes = some_bytes((3U << 20) + 17);
    CHECK(sha256_fast(bytes) == reference(bytes));
    CHECK(sha256_of_bytes(bytes) == reference(bytes));
}

TEST_CASE("without the instructions the fast form refuses") {
    if (sha256_fast_available()) return;
    CHECK_THROWS_AS(sha256_fast("abc"), std::logic_error);
}

TEST_CASE("a file read in pieces has the checksum of its bytes") {
    TempDir dir;
    // sizes around the piece a file is read in (1 MiB), and none at all
    for (const std::size_t size : {std::size_t{0}, std::size_t{1}, std::size_t{63}, std::size_t{64},
                                   (std::size_t{1} << 20) - 1, std::size_t{1} << 20,
                                   (std::size_t{1} << 20) + 1, (std::size_t{2} << 20) + 77}) {
        CAPTURE(size);
        const std::string bytes = some_bytes(size);
        rd_test::write_bytes(dir.path() / "file", bytes);
        CHECK(sha256_of_file(dir.path() / "file") == reference(bytes));
    }
}

TEST_CASE("a file that cannot be read is named") {
    TempDir dir;
    CHECK_THROWS_WITH_AS(sha256_of_file(dir.path() / "absent"),
                         doctest::Contains("absent"), std::runtime_error);
}

TEST_SUITE_END();
