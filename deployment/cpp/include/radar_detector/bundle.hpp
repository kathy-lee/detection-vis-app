#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace radar_detector {

// How many frames one inference call takes, how the window moves, which of
// its positions each call predicts, and how predictions of the same frame by
// several calls are combined. The defaults describe a single-frame model, the
// meaning of a bundle without a temporal block.
struct TemporalContract {
    int window = 1;
    int stride = 1;
    std::vector<int> covers = {0};       // window positions, zero-based, ascending
    std::optional<std::string> combine;  // "latest", "mean" or "max"
    std::string fill = "none";
    std::optional<double> frame_period_s;

    // Whether a frame can be predicted by more than one call: two covered
    // positions a multiple of stride apart land on the same frame in
    // different calls.
    bool overlapping() const;

    // The frame the first inference call ends on, counted from 0 at the start
    // of a stream: the one that fills the window.
    int first_end() const;

    // Whether an inference call ends on this frame: the first one, then every
    // stride frames.
    bool call_ends_on(std::int64_t index) const;

    bool operator==(const TemporalContract&) const = default;
};

namespace detail {
struct BundleData;
}

// A model bundle: bundle.json plus the files it lists, checked on loading.
// Copies are cheap and share the loaded content.
class Bundle {
public:
    // Reads and checks the bundle in `folder`. Throws BundleError if
    // bundle.json is missing or invalid, a listed file is missing or changed,
    // or the bundle asks for something this library does not support.
    static Bundle load(const std::filesystem::path& folder);

    const std::filesystem::path& folder() const;
    const std::string& network() const;
    const std::string& dataset() const;
    const std::vector<std::string>& class_names() const;
    const TemporalContract& temporal() const;

    // What one frame handed to detect() must be: the sizes of its axes, the
    // type of its values as NumPy names it ("complex64", "float32"), and what
    // the axes mean ("range,doppler,receiver"). The bytes are in row-major order:
    // the last axis changes fastest.
    const std::vector<std::int64_t>& input_shape() const;
    const std::string& input_dtype() const;
    const std::string& input_layout() const;

    // The path of a file of the bundle.
    std::filesystem::path path(std::string_view file) const;

    // The model file that runs at `precision` ("fp32", "fp16" or "int8").
    // Throws BackendError if the precision is unknown or the bundle has no
    // file for it.
    std::filesystem::path artifact_for(std::string_view precision) const;

    // The loaded content, for the library's own use.
    const detail::BundleData& data() const;

private:
    explicit Bundle(std::shared_ptr<const detail::BundleData> data);

    std::shared_ptr<const detail::BundleData> data_;
};

}  // namespace radar_detector
