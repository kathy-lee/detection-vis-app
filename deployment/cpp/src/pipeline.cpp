#include "pipeline.hpp"

#include <chrono>
#include <utility>

#include <radar_detector/errors.hpp>

#include "bundle_data.hpp"
#include "checks.hpp"
#include "temporal/contract.hpp"

namespace radar_detector::detail {

namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

std::string text_of(const std::vector<std::size_t>& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
    }
    return text + "]";
}

}  // namespace

Pipeline::Pipeline(std::unique_ptr<NetworkModule> module, const Bundle& bundle,
                   std::unique_ptr<Backend> backend)
    : module_(std::move(module)), backend_(std::move(backend)) {
    check_output_kind(bundle.temporal(),
                      module_->output_kind() == OutputKind::maps ? "maps" : "detections");
    const std::vector<std::size_t> prepared = module_->network_input_shape();
    if (backend_->input_shape() != prepared) {
        throw BackendError("the network takes an input of shape " + text_of(backend_->input_shape()) +
                           ", but the processing for " + bundle.network() + " on " + bundle.dataset() +
                           " prepares " + text_of(prepared));
    }
    frame_bytes_ = module_->frame_bytes();
    const nlohmann::json& input = bundle.data().raw.at("input");
    input_declaration_ = "shape " + input.at("shape").dump() + ", dtype " +
                         input.at("dtype").get<std::string>();
    if (module_->frame_is_network_input()) {
        if (backend_->input_memory().size() != frame_bytes_) {
            throw BackendError("the network's input holds " +
                               std::to_string(backend_->input_memory().size()) +
                               " bytes, a frame " + std::to_string(frame_bytes_));
        }
    } else {
        own_frame_.resize(frame_bytes_);
    }
}

std::span<std::byte> Pipeline::frame_buffer() {
    return module_->frame_is_network_input() ? backend_->input_memory()
                                             : std::span<std::byte>(own_frame_);
}

std::vector<Result> Pipeline::detect(std::span<const std::byte> frame, const FrameInfo& info,
                                     const DetectOptions& options) {
    const Clock::time_point t0 = Clock::now();
    try {
        if (frame.size() != frame_bytes_) {
            throw InputError("frame holds " + std::to_string(frame.size()) +
                             " bytes, the bundle's input needs " + std::to_string(frame_bytes_) +
                             " bytes (" + input_declaration_ + ")");
        }
        if (!all_finite(frame)) {
            throw InputError("frame holds NaN or infinite values");
        }
        const std::span<std::byte> input = backend_->input_memory();
        // a frame the caller wrote into the frame buffer may already lie where the network reads
        if (!(module_->frame_is_network_input() && frame.data() == input.data())) {
            module_->preprocess(frame, std::span<float>(reinterpret_cast<float*>(input.data()),
                                                        input.size() / sizeof(float)));
        }
        const Clock::time_point t1 = Clock::now();

        const Outputs& outputs = backend_->run();
        for (const auto& [name, view] : outputs) {
            // an FP16 overflow would otherwise read as "nothing detected"
            if (!all_finite(view.values)) {
                throw BackendError("non-finite values in network output '" + name + "' (frame " +
                                   std::to_string(info.frame_id) + ")");
            }
        }
        const Clock::time_point t2 = Clock::now();

        Processed processed =
            module_->postprocess(module_->frame_outputs(outputs, 0), options.keep_candidates);
        const Clock::time_point processed_at = Clock::now();

        std::vector<Result> results(1);
        Result& result = results[0];
        result.frame_id = info.frame_id;
        result.timestamp_s = info.timestamp_s;
        result.detections = std::move(processed.detections);
        result.maps = std::move(processed.maps);
        result.candidates = std::move(processed.candidates);
        result.source_frame_ids = {info.frame_id};
        result.stage_times = StageTimes{seconds(t0, t1), seconds(t1, t2), seconds(t2, processed_at)};
        last_call_ = StageTimes{seconds(t0, t1), seconds(t1, t2), seconds(t2, Clock::now())};
        return results;
    } catch (...) {
        last_call_ = StageTimes{seconds(t0, Clock::now()), 0.0, 0.0};
        throw;
    }
}

std::vector<Result> Pipeline::flush(const DetectOptions&) {
    reset();
    return {};
}

void Pipeline::reset() {}

}  // namespace radar_detector::detail
