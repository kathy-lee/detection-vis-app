#include "pipeline.hpp"

#include <utility>
#include <variant>

#include <radar_detector/errors.hpp>
#include <radar_detector/logging.hpp>

#include "bundle_data.hpp"
#include "checks.hpp"
#include "log.hpp"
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

template <typename T>
std::string text_of(const std::optional<T>& value) {
    return value ? std::to_string(*value) : std::string("none");
}

std::span<float> floats(std::span<std::byte> bytes) {
    return {reinterpret_cast<float*>(bytes.data()), bytes.size() / sizeof(float)};
}

void append(std::vector<Result>& to, std::vector<Result> more) {
    for (Result& result : more) {
        to.push_back(std::move(result));
    }
}

// An FP16 overflow would otherwise read as "nothing detected".
void check_finite(const Outputs& outputs, const std::string& where) {
    for (const auto& [name, view] : outputs) {
        if (!all_finite(view.values)) {
            throw BackendError("non-finite values in network output '" + name + "' (" + where + ")");
        }
    }
}

}  // namespace

int warmup_frame_count(const TemporalContract& contract, int warmup_frames) {
    if (warmup_frames <= 0) {
        return 0;
    }
    return contract.first_end() + 1 + (warmup_frames - 1) * contract.stride;
}

Pipeline::Pipeline(std::unique_ptr<NetworkModule> module, const Bundle& bundle,
                   std::unique_ptr<Backend> backend)
    : module_(std::move(module)),
      backend_(std::move(backend)),
      contract_(bundle.temporal()),
      gaps_(contract_.frame_period_s),
      aligner_(contract_) {
    check_output_kind(contract_, module_->output_kind() == OutputKind::maps ? "maps" : "detections");
    const std::vector<std::size_t> prepared = module_->network_input_shape();
    const std::optional<int> axis = module_->window_axis();
    if (contract_.window > 1) {
        if (!axis) {
            throw BundleError("temporal: window " + std::to_string(contract_.window) +
                              ", but the processing for " + bundle.network() + " on " +
                              bundle.dataset() + " takes a single frame (no window axis)");
        }
        if (*axis < 0 || static_cast<std::size_t>(*axis) >= prepared.size() ||
            prepared[static_cast<std::size_t>(*axis)] != static_cast<std::size_t>(contract_.window)) {
            throw BundleError("temporal: window " + std::to_string(contract_.window) +
                              " does not match the network input " + text_of(prepared) +
                              " (window axis " + std::to_string(*axis) + ")");
        }
    }
    if (backend_->input_shape() != prepared) {
        throw BackendError("the network takes an input of shape " + text_of(backend_->input_shape()) +
                           ", but the processing for " + bundle.network() + " on " + bundle.dataset() +
                           " prepares " + text_of(prepared));
    }
    frame_bytes_ = module_->frame_bytes();
    const nlohmann::json& input = bundle.data().raw.at("input");
    input_declaration_ = "shape " + input.at("shape").dump() + ", dtype " +
                         input.at("dtype").get<std::string>();
    if (contract_.window > 1) {
        store_.emplace(prepared, *axis);
        // a frame is needed until every result naming it as a source is out: a pending
        // frame is at most window + stride behind, its sources at most window before it
        frames_.resize(static_cast<std::size_t>(2 * contract_.window + contract_.stride));
        own_frame_.resize(frame_bytes_);
    } else if (module_->frame_is_network_input()) {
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
    return !store_ && module_->frame_is_network_input() ? backend_->input_memory()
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
        return store_ ? detect_window(frame, info, options, t0)
                      : detect_single(frame, info, options, t0);
    } catch (...) {
        // any error can leave the window half updated: the next frame starts a new one
        gaps_.break_stream();
        last_call_ = StageTimes{seconds(t0, Clock::now()), 0.0, 0.0};
        throw;
    }
}

std::vector<Result> Pipeline::detect_single(std::span<const std::byte> frame, const FrameInfo& info,
                                            const DetectOptions& options, Clock::time_point t0) {
    const std::span<std::byte> input = backend_->input_memory();
    // a frame the caller wrote into the frame buffer may already lie where the network reads
    if (!(module_->frame_is_network_input() && frame.data() == input.data())) {
        module_->preprocess(frame, floats(input));
    }
    const Clock::time_point t1 = Clock::now();

    const Outputs& outputs = backend_->run();
    check_finite(outputs, "frame " + std::to_string(info.frame_id));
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
    last_inference_s_ = seconds(t1, t2);
    last_call_ = StageTimes{seconds(t0, t1), seconds(t1, t2), seconds(t2, Clock::now())};
    return results;
}

std::vector<Result> Pipeline::detect_window(std::span<const std::byte> frame, const FrameInfo& info,
                                            const DetectOptions& options, Clock::time_point t0) {
    std::vector<Result> out;
    if (gaps_.is_gap(info.seq, info.timestamp_s)) {
        log(LogLevel::warning,
            "Gap before frame " + std::to_string(info.frame_id) + " (seq " + text_of(info.seq) +
                ", timestamp " + text_of(info.timestamp_s) + " s): the window of " +
                std::to_string(contract_.window) + " frames starts again");
        append(out, results(aligner_.flush(true), 0.0, options));
        restart(true);
    }
    const std::int64_t index = count_++;
    frames_[static_cast<std::size_t>(index) % frames_.size()] =
        FrameRecord{info.frame_id, info.timestamp_s};
    module_->preprocess(frame, store_->slot());
    store_->push();
    const Clock::time_point t1 = Clock::now();
    if (!contract_.call_ends_on(index)) {
        last_call_ = StageTimes{seconds(t0, t1), 0.0, 0.0};
        return out;
    }

    store_->assemble(floats(backend_->input_memory()));
    const Outputs& outputs = backend_->run();
    check_finite(outputs, "window ending at frame " + std::to_string(info.frame_id));
    const Clock::time_point t2 = Clock::now();
    last_inference_s_ = seconds(t1, t2);

    append(out, results(aligner_.add_call(index, call_values(outputs, options)), seconds(t0, t1),
                        options));
    last_call_ = StageTimes{seconds(t0, t1), seconds(t1, t2), seconds(t2, Clock::now())};
    return out;
}

std::vector<Result> Pipeline::flush(const DetectOptions& options) {
    std::vector<Result> out;
    if (store_) {
        out = results(aligner_.flush(gaps_.broken()), 0.0, options);
    }
    reset();
    return out;
}

void Pipeline::reset() {
    gaps_.reset();
    restart(false);
}

void Pipeline::restart(bool after_gap) {
    aligner_.reset(after_gap);
    if (store_) {
        store_->reset();
    }
    count_ = 0;
}

const Pipeline::FrameRecord& Pipeline::record(std::int64_t index) const {
    return frames_[static_cast<std::size_t>(index) % frames_.size()];
}

// What the aligner keeps of one call, per covered window position: the
// position's output maps, or for a module that works per position its
// post-processed result.
PositionValues Pipeline::call_values(const Outputs& outputs, const DetectOptions& options) const {
    PositionValues values;
    values.reserve(contract_.covers.size());
    for (const int position : contract_.covers) {
        FrameOutputs share = module_->frame_outputs(outputs, position);
        // built in its place in the list, so that no value is moved after it is made
        PositionValue& entry = values.emplace_back();
        entry.position = position;
        if (module_->output_kind() == OutputKind::maps) {
            entry.value.emplace<FrameOutputs>(std::move(share));
        } else {
            Postprocessed& done = entry.value.emplace<Postprocessed>();
            const Clock::time_point start = Clock::now();
            done.processed = module_->postprocess(share, options.keep_candidates);
            done.seconds = seconds(start, Clock::now());
        }
    }
    return values;
}

std::vector<Result> Pipeline::results(std::vector<Aligned> emitted, double preprocess_s,
                                      const DetectOptions& options) const {
    std::vector<Result> out;
    out.reserve(emitted.size());
    const std::int64_t current = count_ - 1;
    for (Aligned& aligned : emitted) {
        Processed processed;
        double postprocess_s = 0.0;
        if (const OwnedOutputs* maps = std::get_if<OwnedOutputs>(&aligned.value)) {
            const Clock::time_point start = Clock::now();
            FrameOutputs views;
            for (const auto& [name, output] : *maps) {
                views.emplace(name, OutputView{output.values, output.shape});
            }
            processed = module_->postprocess(views, options.keep_candidates);
            postprocess_s = seconds(start, Clock::now());
        } else {
            Postprocessed& done = std::get<Postprocessed>(aligned.value);
            processed = std::move(done.processed);
            postprocess_s = done.seconds;
            if (!options.keep_candidates) {
                processed.candidates.reset();
            }
        }
        const FrameRecord& described = record(aligned.index);
        Result result;
        result.frame_id = described.frame_id;
        result.timestamp_s = described.timestamp_s;
        result.detections = std::move(processed.detections);
        result.maps = std::move(processed.maps);
        result.candidates = std::move(processed.candidates);
        result.stage_times = StageTimes{preprocess_s, last_inference_s_, postprocess_s};
        for (std::int64_t i = aligned.first_source; i <= aligned.last_source; ++i) {
            result.source_frame_ids.push_back(record(i).frame_id);
        }
        result.delay_frames = static_cast<int>(current - aligned.index);
        result.n_predictions = aligned.n_predictions;
        result.partial = aligned.partial;
        out.push_back(std::move(result));
    }
    return out;
}

}  // namespace radar_detector::detail
