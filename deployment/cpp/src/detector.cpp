#include <radar_detector/detector.hpp>

#include <chrono>
#include <cstring>
#include <utility>

#include <radar_detector/logging.hpp>

#include "backends/tensorrt_backend.hpp"
#include "bundle_data.hpp"
#include "detector_internal.hpp"
#include "log.hpp"
#include "pipeline.hpp"

namespace radar_detector {

namespace {

using Clock = std::chrono::steady_clock;

}  // namespace

struct Detector::Impl {
    Bundle bundle;
    std::unique_ptr<detail::Pipeline> pipeline;
    double load_seconds = 0.0;
};

namespace detail {

struct DetectorAccess {
    static Detector make(const Bundle& bundle, std::unique_ptr<NetworkModule> module,
                         const Options& options, Clock::time_point start) {
        const std::filesystem::path model = bundle.artifact_for(options.precision);
        // keyed on the file the engine is built from: a remade model_fp16.onnx
        // needs a new engine even when model.onnx is unchanged
        const std::string source_sha256 = bundle.data()
                                              .raw.at("files")
                                              .at(model.filename().string())
                                              .at("sha256")
                                              .get<std::string>();
        auto backend = std::make_unique<TensorRTBackend>(model, source_sha256,
                                                         bundle.folder() / "engine_cache",
                                                         options.precision, options.device_id,
                                                         options.build_engine);
        auto impl = std::unique_ptr<Detector::Impl>(new Detector::Impl{bundle, nullptr, 0.0});
        impl->pipeline = std::make_unique<Pipeline>(std::move(module), bundle, std::move(backend));

        // frames of zeros through the whole path, enough for warmup_frames
        // inference calls, so that window calls are warmed up too; then a
        // reset, so that the warm-up never reaches a result
        const int warmup = warmup_frame_count(bundle.temporal(), options.warmup_frames);
        if (warmup > 0) {
            const std::span<std::byte> frame = impl->pipeline->frame_buffer();
            std::memset(frame.data(), 0, frame.size());
            for (int i = 0; i < warmup; ++i) {
                impl->pipeline->detect(frame, FrameInfo{.frame_id = i}, DetectOptions{});
            }
            impl->pipeline->reset();
        }
        impl->load_seconds = std::chrono::duration<double>(Clock::now() - start).count();
        log(LogLevel::info, "Detector ready: " + bundle.network() + " / " + bundle.dataset() +
                                " on tensorrt " + options.precision + ", " +
                                std::to_string(options.warmup_frames) + " warm-up frames, " +
                                std::to_string(impl->load_seconds) + " s");
        return Detector(std::move(impl));
    }
};

Detector make_detector(const Bundle& bundle, std::unique_ptr<NetworkModule> module,
                       const Options& options) {
    return DetectorAccess::make(bundle, std::move(module), options, Clock::now());
}

}  // namespace detail

namespace {

Detector load(const std::filesystem::path& bundle_dir, const Options& options) {
    const Clock::time_point start = Clock::now();
    const Bundle bundle = Bundle::load(bundle_dir);
    // the module checks the bundle's constants before any engine is loaded or built
    return detail::DetectorAccess::make(bundle, detail::module_for(bundle), options, start);
}

}  // namespace

Detector::Detector(const std::filesystem::path& bundle_dir, Options options)
    : Detector(load(bundle_dir, options)) {}

Detector::Detector(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Detector::~Detector() = default;
Detector::Detector(Detector&&) noexcept = default;
Detector& Detector::operator=(Detector&&) noexcept = default;

std::vector<Result> Detector::detect(std::span<const std::byte> frame, const FrameInfo& info,
                                     DetectOptions options) {
    return impl_->pipeline->detect(frame, info, options);
}

std::vector<Result> Detector::flush(DetectOptions options) {
    return impl_->pipeline->flush(options);
}

void Detector::reset() { impl_->pipeline->reset(); }

std::span<std::byte> Detector::frame_buffer() { return impl_->pipeline->frame_buffer(); }

StageTimes Detector::last_call() const { return impl_->pipeline->last_call(); }

double Detector::load_seconds() const { return impl_->load_seconds; }

const Bundle& Detector::bundle() const { return impl_->bundle; }

}  // namespace radar_detector
