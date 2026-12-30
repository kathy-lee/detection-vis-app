#include "backends/tensorrt_backend.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iterator>
#include <utility>

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <radar_detector/errors.hpp>

#include "backends/engine_cache.hpp"
#include "log.hpp"

namespace radar_detector::detail {

namespace {

constexpr std::array<std::string_view, 3> precisions = {"fp32", "fp16", "int8"};

// Hands TensorRT's warnings and errors to the log function of the library.
class TensorRTLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        try {
            if (severity == Severity::kWARNING) {
                detail::log(LogLevel::warning, std::string("TensorRT: ") + message);
            } else if (severity == Severity::kERROR || severity == Severity::kINTERNAL_ERROR) {
                detail::log(LogLevel::error, std::string("TensorRT: ") + message);
            }
        } catch (...) {
            // A log function that throws must not unwind through TensorRT.
        }
    }
};

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw EngineError(std::string("CUDA ") + what + " failed: " + cudaGetErrorString(error));
    }
}

void check_precision(const std::string& precision) {
    for (std::string_view known : precisions) {
        if (known == precision) {
            return;
        }
    }
    throw BackendError("precision '" + precision +
                       "' is not available on TensorRT (available: fp32, fp16, int8)");
}

std::string local_time_now() {
    const std::time_t now = std::time(nullptr);
    std::tm parts{};
    ::localtime_r(&now, &parts);
    char text[32];
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%S", &parts);
    return text;
}

std::unique_ptr<nvinfer1::IHostMemory> build_engine_from(const std::filesystem::path& onnx,
                                                         nvinfer1::ILogger& logger) {
    std::ifstream in(onnx, std::ios::binary);
    if (!in) {
        throw EngineError("the model file " + onnx.string() + " cannot be read");
    }
    const std::vector<char> model{std::istreambuf_iterator<char>(in),
                                  std::istreambuf_iterator<char>()};

    const std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) {
        throw EngineError("TensorRT could not create a builder");
    }
    // No creation flags: TensorRT 11 networks are always strongly typed.
    const std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
    const std::unique_ptr<nvonnxparser::IParser> parser(
        network ? nvonnxparser::createParser(*network, logger) : nullptr);
    if (!network || !parser) {
        throw EngineError("TensorRT could not create a network for " + onnx.string());
    }
    if (!parser->parse(model.data(), model.size())) {
        std::string errors;
        for (int i = 0; i < parser->getNbErrors(); ++i) {
            errors += (i == 0 ? "" : "; ") + std::string(parser->getError(i)->desc());
        }
        throw EngineError("TensorRT could not parse " + onnx.string() + ": " + errors);
    }
    const std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (!config) {
        throw EngineError("TensorRT could not create a builder configuration");
    }
    apply_build_settings(*config);
    std::unique_ptr<nvinfer1::IHostMemory> engine(
        builder->buildSerializedNetwork(*network, *config));
    if (!engine) {
        throw EngineError("TensorRT could not build an engine from " + onnx.string() +
                          "; see the messages above");
    }
    return engine;
}

struct Tensor {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t bytes = 0;
    void* host = nullptr;    // page-locked
    void* device = nullptr;  // on the GPU
};

}  // namespace

void apply_build_settings(nvinfer1::IBuilderConfig& config) {
    // On Ampere and later GPUs, TF32 would run FP32 layers with 10-bit mantissas.
    config.clearFlag(nvinfer1::BuilderFlag::kTF32);
}

struct TensorRTBackend::Impl {
    TensorRTLogger logger;
    BackendOptions options;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    Tensor input;
    std::vector<Tensor> outputs;
    Outputs output_views;

    ~Impl() {
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
        }
        // The context and the engine go before the memory they point into.
        context.reset();
        engine.reset();
        runtime.reset();
        release(input);
        for (Tensor& tensor : outputs) {
            release(tensor);
        }
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
    }

    static void release(Tensor& tensor) {
        if (tensor.device != nullptr) {
            cudaFree(tensor.device);
        }
        if (tensor.host != nullptr) {
            cudaFreeHost(tensor.host);
        }
        tensor.device = tensor.host = nullptr;
    }

    void load(const std::filesystem::path& onnx, const std::string& source_sha256,
              const std::filesystem::path& cache_dir, const std::string& precision,
              bool build_engine) {
        const std::string hint =
            "build it with: cpp_build_engine <bundle> --precisions " + precision;
        const engine_cache::Record expected = engine_cache::expected_record(
            precision, source_sha256, engine_cache::current_environment(options.device_id));
        const auto cached = engine_cache::load_valid(cache_dir, precision, expected);

        check(cudaSetDevice(options.device_id), "set device");
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) {
            throw EngineError("TensorRT could not create a runtime");
        }
        if (cached) {
            engine.reset(runtime->deserializeCudaEngine(cached->data(), cached->size()));
            if (!engine) {
                // For example made by another TensorRT build that reports the
                // same version.
                detail::log(LogLevel::warning, "the cached " + precision + " engine in " +
                                                   cache_dir.string() +
                                                   " could not be loaded; discarding it");
                engine_cache::discard(cache_dir, precision);
            }
        }
        if (engine) {
            options.engine = "cached";
            return;
        }
        if (!build_engine) {
            throw EngineError("no usable " + precision + " engine in " + cache_dir.string() +
                              "; " + hint);
        }
        detail::log(LogLevel::info,
                    "building the TensorRT " + precision + " engine from " + onnx.string());
        const auto start = std::chrono::steady_clock::now();
        const std::unique_ptr<nvinfer1::IHostMemory> built = build_engine_from(onnx, logger);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        options.build_seconds = std::round(seconds * 10.0) / 10.0;

        engine_cache::Record record = expected;
        record["build_date"] = local_time_now();
        record["build_seconds"] = *options.build_seconds;
        engine_cache::store(cache_dir, precision,
                            {static_cast<const char*>(built->data()), built->size()}, record);
        options.engine = "built";
        engine.reset(runtime->deserializeCudaEngine(built->data(), built->size()));
        if (!engine) {
            throw EngineError("the " + precision + " engine just built from " + onnx.string() +
                              " could not be loaded");
        }
    }

    Tensor describe(const char* name) const {
        if (engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
            throw BackendError(std::string("the network tensor '") + name +
                               "' is not float32; this library feeds and reads float32 only");
        }
        Tensor tensor;
        tensor.name = name;
        const nvinfer1::Dims dims = engine->getTensorShape(name);
        std::size_t count = 1;
        for (int i = 0; i < dims.nbDims; ++i) {
            if (dims.d[i] < 0) {
                throw BackendError(std::string("the network tensor '") + name +
                                   "' has a size that is not fixed; this library needs fixed "
                                   "shapes");
            }
            tensor.shape.push_back(static_cast<std::size_t>(dims.d[i]));
            count *= static_cast<std::size_t>(dims.d[i]);
        }
        tensor.bytes = count * sizeof(float);
        return tensor;
    }

    void allocate(Tensor& tensor) {
        check(cudaHostAlloc(&tensor.host, tensor.bytes, cudaHostAllocDefault),
              "page-locked allocation");
        check(cudaMalloc(&tensor.device, tensor.bytes), "device allocation");
        if (!context->setTensorAddress(tensor.name.c_str(), tensor.device)) {
            throw EngineError("TensorRT refused the memory of tensor '" + tensor.name + "'");
        }
    }

    void prepare() {
        context.reset(engine->createExecutionContext());
        if (!context) {
            throw EngineError("TensorRT could not create an execution context");
        }
        check(cudaStreamCreate(&stream), "stream create");

        bool have_input = false;
        outputs.reserve(static_cast<std::size_t>(engine->getNbIOTensors()));
        for (int i = 0; i < engine->getNbIOTensors(); ++i) {
            const char* name = engine->getIOTensorName(i);
            if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
                if (have_input) {
                    throw BackendError("the network has more than one input; this library "
                                       "feeds exactly one");
                }
                input = describe(name);
                allocate(input);
                have_input = true;
            } else {
                outputs.push_back(describe(name));
                allocate(outputs.back());
            }
        }
        if (!have_input) {
            throw BackendError("the network has no input");
        }
        for (const Tensor& tensor : outputs) {
            output_views[tensor.name] = OutputView{
                {static_cast<const float*>(tensor.host), tensor.bytes / sizeof(float)},
                tensor.shape};
        }
    }
};

TensorRTBackend::TensorRTBackend(const std::filesystem::path& onnx, std::string source_sha256,
                                 const std::filesystem::path& cache_dir, std::string precision,
                                 int device_id, bool build_engine)
    : impl_(std::make_unique<Impl>()) {
    check_precision(precision);
    impl_->options.device_id = device_id;
    impl_->load(onnx, source_sha256, cache_dir, precision, build_engine);
    impl_->prepare();
    detail::log(LogLevel::info, "TensorRT " + precision + " engine (" + impl_->options.engine +
                                    ") on GPU " + std::to_string(device_id));
}

TensorRTBackend::~TensorRTBackend() = default;

std::span<std::byte> TensorRTBackend::input_memory() {
    return {static_cast<std::byte*>(impl_->input.host), impl_->input.bytes};
}

std::vector<std::size_t> TensorRTBackend::input_shape() const {
    return impl_->input.shape;
}

const Outputs& TensorRTBackend::run() {
    Impl& impl = *impl_;
    // The current GPU belongs to the thread, and run() may be called from
    // another thread than the one that built the backend.
    check(cudaSetDevice(impl.options.device_id), "set device");
    check(cudaMemcpyAsync(impl.input.device, impl.input.host, impl.input.bytes,
                          cudaMemcpyHostToDevice, impl.stream),
          "copy to the GPU");
    if (!impl.context->enqueueV3(impl.stream)) {
        throw EngineError("TensorRT execution failed");
    }
    for (const Tensor& tensor : impl.outputs) {
        check(cudaMemcpyAsync(tensor.host, tensor.device, tensor.bytes, cudaMemcpyDeviceToHost,
                              impl.stream),
              "copy from the GPU");
    }
    check(cudaStreamSynchronize(impl.stream), "stream synchronize");
    return impl.output_views;
}

const BackendOptions& TensorRTBackend::options() const {
    return impl_->options;
}

bool TensorRTBackend::engine_is_usable(const std::string& source_sha256,
                                       const std::filesystem::path& cache_dir,
                                       const std::string& precision, int device_id) {
    check_precision(precision);
    const engine_cache::Record expected = engine_cache::expected_record(
        precision, source_sha256, engine_cache::current_environment(device_id));
    const auto cached = engine_cache::load_valid(cache_dir, precision, expected);
    if (!cached) {
        return false;
    }
    check(cudaSetDevice(device_id), "set device");
    TensorRTLogger logger;
    const std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    if (!runtime) {
        throw EngineError("TensorRT could not create a runtime");
    }
    const std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(cached->data(), cached->size()));
    return engine != nullptr;
}

}  // namespace radar_detector::detail
