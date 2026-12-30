// Loads and checks a model bundle: bundle.json plus the files it lists.
//
// The order matters: the format version is read before anything else is
// interpreted, then the schema, then the checksum of every listed file, so
// that a bundle of another format or with changed files is refused before it
// can run.
#include <radar_detector/bundle.hpp>

#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json-schema.hpp>
#include <nlohmann/json.hpp>

#include <radar_detector/errors.hpp>

#include "bundle_data.hpp"
#include "sha256.hpp"
#include "temporal/contract.hpp"

namespace radar_detector {

namespace {

using nlohmann::json;

constexpr int supported_format_version = 1;

// Keeps the first thing the schema objects to.
class FirstSchemaError : public nlohmann::json_schema::basic_error_handler {
public:
    void error(const json::json_pointer& pointer, const json& instance,
               const std::string& message) override {
        basic_error_handler::error(pointer, instance, message);
        if (!text_.empty()) {
            return;
        }
        std::string where = pointer.to_string();
        if (where.empty()) {
            where = "bundle.json";
        } else {
            where.erase(0, 1);  // the leading '/'
        }
        text_ = where + ": " + message;
        // The value says what was found where a short one is wrong, for
        // example a key that is not allowed.
        if (instance.is_primitive()) {
            text_ += " (found " + instance.dump() + ")";
        }
    }

    const std::string& text() const { return text_; }

private:
    std::string text_;
};

json read_manifest(const std::filesystem::path& manifest) {
    std::ifstream in(manifest, std::ios::binary);
    if (!in) {
        throw BundleError(manifest.string() + " not found");
    }
    try {
        return json::parse(in);
    } catch (const json::parse_error& error) {
        throw BundleError(manifest.string() + " is not valid JSON: " + error.what());
    }
}

void check_format_version(const json& data) {
    std::string found = "None";
    bool supported = false;
    if (data.is_object() && data.contains("bundle_format_version")) {
        const json& version = data.at("bundle_format_version");
        found = version.dump();
        supported = version.is_number_integer() &&
                    version.get<std::int64_t>() == supported_format_version;
    }
    if (!supported) {
        throw BundleError("bundle format version " + found +
                          " is not supported by this library (supported: " +
                          std::to_string(supported_format_version) + ")");
    }
}

void check_schema(const json& data) {
    nlohmann::json_schema::json_validator validator;
    try {
        validator.set_root_schema(json::parse(detail::bundle_schema_text));
    } catch (const std::exception& error) {
        throw BundleError(std::string("the bundle schema built into the library is unusable: ") +
                          error.what());
    }
    FirstSchemaError errors;
    validator.validate(data, errors);
    if (errors) {
        throw BundleError(errors.text());
    }
}

void check_files(const json& data, const std::filesystem::path& folder) {
    for (const auto& [name, entry] : data.at("files").items()) {
        const std::filesystem::path path = folder / name;
        if (!std::filesystem::is_regular_file(path)) {
            throw BundleError(name + " is listed in bundle.json but missing from " +
                              folder.string());
        }
        std::string checksum;
        try {
            checksum = detail::sha256_of_file(path);
        } catch (const std::runtime_error& error) {
            throw BundleError(error.what());
        }
        if (checksum != entry.at("sha256").get<std::string>()) {
            throw BundleError(name +
                              " changed since export: its checksum does not match bundle.json");
        }
    }
}

// A reduced-precision file made from an earlier model.onnx would pass its own
// checksum yet run a different network than the bundle declares.
void check_precision_records(const json& data, const std::filesystem::path& folder) {
    const json& files = data.at("files");
    const std::string source = files.at("model.onnx").at("sha256").get<std::string>();
    for (const auto& [precision, record] : data.at("precision").at("artifacts").items()) {
        const std::string file = record.at("file").get<std::string>();
        if (!files.contains(file)) {
            throw BundleError("precision record " + precision + " names " + file +
                              ", which is not listed under files in bundle.json");
        }
        if (record.at("source_sha256").get<std::string>() != source) {
            throw BundleError("the " + precision + " file " + file +
                              " was made from an earlier model.onnx; make it again with: "
                              "python -m tools.make_precision_models " +
                              folder.string());
        }
    }
}

}  // namespace

Bundle::Bundle(std::shared_ptr<const detail::BundleData> data) : data_(std::move(data)) {}

Bundle Bundle::load(const std::filesystem::path& folder) {
    json raw = read_manifest(folder / "bundle.json");
    check_format_version(raw);
    check_schema(raw);
    check_files(raw, folder);
    check_precision_records(raw, folder);

    auto data = std::make_shared<detail::BundleData>();
    data->folder = folder;
    data->network = raw.at("network").get<std::string>();
    data->dataset = raw.at("dataset").get<std::string>();
    data->class_names = raw.at("outputs").at("classes").get<std::vector<std::string>>();
    data->temporal = detail::contract_from(raw.contains("temporal") ? &raw.at("temporal") : nullptr);
    const json& input = raw.at("input");
    data->input_shape = input.at("shape").get<std::vector<std::int64_t>>();
    data->input_dtype = input.at("dtype").get<std::string>();
    data->input_layout = input.at("layout").get<std::string>();
    data->raw = std::move(raw);
    return Bundle(std::move(data));
}

const std::filesystem::path& Bundle::folder() const {
    return data_->folder;
}

const std::string& Bundle::network() const {
    return data_->network;
}

const std::string& Bundle::dataset() const {
    return data_->dataset;
}

const std::vector<std::string>& Bundle::class_names() const {
    return data_->class_names;
}

const TemporalContract& Bundle::temporal() const {
    return data_->temporal;
}

const std::vector<std::int64_t>& Bundle::input_shape() const {
    return data_->input_shape;
}

const std::string& Bundle::input_dtype() const {
    return data_->input_dtype;
}

const std::string& Bundle::input_layout() const {
    return data_->input_layout;
}

std::filesystem::path Bundle::path(std::string_view file) const {
    return data_->folder / file;
}

const detail::BundleData& Bundle::data() const {
    return *data_;
}

}  // namespace radar_detector
