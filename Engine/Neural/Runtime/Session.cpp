#include "Session.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>

namespace prism::neural {
namespace {

bool ValidPort(const Port& port, u32 width) {
    return !port.name.empty() && !port.schema.empty() && port.width == width;
}

template<class T>
Status ValidateView(const TensorView<T>& view, const Port& port) {
    if (view.name != port.name || view.schema != port.schema || view.width != port.width) {
        return {Error::SchemaMismatch, "tensor does not match its declared port"};
    }
    if (view.layout != Layout::RowMajor || view.rowStrideBytes != port.width * sizeof(f32)) {
        return {Error::Unsupported, "expected contiguous row-major FP32 tensor"};
    }
    if (view.values.size() < view.rows * port.width) {
        return {Error::OutOfRange, "tensor storage is smaller than its declared shape"};
    }
    return {};
}

bool IsFinite(f32 value) { return std::isfinite(value); }

} // namespace

DenseModel::DenseModel(NeuralNetwork network, ModelRef identity, ModelSignature signature)
    : network_(std::move(network)), identity_(std::move(identity)), signature_(std::move(signature)) {}

Status DenseModel::Load(std::span<const u8> bytes, ModelRef identity, ModelSignature signature,
                        std::shared_ptr<const DenseModel>& out) {
    if (identity.project.empty() || identity.asset.empty() || identity.revision == 0) {
        return {Error::InvalidModel, "model identity requires project, asset and revision"};
    }
    NeuralNetwork network;
    std::string reason;
    if (!ParsePnn(bytes.data(), bytes.size(), network, &reason)) {
        return {Error::InvalidModel, std::move(reason)};
    }
    if (!network.level_res.empty() || network.flags ||
        !std::all_of(network.layers.begin(), network.layers.end(), [](const LayerDesc& layer) {
            return layer.kind == LayerKind::Dense && layer.flags == 0;
        })) {
        return {Error::Unsupported, "session requires a dense model with identity feature encoding"};
    }
    if (!ValidPort(signature.input, network.input_dim) ||
        !ValidPort(signature.output, network.output_dim) ||
        signature.maxBatch == 0 || signature.maxBatch > kMaxBatchRows) {
        return {Error::SchemaMismatch, "model signature does not match its payload or batch limit"};
    }
    out = std::shared_ptr<const DenseModel>(
        new DenseModel(std::move(network), std::move(identity), std::move(signature)));
    return {};
}

Session::Session(std::string project) : project_(std::move(project)) {}

Status Session::Prepare(std::shared_ptr<const DenseModel> model, DenseBackend backend) {
    if (!model || model->identity().project != project_) {
        return {Error::InvalidModel, "model is absent or belongs to another project"};
    }
    if (!backend.forward || backend.name.empty()) {
        return {Error::Unsupported, "no synchronous backend was provided"};
    }
    model_ = std::move(model);
    backend_ = std::move(backend);
    return {};
}

Status Session::Run(const TensorView<const f32>& input, const TensorView<f32>& output) {
    if (!model_) return {Error::Closed, "session has no prepared model"};
    const ModelSignature& signature = model_->signature();
    if (input.rows == 0 || input.rows > signature.maxBatch || input.rows != output.rows) {
        return {Error::OutOfRange, "input and output must have the same supported batch size"};
    }
    if (const auto status = ValidateView(input, signature.input); !status) return status;
    if (const auto status = ValidateView(output, signature.output); !status) return status;

    const auto features = input.values.first(input.rows * input.width);
    const auto destination = output.values.first(output.rows * output.width);
    const auto ordered = std::less<const f32*>{};
    if (ordered(features.data(), destination.data() + destination.size()) &&
        ordered(destination.data(), features.data() + features.size())) {
        return {Error::SchemaMismatch, "input and output storage overlap"};
    }
    if (!std::all_of(features.begin(), features.end(), IsFinite)) {
        return {Error::NonFinite, "input contains a non-finite feature"};
    }
    staged_.resize(destination.size());
    const auto staged = std::span(staged_);
    for (std::size_t row = 0; row < input.rows; ++row) {
        if (!backend_.forward(model_->network_, features.subspan(row * input.width, input.width),
                              staged.subspan(row * output.width, output.width), scratch_)) {
            return {Error::BackendFailure, "backend could not complete the batch"};
        }
    }
    if (!std::all_of(staged.begin(), staged.end(), IsFinite)) {
        return {Error::NonFinite, "backend produced a non-finite result"};
    }
    std::copy(staged.begin(), staged.end(), destination.begin());
    return {};
}

void Session::Close() {
    model_.reset();
    backend_ = {};
    std::vector<f32>{}.swap(scratch_);
    std::vector<f32>{}.swap(staged_);
}

} // namespace prism::neural
