#pragma once

#include "../Core/PnnModel.h"

#include <memory>
#include <span>
#include <string_view>

namespace prism::neural {

enum class Error {
    None,
    InvalidModel,
    SchemaMismatch,
    OutOfRange,
    Unsupported,
    Closed,
    NonFinite,
    BackendFailure,
    Busy,
    BudgetExceeded,
    Cancelled,
    DeviceLost
};

struct Status {
    Error error = Error::None;
    std::string reason;
    explicit operator bool() const { return error == Error::None; }
};

struct ModelRef {
    std::string project;
    std::string asset;
    std::uint64_t revision = 0;
};

struct Port {
    std::string name;
    std::string schema;
    std::size_t width = 0;
};

inline constexpr std::size_t kMaxBatchRows = 4096;

struct ModelSignature {
    Port input;
    Port output;
    std::size_t maxBatch = kMaxBatchRows;
};

enum class Layout { RowMajor, ColumnMajor };

template<class T>
struct TensorView {
    std::span<T> values;
    std::string_view name;
    std::string_view schema;
    std::size_t rows = 0;
    std::size_t width = 0;
    std::size_t rowStrideBytes = 0;
    Layout layout = Layout::RowMajor;
};

class DenseModel final {
public:
    /// The caller resolves the bytes and their identity in the owning project.
    static Status Load(std::span<const u8> bytes, ModelRef identity, ModelSignature signature,
                       std::shared_ptr<const DenseModel>& out);

    const ModelRef& identity() const { return identity_; }
    const ModelSignature& signature() const { return signature_; }

private:
    friend class Session;
    DenseModel(NeuralNetwork network, ModelRef identity, ModelSignature signature);

    NeuralNetwork network_;
    ModelRef identity_;
    ModelSignature signature_;
};

// The host chooses a synchronous implementation. The implementation owns
// neither the model nor the caller's tensors, and may reuse the session scratch.
struct DenseBackend {
    std::string name;
    bool (*forward)(const NeuralNetwork&, std::span<const f32>, std::span<f32>,
                    std::vector<f32>&) = nullptr;
};

class Session final {
public:
    explicit Session(std::string project);
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Status Prepare(std::shared_ptr<const DenseModel> model, DenseBackend backend);
    Status Run(const TensorView<const f32>& input, const TensorView<f32>& output);
    void Close();

    const DenseModel* model() const { return model_.get(); }
    std::string_view backendName() const { return backend_.name; }

private:
    std::string project_;
    std::shared_ptr<const DenseModel> model_;
    DenseBackend backend_;
    std::vector<f32> scratch_;
    std::vector<f32> staged_;
};

} // namespace prism::neural
