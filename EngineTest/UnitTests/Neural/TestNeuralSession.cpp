#include "Backends/CPU/Backend.h"
#include "DenseFixture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <tuple>

using namespace prism::neural;

namespace {

int failures = 0;

void Check(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << message << '\n';
        ++failures;
    }
}

void Check(Status status, std::string_view message) {
    if (!status) {
        std::cerr << message << ": " << status.reason << '\n';
        ++failures;
    }
}

void WriteWord(std::vector<u8>& bytes, std::size_t word, u32 value) {
    for (std::size_t i = 0; i < 4; ++i) {
        bytes[word * 4 + i] = static_cast<u8>(value >> (8 * i));
    }
}

void TestReader(const std::filesystem::path& fixtures) {
    NeuralNetwork network;
    std::string error;
    Check(LoadPnnFile((fixtures / "test_image.pnn").string(), network, &error), "new header reads v1");
    Check(network.version == 1 && !network.table.empty(), "v1 retains its encoding");
    Check(LoadPnnFile((fixtures / "denoiser.pnn").string(), network, &error), "new header reads v2");
    Check(network.version == 2 && network.layers.size() == 4, "v2 retains all four layers");

    const auto valid = test::AffineFixture();
    Check(ParsePnn(valid.data(), valid.size(), network, &error), "read dense fixture");
    const auto originalWeights = network.weights;
    const auto expectRejected = [&](std::span<const u8> bytes, const char* diagnostic) {
        const bool loaded = ParsePnn(bytes.data(), bytes.size(), network, &error);
        Check(!loaded && error.find(diagnostic) != std::string::npos, diagnostic);
        Check(network.weights == originalWeights, "rejected file preserves the published model");
    };
    expectRejected(std::span(valid).first(20), "truncated header");
    expectRejected(std::span(valid).first(valid.size() - 1), "truncated payload");
    auto rejected = valid;
    rejected.push_back(0);
    expectRejected(rejected, "trailing payload");
    for (const auto& mutation : std::array{
             std::tuple{0u, 0u, "bad magic"},
             std::tuple{6u, 0xffffffffu, "invalid hash encoding"},
             std::tuple{9u, 0xffffffffu, "implausible layer dims"},
             std::tuple{11u, 3u, "unknown activation"},
             std::tuple{11u, 9u, "unknown activation"},
             std::tuple{14u, 0x7f800000u, "non-finite coefficient"}}) {
        rejected = valid;
        const auto [word, value, diagnostic] = mutation;
        WriteWord(rejected, word, value);
        expectRejected(rejected, diagnostic);
    }
}

void TestSessions() {
    const ModelSignature signature{{"xy", "channel.xy.v1", 2},
                                   {"uvp", "channel.uvp.v1", 3}};
    const ModelRef identity{"project-a", "plane", 1};
    const auto bytes = test::AffineFixture();
    std::shared_ptr<const DenseModel> model;
    Check(DenseModel::Load(bytes, identity, signature, model), "load dense model");
    if (!model) return;

    Session first("project-a"), second("project-a"), other("project-b");
    Check(first.Prepare(model, kCpuDenseBackend), "prepare first session");
    Check(second.Prepare(model, kCpuDenseBackend), "prepare second session");
    Check(first.backendName() == "CPU" && first.model() == second.model(),
          "two sessions share the same model and report their backend");
    Check(other.Prepare(model, kCpuDenseBackend).error == Error::InvalidModel,
          "a different project cannot acquire the model");

    std::vector<float> features(2 * kMaxBatchRows);
    std::vector<float> results(3 * kMaxBatchRows + 2, -42.0f);
    for (const auto rows : {std::size_t{1}, std::size_t{257}, kMaxBatchRows}) {
        for (std::size_t i = 0; i < rows; ++i) {
            features[2 * i] = float(i % 64) / 64.0f;
            features[2 * i + 1] = float((i + 17) % 128) / 128.0f;
        }
        const TensorView<const float> input{features, "xy", "channel.xy.v1", rows, 2, 8};
        const TensorView<float> output{std::span(results).subspan(1), "uvp", "channel.uvp.v1", rows, 3, 12};
        Check(first.Run(input, output), "run dense batch");
        for (std::size_t i = 0; i < rows; ++i) {
            const float x = features[2 * i];
            const float y = features[2 * i + 1];
            Check(std::fabs(results[3 * i + 1] - (x + 2 * y)) <= 1e-6f &&
                  std::fabs(results[3 * i + 2] - (x - y)) <= 1e-6f &&
                  std::fabs(results[3 * i + 3] - (1 - x)) <= 1e-6f, "affine row");
        }
        Check(results.front() == -42 && results[3 * rows + 1] == -42, "output guards");
    }

    std::array<float, 3> smallInput{0.5f, 0.25f, -7.0f}, outputStorage{};
    TensorView<const float> input{smallInput, "xy", "channel.xy.v1", 1, 2, 8};
    TensorView<float> output{outputStorage, "uvp", "channel.uvp.v1", 1, 3, 12};
    const auto expectRejected = [&](auto in, auto out, Error error) {
        outputStorage.fill(-7);
        const auto status = first.Run(in, out);
        Check(status.error == error && !status.reason.empty(), "specific run error");
        Check(outputStorage == std::array{-7.f, -7.f, -7.f}, "rejected batch preserves output");
    };
    auto bad = input;
    bad.layout = Layout::ColumnMajor;
    expectRejected(bad, output, Error::Unsupported);
    bad = input;
    bad.rowStrideBytes = 16;
    expectRejected(bad, output, Error::Unsupported);
    bad = input;
    bad.values = bad.values.first(1);
    expectRejected(bad, output, Error::OutOfRange);
    bad = input;
    bad.values = outputStorage;
    expectRejected(bad, output, Error::SchemaMismatch);
    bad = input;
    bad.rows = kMaxBatchRows + 1;
    auto badOutput = output;
    badOutput.rows = bad.rows;
    expectRejected(bad, badOutput, Error::OutOfRange);
    badOutput = output;
    badOutput.schema = "color.linear.rgb.v1";
    expectRejected(input, badOutput, Error::SchemaMismatch);
    smallInput[0] = std::numeric_limits<float>::infinity();
    expectRejected(input, output, Error::NonFinite);

    auto copy = model;
    Check(DenseModel::Load(std::span(bytes).first(3), identity, signature, copy).error == Error::InvalidModel &&
          copy == model, "failed model load retains old model");
    Check(first.Prepare(copy, {}).error == Error::Unsupported && first.model() == model.get(),
          "failed hot swap retains prepared session");
    smallInput[0] = 0.5f;
    Check(first.Run(input, output), "old model still runs");
    Check(outputStorage == std::array{1.f, 0.25f, 0.5f}, "old model still returns the same values");
    first.Close();
    first.Close();
    Check(first.Run(input, output).error == Error::Closed, "close is repeatable");
    smallInput[0] = 0.25f;
    Check(second.Run(input, output), "second session survives closing the first");
    Check(outputStorage == std::array{0.75f, 0.f, 0.75f}, "session runs with new inputs");

    // Reject the second row after the first has executed to exercise transactional output.
    const DenseBackend failsOnSecondRow{"failing fixture",
        [](const NeuralNetwork& net, std::span<const float> row, std::span<float> result,
           std::vector<float>& scratch) {
            return row[0] < 1 && ReferenceForwardDense(net, row, result, scratch);
        }};
    const std::array<float, 4> twoRows{0.25f, 0.5f, 1.f, 0.5f};
    std::array<float, 6> twoResults{-1, -1, -1, -1, -1, -1};
    Check(first.Prepare(model, failsOnSecondRow), "prepare injected backend");
    const auto failed = first.Run({twoRows, "xy", "channel.xy.v1", 2, 2, 8},
                                  {twoResults, "uvp", "channel.uvp.v1", 2, 3, 12});
    Check(failed.error == Error::BackendFailure && twoResults == std::array{-1.f, -1.f, -1.f, -1.f, -1.f, -1.f},
          "failure after the first row preserves the entire destination");
    std::cout << "Dense CPU batches tested: 1, 257, 4096; 4097 rejected\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    TestReader(argv[1]);
    TestSessions();
    return failures == 0 ? 0 : 1;
}
