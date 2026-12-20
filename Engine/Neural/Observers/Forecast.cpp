#include "Forecast.h"

#include "Backends/CPU/Backend.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace prism::neural {
namespace {

std::vector<u8> AffineWeights() {
    const u32 words[] = {
        0x31574e50, 3, 1, 0, 2, 1, 0, 0,
        0, 2, 1, 0, 0, 0,
        std::bit_cast<u32>(-1.f), std::bit_cast<u32>(2.f), std::bit_cast<u32>(0.f)
    };
    std::vector<u8> bytes;
    bytes.reserve(sizeof(words));
    for (u32 word : words) {
        for (unsigned offset = 0; offset < 32; offset += 8)
            bytes.push_back(static_cast<u8>(word >> offset));
    }
    return bytes;
}

} // namespace

ForecastSession::ForecastSession() {
    const ModelSignature signature{{"history", "previous-current.same-units.v1", 2},
                                   {"value", "next.same-units.v1", 1}};
    std::shared_ptr<const DenseModel> network;
    prepared_ = DenseModel::Load(AffineWeights(), {"simulation-observer", "constant-increment", 1},
                                 signature, network);
    if (prepared_) prepared_ = session_.Prepare(std::move(network), kCpuDenseBackend);
}

Status ForecastSession::Predict(const Observation& earlier, const Observation& current, Forecast& result) {
    if (!prepared_) return prepared_;
    if (earlier.origin != current.origin || earlier.worldStep >= current.worldStep ||
        earlier.domainStep >= current.domainStep || !std::isfinite(earlier.seconds) ||
        !std::isfinite(current.seconds) || earlier.seconds >= current.seconds ||
        earlier.values.size() != current.values.size() || current.values.empty())
        return {Error::SchemaMismatch, "observations need matching identity and increasing domain time"};

    const u64 stride = current.domainStep - earlier.domainStep;
    if (stride > std::numeric_limits<u64>::max() - current.domainStep)
        return {Error::OutOfRange, "target step is outside the domain clock"};

    Forecast next{current.origin, current.worldStep, current.domainStep + stride,
                  current.seconds + (current.seconds - earlier.seconds), {}};
    if (!std::isfinite(next.targetSeconds)) return {Error::OutOfRange, "target time is outside the domain clock"};

    const auto& signature = session_.model()->signature();
    const auto& input = signature.input;
    const auto& output = signature.output;
    next.values.resize(current.values.size());
    std::vector<float> features;
    for (std::size_t start = 0; start < next.values.size(); start += signature.maxBatch) {
        const auto count = std::min(signature.maxBatch, next.values.size() - start);
        features.resize(count * 2);
        for (std::size_t i = 0; i < count; ++i) {
            features[2 * i] = earlier.values[start + i];
            features[2 * i + 1] = current.values[start + i];
        }
        if (const auto status = session_.Run(
                {features, input.name, input.schema, count, 2, 2 * sizeof(float)},
                {std::span(next.values).subspan(start, count), output.name, output.schema, count, 1, sizeof(float)});
            !status) return status;
    }
    if (current.origin.domain == ObservationDomain::Smoke)
        for (float& value : next.values) value = std::max(value, 0.f);
    result = std::move(next);
    return {};
}

Status ForecastSession::Compare(const Forecast& prediction, const Observation& actual, ForecastError& result) {
    if (prediction.origin != actual.origin || prediction.targetDomainStep != actual.domainStep ||
        prediction.sourceWorldStep >= actual.worldStep || !std::isfinite(actual.seconds) ||
        std::abs(prediction.targetSeconds - actual.seconds) > 1e-8 ||
        prediction.values.size() != actual.values.size() || actual.values.empty())
        return {Error::SchemaMismatch, "prediction missed the actual generation, topology or target clock"};

    ForecastError comparison{actual.values.size()};
    double squareSum = 0;
    for (std::size_t i = 0; i < actual.values.size(); ++i) {
        const auto difference = std::abs(double(prediction.values[i]) - actual.values[i]);
        if (!std::isfinite(difference)) return {Error::NonFinite, "observation contains non-finite values"};
        squareSum += difference * difference;
        comparison.maxAbsolute = std::max(comparison.maxAbsolute, difference);
    }
    comparison.rmse = std::sqrt(squareSum / static_cast<double>(comparison.samples));
    result = comparison;
    return {};
}

} // namespace prism::neural
