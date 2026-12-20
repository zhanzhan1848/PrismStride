#include "Backends/CPU/Backend.h"
#include "DenseFixture.h"
#include "PlaneChannel.h"

#include <array>
#include <cmath>
#include <iostream>

using namespace prism::neural;
using namespace prism::neural::channel;

int main() {
    const auto bytes = test::AffineFixture();
    std::shared_ptr<const DenseModel> model;
    auto loaded = DenseModel::Load(bytes, {"test", "affine-channel", 1}, Signature(), model);
    Session session("test");
    auto prepared = session.Prepare(model, kCpuDenseBackend);
    if (!loaded || !prepared) {
        std::cerr << loaded.reason << ' ' << prepared.reason << '\n';
        return 1;
    }

    std::vector<Point> points(kMaxBatchRows + 1);
    std::vector<float> features;
    for (const auto count : {std::size_t{1}, std::size_t{257}, kMaxBatchRows}) {
        for (std::size_t i = 0; i < count; ++i) {
            points[i] = {kChannel.length * (i % 65) / 64,
                         kChannel.height * ((i + 43) % 65) / 64};
        }
        const auto normalized = MakeFeatures(kChannel, std::span(points).first(count), features);
        if (!normalized) {
            std::cerr << normalized.reason << '\n';
            return 1;
        }
        std::vector<float> prediction(3 * count);
        const auto inferred = session.Run(
            {features, "xy", "channel.xy.normalized.v1", count, 2, 2 * sizeof(float)},
            {prediction, "uvp", "channel.velocity-pressure.normalized.v1", count, 3, 3 * sizeof(float)});
        if (!inferred) {
            std::cerr << inferred.reason << '\n';
            return 1;
        }
        for (std::size_t i = 0; i < count; ++i) {
            const double x = points[i].x / kChannel.length;
            const double y = points[i].y / kChannel.height;
            if (!(std::abs(prediction[3 * i] - (x + 2 * y)) <= 1e-6 &&
                  std::abs(prediction[3 * i + 1] - (x - y)) <= 1e-6 &&
                  std::abs(prediction[3 * i + 2] - (1 - x)) <= 1e-6)) {
                std::cerr << "Affine channel fixture mismatch at row " << i << '\n';
                return 1;
            }
        }
    }

    const auto savedFeatures = features;
    const std::array outside{Point{0.0, 2 * kChannel.height}};
    Case differentViscosity = kChannel;
    differentViscosity.viscosity *= 2;
    const std::array inside{Point{0.05, 0.005}};
    if (MakeFeatures(kChannel, points, features).error != Error::OutOfRange ||
        MakeFeatures(kChannel, outside, features).error != Error::OutOfRange ||
        MakeFeatures(differentViscosity, inside, features).error != Error::OutOfRange ||
        features != savedFeatures) {
        std::cerr << "Channel domain check did not preserve input state\n";
        return 1;
    }
    std::cout << "Plane-channel affine batches 1, 257 and 4096 checked; 4097 and out-of-domain rejected\n";
    return 0;
}
