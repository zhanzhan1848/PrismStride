#include "Observers/Forecast.h"

#include <iostream>
#include <limits>

using namespace prism::neural;

int main() {
    ForecastSession session;
    // More than one tensor batch, including the tail. The fixture is affine
    // both in time and in sample index, so all expected values are known.
    std::vector<float> previous(4101), current(previous.size()), actual(previous.size());
    for (std::size_t i = 0; i < previous.size(); ++i) {
        previous[i] = static_cast<float>(i % 29) + 0.25f;
        current[i] = previous[i] + 0.5f;
        actual[i] = current[i] + 0.5f;
    }
    for (auto domain : {ObservationDomain::Rigid, ObservationDomain::Cloth,
                         ObservationDomain::Water, ObservationDomain::Smoke}) {
        const ObservationOrigin origin{domain, 3, 4, 5, "cpu"};
        Observation a{origin, 9, 12, 0.3, previous};
        Observation b{origin, 10, 14, 0.35, current};
        Observation c{origin, 15, 16, 0.4, actual};
        Forecast prediction;
        ForecastError error;
        if (!session.Predict(a, b, prediction) || prediction.targetDomainStep != 16 ||
            !ForecastSession::Compare(prediction, c, error) || error.samples != actual.size() || error.rmse > 1e-6)
            return 1;
        auto mismatch = c;
        ++mismatch.origin.generation;
        if (ForecastSession::Compare(prediction, mismatch, error)) return 2;
        mismatch = c;
        mismatch.origin.device = "gpu";
        if (ForecastSession::Compare(prediction, mismatch, error)) return 3;
        mismatch = c;
        ++mismatch.origin.topology;
        if (ForecastSession::Compare(prediction, mismatch, error)) return 4;
        mismatch = c;
        mismatch.seconds += 0.03;
        if (ForecastSession::Compare(prediction, mismatch, error) || session.Predict(a, a, prediction)) return 5;
        const auto last = current.back();
        current.back() = std::numeric_limits<float>::quiet_NaN();
        if (session.Predict(a, b, prediction).error != Error::NonFinite || prediction.values != actual) return 6;
        current.back() = last;
    }

    const ObservationOrigin smoke{ObservationDomain::Smoke, 3, 4, 5, "cpu"};
    const float one = 1.f, zero = 0.f;
    Forecast prediction;
    if (!session.Predict({smoke, 1, 1, 1, {&one, 1}}, {smoke, 2, 2, 2, {&zero, 1}}, prediction) ||
        prediction.values != std::vector{0.f}) return 7;
    std::cout << "Verified four domains, partial batches, clock/epoch/topology/device alignment, faults and smoke clipping\n";
}
