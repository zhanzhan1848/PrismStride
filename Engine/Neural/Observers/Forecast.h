#pragma once

#include "Runtime/Session.h"

namespace prism::neural {

enum class ObservationDomain { Rigid, Cloth, Water, Smoke };

struct ObservationOrigin {
    ObservationDomain domain{};
    u64 owner = 0;
    u64 generation = 0;
    u64 topology = 0;
    std::string device;
    bool operator==(const ObservationOrigin&) const = default;
};

struct Observation {
    ObservationOrigin origin;
    u64 worldStep = 0;
    u64 domainStep = 0;
    double seconds = 0;
    std::span<const float> values;
};

struct Forecast {
    ObservationOrigin origin;
    u64 sourceWorldStep = 0;
    u64 targetDomainStep = 0;
    double targetSeconds = 0;
    std::vector<float> values;
};

struct ForecastError {
    std::size_t samples = 0;
    double rmse = 0;
    double maxAbsolute = 0;
};

class ForecastSession final {
public:
    ForecastSession();

    /// Forecast an equally spaced observation in the same domain and generation.
    Status Predict(const Observation& earlier, const Observation& current, Forecast& result);
    static Status Compare(const Forecast& prediction, const Observation& actual, ForecastError& result);

private:
    Session session_{"simulation-observer"};
    Status prepared_;
};

} // namespace prism::neural
