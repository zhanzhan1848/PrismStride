#pragma once

#include "Runtime/Session.h"

#include <iosfwd>

namespace prism::neural::channel {

struct Case {
    double height;
    double length;
    double viscosity;
    double pressureDrop;
    double density;
    double outletPressure;
    bool operator==(const Case&) const = default;
};

struct Point {
    double x;
    double y;
};

inline constexpr Case kChannel{0.01, 0.1, 0.001, 0.1, 1000.0, 0.0};
inline constexpr double kCenterSpeed = 0.0125;
inline constexpr double kFlowPerWidth = 8.333333333333333e-5;

ModelSignature Signature();
Status MakeFeatures(const Case& physicalCase, std::span<const Point> points,
                    std::vector<float>& out);

struct ReferenceMetrics {
    std::size_t samples = 0;
    double maxVelocityError = 0;
    double maxPressureError = 0;
    double maxFlowRelativeError = 0;
};

// Read three SI sections at inlet, midpoint and outlet, with 64 equal intervals
// per section and a zero-gauge outlet. Each row holds x, y, u, v and p.
Status CheckReferenceField(std::istream& field, ReferenceMetrics& out);
Status PredictField(std::istream& input, std::span<const u8> model, std::ostream& output);

} // namespace prism::neural::channel
