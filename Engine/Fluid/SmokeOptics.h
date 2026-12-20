#pragma once

#include "../Common/PrismNamespace.h"
#include <algorithm>
#include <cmath>

namespace prism::fluid {

// The thin, hot perimeter of newly burning gas has little scattering soot.
inline float FlameScatteringDensity(float density, float temperatureKelvin) {
    if (temperatureKelvin <= 720.0f || density >= 0.145f) return density;
    const auto smooth = [](float t) {
        t = std::clamp(t, 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };
    const float body = smooth((density - 0.028f) / (0.145f - 0.028f));
    return density * std::lerp(1.0f, body * body, smooth((temperatureKelvin - 720.0f) / 330.0f));
}

} // namespace prism::fluid
