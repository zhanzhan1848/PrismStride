#pragma once

#include "../Common/PrismNamespace.h"
#include <array>
#include <span>

namespace prism::fluid {

// Directions and flow are in the horizontal world XZ plane. Wavelength,
// amplitude and constant water depth are metres; phase is in radians.
struct OceanWave {
    float wavelength, amplitude, directionX, directionZ, steepness, phase;
};

inline constexpr std::array<OceanWave, 2> kOceanPresetWaves{{
    {3.0f, 0.12f, 1.0f, 0.4f, 0.5f, 0.0f},
    {1.2f, 0.04f, -0.2f, 1.0f, 0.3f, 1.0f}
}};

struct OceanSample {
    std::array<float, 3> position, normal, velocity;
};

// An optional bilinear current patch in world metres. The four additional
// velocities (X,Z in m/s) are ordered by increasing X, then increasing Z.
struct OceanFlowMap {
    float minX{}, maxX{}, minZ{}, maxZ{};
    std::array<std::array<float, 2>, 4> currents{};
    bool valid() const;
};

// Parametric Gerstner surface with finite-depth dispersion and local currents.
// Reject overturning spectra and non-finite inputs without changing the result.
bool SampleOcean(std::span<const OceanWave> waves, float depth, float flowX, float flowZ,
                 float x, float z, double seconds, OceanSample& result,
                 const OceanFlowMap* flowMap = nullptr);

} // namespace prism::fluid
