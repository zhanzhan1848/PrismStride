#pragma once

#include "Fluid/LiquidSolver.h"

#include <cmath>
#include <cstdint>
#include <vector>
#include <utility>

namespace prism::fluid {

// The gate is open at t=0. A stationary reservoir at the left end of the
// flume collapses under gravity and advances over the initially dry bed.
inline bool InitializeDamBreak(LiquidSolver& liquid, float spacing = 0.09f) {
    if (!std::isfinite(spacing) || spacing < 0.045f || spacing > 0.20f) return false;
    LiquidConfig config;
    config.bounds = {{-1.30f, 0.0f, -0.40f}, {1.30f, 1.50f, 0.40f}};
    config.particleRadiusMeters = spacing * 0.3125f;
    config.smoothingRadiusMeters = spacing * 2.0f;
    config.maximumStepSeconds = 1.0f / 120.0f;

    constexpr float fillWidthMeters = 0.54f;
    constexpr float fillDepthMeters = 0.81f;
    constexpr float fillHeightMeters = 0.99f;
    const unsigned columns = static_cast<unsigned>(std::lround(fillWidthMeters / spacing));
    const unsigned layers = static_cast<unsigned>(std::lround(fillHeightMeters / spacing));
    const unsigned rows = static_cast<unsigned>(std::lround(fillDepthMeters / spacing));
    const float stepX = fillWidthMeters / float(columns);
    const float stepY = fillHeightMeters / float(layers);
    const float stepZ = fillDepthMeters / float(rows);
    std::vector<Particle> particles;
    particles.reserve(columns * layers * rows);
    for (unsigned y = 0; y < layers; ++y) {
        for (unsigned z = 0; z < rows; ++z) {
            for (unsigned x = 0; x < columns; ++x) {
                const Vec3 position{
                    config.bounds.minimum[0] + (float(x) + 0.5f) * stepX,
                    (float(y) + 0.5f) * stepY,
                    -0.5f * fillDepthMeters + (float(z) + 0.5f) * stepZ
                };
                particles.push_back({position, {}, 0.0f});
            }
        }
    }
    const float massPerParticle = config.restDensityKgPerM3 * fillWidthMeters *
        fillHeightMeters * fillDepthMeters / float(particles.size());
    for (Particle& particle : particles) particle.massKg = massPerParticle;
    LiquidSolver candidate;
    if (!candidate.Configure(config) || !candidate.AddParticles(particles)) return false;
    liquid = std::move(candidate);
    return true;
}

} // namespace prism::fluid
