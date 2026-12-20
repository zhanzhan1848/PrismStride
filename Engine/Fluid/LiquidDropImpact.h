#pragma once

#include "Fluid/LiquidSolver.h"

#include <algorithm>
#include <cmath>

namespace prism::fluid {

// Seed the water-release case from its SI dimensions at the requested sample spacing.
inline void AppendDropImpactParticles(std::vector<Particle>& seed, float radius, float depth,
                                      float dropRadius, float spacing, float particleRadius,
                                      float particleMass, float horizontalSpeed, float impactSpeed,
                                      bool conserveAuthoredVolume = false) {
    if (!std::isfinite(radius) || radius <= 0.0f || !std::isfinite(depth) || depth <= 0.0f ||
        !std::isfinite(dropRadius) || dropRadius <= 0.0f || !std::isfinite(spacing) ||
        spacing <= 0.0f || !std::isfinite(particleMass) || particleMass <= 0.0f) return;
    constexpr float pi = 3.14159265358979323846f;
    const float restDensity = particleMass / (spacing * spacing * spacing);
    const float baseY = 2.0f * particleRadius;
    const int layers = conserveAuthoredVolume
        ? std::max(2, int(std::lround(depth / spacing)) + 1)
        : std::max(2, int(std::ceil(depth / spacing)) + 1);
    const float layerSpacing = depth / float(layers - 1);
    const int poolCells = int(std::floor(radius / spacing));
    const float poolLimit = std::max(0.0f, radius - particleRadius);
    const float poolLimitSquared = poolLimit * poolLimit;
    seed.reserve(std::size_t(std::ceil(3.14159265f * radius * radius * depth /
        (spacing * spacing * spacing))) + 512);
    const std::size_t poolStart = seed.size();
    for (int y = 0; y < layers; ++y) {
        for (int z = -poolCells; z <= poolCells; ++z) {
            for (int x = -poolCells; x <= poolCells; ++x) {
                const float px = float(x) * spacing;
                const float pz = float(z) * spacing;
                if (px * px + pz * pz > poolLimitSquared) continue;
                const float vertical = conserveAuthoredVolume
                    ? float(y) * layerSpacing : float(y) * spacing;
                seed.push_back({{px,baseY + vertical,pz},{0,0,0},particleMass});
            }
        }
    }
    const std::size_t poolCount = seed.size() - poolStart;
    if (poolCount == 0) return;
    if (conserveAuthoredVolume) {
        const float poolParticleMass = restDensity * pi * radius * radius * depth /
                                       float(poolCount);
        for (std::size_t index = poolStart; index < seed.size(); ++index)
            seed[index].massKg = poolParticleMass;
    }

    // A spherical sampled water mass falls toward the shallow pool. Its
    // small X component gives the impact an asymmetric crown and sheet.
    const float poolTop = conserveAuthoredVolume
        ? baseY + depth : baseY + float(layers - 1) * spacing;
    const Vec3 dropCenter{0.0f,poolTop + dropRadius + 0.18f,0.0f};
    const int dropCells = int(std::floor(dropRadius / spacing));
    const float dropLimit = std::max(0.0f, dropRadius - 0.25f * spacing);
    const float dropLimitSquared = dropLimit * dropLimit;
    const std::size_t dropStart = seed.size();
    for (int y = -dropCells; y <= dropCells; ++y) {
        for (int z = -dropCells; z <= dropCells; ++z) {
            for (int x = -dropCells; x <= dropCells; ++x) {
                const float dx = float(x) * spacing;
                const float dy = float(y) * spacing;
                const float dz = float(z) * spacing;
                if (dx*dx + dy*dy + dz*dz > dropLimitSquared) continue;
                seed.push_back({{dropCenter[0]+dx,dropCenter[1]+dy,dropCenter[2]+dz},
                    {horizontalSpeed,
                     -impactSpeed,0},particleMass});
            }
        }
    }
    const std::size_t dropCount = seed.size() - dropStart;
    if (dropCount == 0) return;
    if (conserveAuthoredVolume) {
        const float dropParticleMass = restDensity * (4.0f / 3.0f) * pi *
            dropRadius * dropRadius * dropRadius / float(dropCount);
        for (std::size_t index = dropStart; index < seed.size(); ++index)
            seed[index].massKg = dropParticleMass;
    }
}

} // namespace prism::fluid
