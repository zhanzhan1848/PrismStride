#ifdef NDEBUG
#undef NDEBUG
#endif

#include "Engine/Fluid/FluidReferenceQuality.h"
#include "Engine/Fluid/LiquidDropImpact.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace prism::fluid;

struct DropTierResult {
    std::size_t particleCount{};
    std::size_t crownParticleCount{};
    std::size_t meshVertexCount{};
    float poolMassKg{};
    float dropMassKg{};
    float totalMassKg{};
};

static DropTierResult run_tier(FluidReferenceQuality quality) {
    const WaterReferenceResolution resolution = WaterDropReferenceResolution(quality);
    const float spacing = resolution.particleSpacingMeters;
    LiquidConfig config;
    config.bounds = {{-0.6f, 0.0f, -0.6f}, {0.6f, 2.0f, 0.6f}};
    config.smoothingRadiusMeters = 2.0f * spacing;
    config.particleRadiusMeters = 0.3125f * spacing;
    config.maximumStepSeconds = 1.0f / 120.0f;

    LiquidSolver liquid;
    assert(liquid.Configure(config));
    std::vector<Particle> seed;
    AppendDropImpactParticles(seed, 0.48f, 0.082f, 0.175f, spacing,
        config.particleRadiusMeters, config.restDensityKgPerM3 * spacing * spacing * spacing,
        0.25f, 3.15f, true);
    assert(liquid.AddParticles(seed));

    DropTierResult result;
    result.particleCount = seed.size();
    for (const Particle& particle : seed) {
        if (particle.position[1] < 0.2f) result.poolMassKg += particle.massKg;
        else result.dropMassKg += particle.massKg;
    }
    result.totalMassKg = liquid.total_mass_kg();
    assert(std::abs(result.poolMassKg - 59.353f) < 0.01f);
    assert(std::abs(result.dropMassKg - 22.449f) < 0.01f);
    assert(std::abs(result.totalMassKg - 81.802f) < 0.01f);

    for (int step = 0; step < 60; ++step) assert(liquid.Step(1.0f / 120.0f));
    for (const Particle& particle : liquid.particles())
        if (particle.position[1] > 0.142f) ++result.crownParticleCount;
    assert(result.crownParticleCount > 0);

    LiquidSurfaceMeshData mesh;
    std::string error;
    assert(BuildLiquidSurfaceMesh(liquid.particles(), resolution.surfaceMesh, mesh, &error));
    assert(!mesh.vertices.empty() && mesh.indices.size() % 3 == 0);
    result.meshVertexCount = mesh.vertices.size();
    return result;
}

int main() {
    const DropTierResult standard = run_tier(FluidReferenceQuality::Standard);
    const DropTierResult high = run_tier(FluidReferenceQuality::High);
    std::printf("Drop impact standard: %zu particles, %zu crown particles, %zu mesh vertices\n",
        standard.particleCount, standard.crownParticleCount, standard.meshVertexCount);
    std::printf("Drop impact high: %zu particles, %zu crown particles, %zu mesh vertices\n",
        high.particleCount, high.crownParticleCount, high.meshVertexCount);
    assert(high.particleCount > standard.particleCount * 3);
    assert(high.meshVertexCount > standard.meshVertexCount);
    assert(std::abs(high.poolMassKg - standard.poolMassKg) < 0.01f);
    assert(std::abs(high.dropMassKg - standard.dropMassKg) < 0.01f);
    assert(std::abs(high.totalMassKg - standard.totalMassKg) < 0.01f);
}
