#include "Fluid/WaterFountain.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace prism::fluid {
namespace {

constexpr double kMaximumAdvanceSeconds = 0.25;
constexpr float kReferenceParticleSpacingMeters = 0.07f;
bool finite(float value) { return std::isfinite(value); }

} // namespace

bool WaterFountain::Configure(const WaterFountainConfig& requested, std::string& error) {
    if (!finite(requested.particleSpacingMeters) || requested.particleSpacingMeters < 0.045f ||
        requested.particleSpacingMeters > 0.20f ||
        !finite(requested.emissionPositionXMeters) ||
        requested.emissionPositionXMeters < -0.65f || requested.emissionPositionXMeters > 0.65f ||
        !finite(requested.emissionHeightMeters) || requested.emissionHeightMeters < 0.12f ||
        requested.emissionHeightMeters > 1.5f ||
        !finite(requested.horizontalSpeedMetersPerSecond) ||
        requested.horizontalSpeedMetersPerSecond < -3.0f || requested.horizontalSpeedMetersPerSecond > 3.0f ||
        !finite(requested.jetSpeedMetersPerSecond) || requested.jetSpeedMetersPerSecond < 2.0f ||
        requested.jetSpeedMetersPerSecond > 12.0f ||
        !finite(requested.particleLifetimeSeconds) || requested.particleLifetimeSeconds < 0.5f ||
        requested.particleLifetimeSeconds > 4.0f) {
        error = "Invalid water fountain configuration";
        return false;
    }

    LiquidConfig liquid;
    liquid.bounds = {{-0.78f,0.0f,-0.78f},{0.78f,4.2f,0.78f}};
    liquid.smoothingRadiusMeters = 2.0f * requested.particleSpacingMeters;
    liquid.particleRadiusMeters = 0.3125f * requested.particleSpacingMeters;
    liquid.maximumStepSeconds = float(FixedTimeStepSeconds());
    liquid.solverIterations = 4;
    liquid.collisionDamping = 0.08f;
    LiquidSolver candidate;
    if (!candidate.Configure(liquid)) {
        error = "Could not configure the fountain liquid solver";
        return false;
    }

    const float particleMass = liquid.restDensityKgPerM3 * requested.particleSpacingMeters *
                               requested.particleSpacingMeters * requested.particleSpacingMeters;
    std::vector<Particle> pool;
    constexpr float poolRadius = 0.48f;
    constexpr float poolDepth = 0.12f;
    const float spacing = requested.particleSpacingMeters;
    const int horizontalCells = int(std::floor(poolRadius / spacing));
    const int verticalLayers = std::max(2, int(std::ceil(poolDepth / spacing)));
    const float floorCenterY = liquid.particleRadiusMeters;
    for (int y = 0; y < verticalLayers; ++y) {
        for (int z = -horizontalCells; z <= horizontalCells; ++z) {
            for (int x = -horizontalCells; x <= horizontalCells; ++x) {
                const float px = float(x) * spacing;
                const float pz = float(z) * spacing;
                if (px * px + pz * pz > poolRadius * poolRadius) continue;
                pool.push_back({{px,floorCenterY + float(y) * spacing,pz},
                    {0.0f,0.0f,0.0f},particleMass});
            }
        }
    }
    if (!candidate.AddParticles(pool)) {
        error = "Could not seed the fountain pool";
        return false;
    }
    const double rateScale = std::pow(double(kReferenceParticleSpacingMeters) /
                                      requested.particleSpacingMeters, 3.0);
    const double emissionRate = rateScale / FixedTimeStepSeconds();
    const double capacity = std::ceil(double(requested.particleLifetimeSeconds) * emissionRate);
    if (!std::isfinite(capacity) || capacity <= 0.0 ||
        capacity > double(std::numeric_limits<std::size_t>::max())) {
        error = "Invalid fountain recirculation capacity";
        return false;
    }
    Reset();
    solver_ = std::move(candidate);
    config_ = requested;
    particleMassKg_ = particleMass;
    poolParticleCount_ = pool.size();
    emissionCapacity_ = static_cast<std::size_t>(capacity);
    emissionRateScale_ = rateScale;
    configured_ = true;
    error.clear();
    return true;
}

Particle WaterFountain::MakeFountainParticle(std::uint64_t ordinal) const {
    const float phase = 2.39996323f * float(ordinal) +
                        float(config_.seed & 0xffffu) * 0.0000958738f;
    const float radius = config_.particleSpacingMeters * (0.10f + 0.24f * float(ordinal % 4u));
    const float radialX = std::cos(phase), radialZ = std::sin(phase);
    const bool spray = ordinal % 7u == 0u;
    const float spraySign = (ordinal / 7u) % 2u == 0u ? -1.0f : 1.0f;
    const float spraySpeed = spray ? spraySign * (1.35f + 0.12f * float((ordinal / 7u) % 3u)) : 0.0f;
    const float height = config_.emissionHeightMeters;
    const float speedVariation = 0.008f * float(int(ordinal % 5u) - 2);
    const float lateralPosition = radius * radialZ + (spray ? 0.05f * spraySign : 0.0f);
    const Vec3 velocity{config_.horizontalSpeedMetersPerSecond + 0.04f * radialX,
        config_.jetSpeedMetersPerSecond * (1.0f + speedVariation) + (spray ? 0.45f : 0.0f),
        spraySpeed};
    return {{config_.emissionPositionXMeters + radius * radialX, height, lateralPosition},
            velocity,particleMassKg_};
}

bool WaterFountain::EmitParticle(std::string& error) {
    const Particle particle = MakeFountainParticle(emittedCount_);
    if (emittedCount_ < emissionCapacity_) {
        if (!solver_.AddParticles({particle})) {
            error = "Could not emit a fountain particle";
            return false;
        }
    } else {
        const std::size_t recycled = poolParticleCount_ +
            static_cast<std::size_t>(emittedCount_ % emissionCapacity_);
        if (!solver_.SetParticleState(recycled,particle)) {
            error = "Could not recycle a fountain particle";
            return false;
        }
    }
    ++emittedCount_;
    return true;
}

bool WaterFountain::AdvanceFixedStep(std::string& error) {
    if (!configured_) {
        error = "Water fountain is not configured";
        return false;
    }
    if (!solver_.Step(float(FixedTimeStepSeconds()))) {
        error = "Fountain liquid solver rejected its fixed step";
        return false;
    }
    timeSeconds_ += FixedTimeStepSeconds();
    ++stepIndex_;
    emissionAccumulator_ += emissionRateScale_;
    while (emissionAccumulator_ + 1.0e-10 >= 1.0) {
        if (!EmitParticle(error)) return false;
        emissionAccumulator_ -= 1.0;
    }
    error.clear();
    return true;
}

bool WaterFountain::Advance(double elapsedSeconds, std::string& error) {
    if (!configured_ || !std::isfinite(elapsedSeconds) || elapsedSeconds < 0.0 ||
        elapsedSeconds > kMaximumAdvanceSeconds) {
        error = "Invalid water fountain elapsed time";
        return false;
    }
    const double total = elapsedSeconds + advanceAccumulatorSeconds_;
    const auto steps = static_cast<std::uint32_t>(std::floor((total + 1.0e-10) / FixedTimeStepSeconds()));
    for (std::uint32_t i = 0; i < steps; ++i)
        if (!AdvanceFixedStep(error)) return false;
    advanceAccumulatorSeconds_ = std::max(0.0,total-double(steps)*FixedTimeStepSeconds());
    return true;
}

bool WaterFountain::BuildSurface(const LiquidSurfaceMeshConfig& config,
                                 LiquidSurfaceMeshData& output, std::string& error) const {
    if (!configured_) {
        error = "Water fountain is not configured";
        return false;
    }
    return BuildLiquidSurfaceMesh(solver_.particles(),config,output,&error);
}

void WaterFountain::Reset() {
    solver_.Reset();
    poolParticleCount_ = 0;
    emissionCapacity_ = 0;
    timeSeconds_ = 0.0;
    advanceAccumulatorSeconds_ = 0.0;
    emissionAccumulator_ = 0.0;
    emissionRateScale_ = 1.0;
    stepIndex_ = 0;
    emittedCount_ = 0;
    particleMassKg_ = 0.0f;
    configured_ = false;
}

} // namespace prism::fluid
