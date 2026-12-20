#pragma once

#include "Engine/Fluid/LiquidSolver.h"

#include <cstdint>
#include <string>
#include <vector>

namespace prism::graphics::rhi { class RHIDeviceBase; }
namespace prism::graphics::fluid { class FluidComputeSession; class FluidExtrasComputeSession; }

namespace prism::fluid {

struct CoupledWaterSphereConfig {
    LiquidConfig liquid{};
    float particleSpacingMeters{0.07f};
    float poolRadiusMeters{0.62f};
    float poolDepthMeters{0.56f};
    float sphereRadiusMeters{0.14f};
    float sphereDensityRatio{0.40f};
    float sphereDragPerSecond{1.8f};
    Vec3 sphereInitialPositionMeters{0.0f, 0.59f, 0.0f};
    Vec3 sphereInitialVelocityMetersPerSecond{0.0f, -0.12f, 0.0f};
};

struct CoupledWaterSphereState {
    Vec3 spherePositionMeters{};
    Vec3 sphereVelocityMetersPerSecond{};
    float sphereRadiusMeters{0.0f};
    float sphereMassKg{0.0f};
    float sphereFloorClearanceMeters{0.0f};
    float localWaterSurfaceYMeters{0.0f};
    float submergedFraction{0.0f};
    Vec3 sphereHydrodynamicForceNewtons{};
    Vec3 waterReactionImpulseNewtonSeconds{};
    double seconds{0.0};
    std::uint64_t stepIndex{0};
};

// Portable native PBF water and rigid-sphere reference example. Both bodies
// advance on the same deterministic 120 Hz SI-space clock. Buoyancy, drag and
// fluid-contact impulses are applied as equal and opposite momentum changes.
class CoupledWaterSphere {
public:
    bool Configure(const CoupledWaterSphereConfig& config, std::string& error);
    bool Advance(double elapsedSeconds, std::string& error);
    bool AdvanceFixedStep(std::string& error);
    bool AdvanceFixedStepGpu(graphics::rhi::RHIDeviceBase& device,
                             graphics::fluid::FluidComputeSession& liquidCompute,
                             graphics::fluid::FluidExtrasComputeSession& extrasCompute,
                             std::string& error);
    bool ApplySphereImpulse(const Vec3& impulseNewtonSeconds);
    void Reset();

    const std::vector<Particle>& waterParticles() const noexcept { return liquid_.particles(); }
    const CoupledWaterSphereState& state() const noexcept { return state_; }
    const LiquidConfig& liquidConfig() const noexcept { return liquid_.config(); }
    const CoupledWaterSphereConfig& config() const noexcept { return config_; }
    bool configured() const noexcept { return configured_; }

    static constexpr double FixedTimeStepSeconds() { return 1.0 / 120.0; }

private:
    bool Step(std::string& error);
    bool SampleWaterSurface(float x, float z, float& surfaceYMeters) const;
    Vec3 ApplyWaterReactionImpulse(const Vec3& bodyImpulseNewtonSeconds);

    CoupledWaterSphereConfig config_{};
    LiquidSolver liquid_;
    CoupledWaterSphereState state_{};
    float initialWaterSurfaceYMeters_{0.0f};
    double accumulatorSeconds_{0.0};
    bool configured_{false};
};

} // namespace prism::fluid
