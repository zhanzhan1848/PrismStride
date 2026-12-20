#pragma once

#include "Fluid/LiquidSolver.h"
#include "Fluid/LiquidSurfaceMesh.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace prism::graphics::rhi { class RHIDeviceBase; }
namespace prism::graphics::fluid { class FluidComputeSession; }

namespace prism::fluid {

struct WaterFountainConfig {
    float particleSpacingMeters{0.070f};
    float emissionPositionXMeters{-0.42f};
    float emissionHeightMeters{0.18f};
    float horizontalSpeedMetersPerSecond{0.82f};
    float jetSpeedMetersPerSecond{5.0f};
    float particleLifetimeSeconds{2.05f};
    std::uint32_t seed{417u};
};

inline constexpr LiquidSurfaceMeshConfig kFountainSurfaceMesh{
    0.03f,0.125f,0.72f,1u << 20,1u << 20};

// A deterministic PBF fountain. Emitted parcels recycle into the pool after
// their airborne lifetime so the live particle count remains bounded.
class WaterFountain {
public:
    bool Configure(const WaterFountainConfig& config, std::string& error);
    bool Advance(double elapsedSeconds, std::string& error);
    bool AdvanceFixedStep(std::string& error);
    bool AdvanceFixedStepGpu(graphics::rhi::RHIDeviceBase& device,
                             graphics::fluid::FluidComputeSession& compute,
                             std::string& error);
    bool BuildSurface(const LiquidSurfaceMeshConfig& config,
                      LiquidSurfaceMeshData& output, std::string& error) const;
    void Reset();

    const std::vector<Particle>& particles() const { return solver_.particles(); }
    double time_seconds() const { return timeSeconds_; }
    std::uint64_t step_index() const { return stepIndex_; }
    std::uint64_t emitted_count() const { return emittedCount_; }
    std::size_t pool_particle_count() const { return poolParticleCount_; }
    std::size_t emission_capacity() const { return emissionCapacity_; }
    std::uint64_t recycled_particle_count() const {
        return emittedCount_ > emissionCapacity_ ? emittedCount_ - emissionCapacity_ : 0;
    }
    std::size_t particle_count() const { return solver_.particles().size(); }
    const WaterFountainConfig& config() const { return config_; }
    static constexpr double FixedTimeStepSeconds() { return 1.0 / 120.0; }

private:
    bool EmitParticle(std::string& error);
    Particle MakeFountainParticle(std::uint64_t ordinal) const;

    WaterFountainConfig config_{};
    LiquidSolver solver_;
    std::size_t poolParticleCount_{};
    std::size_t emissionCapacity_{};
    double timeSeconds_{};
    double advanceAccumulatorSeconds_{};
    double emissionAccumulator_{};
    double emissionRateScale_{1.0};
    std::uint64_t stepIndex_{};
    std::uint64_t emittedCount_{};
    float particleMassKg_{};
    bool configured_{};
};

} // namespace prism::fluid
